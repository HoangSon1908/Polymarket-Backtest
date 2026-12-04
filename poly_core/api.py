"""Async HTTP/2 Polymarket Data API v2 & Gamma client with global AIMD rate limiting."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import importlib.util
import json as _stdlib_json
import math
import random
import re
import threading
import time
from typing import Any

import httpx

try:
    import orjson as _orjson

    def json_loads(raw: bytes | str) -> Any:
        return _orjson.loads(raw)

    def json_dumps(obj: Any) -> str:
        return _orjson.dumps(obj).decode("utf-8")

    def json_dumps_bytes(obj: Any) -> bytes:
        return _orjson.dumps(obj)

except ImportError:
    def json_loads(raw: bytes | str) -> Any:
        if isinstance(raw, (bytes, bytearray)):
            return _stdlib_json.loads(raw.decode("utf-8", errors="replace"))
        return _stdlib_json.loads(raw)

    def json_dumps(obj: Any) -> str:
        return _stdlib_json.dumps(obj, separators=(",", ":"), ensure_ascii=False)

    def json_dumps_bytes(obj: Any) -> bytes:
        return _stdlib_json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


HAS_HTTP2: bool = importlib.util.find_spec("h2") is not None

BASE_V2_URL = "https://data-api.polymarket.com/v2"
GAMMA_API_BASE = "https://gamma-api.polymarket.com"
LEADERBOARD_URL = f"{BASE_V2_URL}/leaderboard"
POSITIONS_URL = f"{BASE_V2_URL}/positions"
ACTIVITY_URL = f"{BASE_V2_URL}/activity"

VN_TZ = timezone(timedelta(hours=7))
EVM_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")

ANCHOR_KEYS: tuple[str, ...] = (
    "user",
    "status",
    "category",
    "time_period",
    "order_by",
    "sort_by",
    "sort_direction",
    "type",
    "side",
    "start",
    "end",
)


def sf(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, (dict, list, bool)):
            return default
        f = float(val)
        return default if math.isnan(f) or math.isinf(f) else f
    except (ValueError, TypeError):
        return default


def to_epoch(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        if isinstance(val, bool) or math.isnan(val) or math.isinf(val):
            return None
        ts = float(val)
        if ts <= 0:
            return None
        return ts / 1000.0 if ts > 1e11 else ts
    s = str(val).strip()
    if not s:
        return None
    try:
        ts = float(s)
        if ts <= 0 or math.isnan(ts) or math.isinf(ts):
            return None
        return ts / 1000.0 if ts > 1e11 else ts
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def sanitize_filename_part(name: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|\s]+', "_", str(name or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_.")
    return cleaned


def is_valid_profile_name(val: Any) -> bool:
    s = str(val or "").strip()
    if not s:
        return False
    if s.lower().startswith("0x") and (len(s) >= 10 or "..." in s):
        return False
    return True


def extract_wallet_addr(item: dict[str, Any]) -> str:
    if not isinstance(item, dict):
        return ""
    for k in ("user_id", "proxy_wallet", "proxyWallet", "user", "wallet", "address", "trader", "userAddress"):
        val = str(item.get(k) or "").strip().lower()
        if EVM_ADDR_RE.match(val):
            return val
    prof = item.get("profile")
    if isinstance(prof, dict):
        for k in ("user_id", "proxy_wallet", "proxyWallet", "address", "wallet"):
            val = str(prof.get(k) or "").strip().lower()
            if EVM_ADDR_RE.match(val):
                return val
    return ""


@dataclass(slots=True)
class CursorResult:
    rows: list[dict[str, Any]]
    has_more: bool
    next_cursor: str | None
    pages_fetched: int
    stopped_early_by_ts: bool = False
    error: str = ""


class AdaptiveRateLimiter:
    """Global AIMD concurrency gate + coordinated 429 pause across all coroutines."""

    def __init__(self, max_concurrency: int = 24, min_concurrency: int = 4) -> None:
        self.max_limit = max(min_concurrency, int(max_concurrency))
        self.min_limit = max(1, int(min_concurrency))
        self._limit = self.max_limit
        self._in_flight = 0
        self._ok_streak = 0
        self._pause_until = 0.0
        self._cond: asyncio.Condition | None = None
        self._loop_id: int | None = None
        self.rate_limit_hits = 0

    def _get_cond(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        lid = id(loop)
        if self._cond is None or self._loop_id != lid:
            self._cond = asyncio.Condition()
            self._loop_id = lid
            self._in_flight = 0
        return self._cond

    def set_max_concurrency(self, max_concurrency: int) -> None:
        self.max_limit = max(self.min_limit, int(max_concurrency))
        if self.rate_limit_hits == 0:
            self._limit = self.max_limit
        elif self._limit > self.max_limit:
            self._limit = self.max_limit

    async def acquire(self) -> None:
        cond = self._get_cond()
        async with cond:
            while True:
                now = time.monotonic()
                if now < self._pause_until:
                    wait_s = self._pause_until - now
                    cond.release()
                    try:
                        await asyncio.sleep(wait_s)
                    finally:
                        await cond.acquire()
                    continue
                if self._in_flight < self._limit:
                    self._in_flight += 1
                    return
                await cond.wait()

    async def release(self) -> None:
        cond = self._get_cond()
        async with cond:
            self._in_flight = max(0, self._in_flight - 1)
            cond.notify()

    async def on_success(self) -> None:
        cond = self._get_cond()
        async with cond:
            self._ok_streak += 1
            if self._ok_streak >= 20 and self._limit < self.max_limit:
                self._limit += 1
                self._ok_streak = 0
                cond.notify()

    async def on_rate_limit(self, retry_after_header: str | None, attempt: int) -> float:
        delay = min(6.0, 0.8 * (2**attempt)) + random.uniform(0.05, 0.25)
        if retry_after_header:
            try:
                parsed = float(retry_after_header.strip())
                delay = max(0.5, min(10.0, parsed))
            except ValueError:
                pass
        cond = self._get_cond()
        async with cond:
            self.rate_limit_hits += 1
            self._limit = max(self.min_limit, self._limit // 2)
            self._ok_streak = 0
            self._pause_until = max(self._pause_until, time.monotonic() + delay)
        return delay


class AsyncRunner:
    """Persistent daemon event loop for Streamlit reruns (keeps HTTP/2 sockets warm)."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._serve, name="poly-core-asyncio", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    def run(self, coro: Any, timeout: float | None = None) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)


class PolymarketClient:
    """Async HTTP/2 Polymarket Data API v2 + Gamma client."""

    def __init__(
        self,
        max_concurrency: int = 24,
        timeout_sec: float = 20.0,
        user_agent: str = "Polymarket-Intel-Core/9.0",
    ) -> None:
        self.limiter = AdaptiveRateLimiter(max_concurrency=max_concurrency)
        self.timeout_sec = timeout_sec
        self.user_agent = user_agent
        self._client: httpx.AsyncClient | None = None
        self._client_loop_id: int | None = None

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        lid = id(loop)
        if self._client is None or self._client.is_closed or self._client_loop_id != lid:
            limits = httpx.Limits(
                max_connections=max(64, self.limiter.max_limit * 2),
                max_keepalive_connections=max(32, self.limiter.max_limit),
                keepalive_expiry=60.0,
            )
            self._client = httpx.AsyncClient(
                http2=HAS_HTTP2,
                limits=limits,
                timeout=httpx.Timeout(self.timeout_sec, connect=10.0),
                headers={"Accept": "application/json", "User-Agent": self.user_agent},
                follow_redirects=True,
            )
            self._client_loop_id = lid
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._client_loop_id = None

    async def _get_with_retry(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
        max_attempts: int = 4,
    ) -> tuple[httpx.Response | None, str]:
        client = self._get_client()
        last_err = ""
        for attempt in range(max_attempts):
            await self.limiter.acquire()
            try:
                resp = await client.get(url, params=params, timeout=timeout or self.timeout_sec)
            except httpx.HTTPError as exc:
                await self.limiter.release()
                last_err = f"Network error: {exc}"
                if attempt + 1 < max_attempts:
                    await asyncio.sleep(0.35 * (attempt + 1) + random.uniform(0.0, 0.15))
                continue

            await self.limiter.release()

            if resp.status_code == 429:
                delay = await self.limiter.on_rate_limit(resp.headers.get("Retry-After"), attempt)
                last_err = f"HTTP 429 (rate limited, waited {delay:.1f}s)"
                continue
            if resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}"
                if attempt + 1 < max_attempts:
                    await asyncio.sleep(0.45 * (attempt + 1) + random.uniform(0.0, 0.2))
                continue

            await self.limiter.on_success()
            return resp, ""

        return None, last_err or "Request failed after retries"

    async def fetch_v2_cursor(
        self,
        endpoint: str,
        base_params: dict[str, Any],
        max_pages: int = 10,
        max_items: int | None = None,
        stop_before_ts: float | None = None,
        ts_keys: tuple[str, ...] = ("timestamp", "last_event_at", "created_at"),
        start_cursor: str | None = None,
    ) -> CursorResult:
        """Cursor-only fetcher supporting cursor resume & chronological early-stop."""
        clean_base = {k: v for k, v in base_params.items() if v is not None}
        anchors = {k: clean_base[k] for k in ANCHOR_KEYS if k in clean_base}

        if start_cursor:
            params: dict[str, Any] = {**anchors, "cursor": start_cursor}
        else:
            params = dict(clean_base)

        rows: list[dict[str, Any]] = []
        seen_cursors: set[str] = set()
        if start_cursor:
            seen_cursors.add(start_cursor)

        has_more_left = False
        next_cursor_out: str | None = None
        pages_fetched = 0
        stopped_by_ts = False
        err_msg = ""

        for _ in range(max(1, max_pages)):
            resp, req_err = await self._get_with_retry(endpoint, params=params)
            if resp is None:
                err_msg = req_err
                break

            pages_fetched += 1
            if resp.status_code != 200:
                err_msg = f"HTTP {resp.status_code}: {resp.text[:180].strip()}"
                break

            try:
                payload = json_loads(resp.content)
            except Exception as exc:
                err_msg = f"Invalid JSON: {exc}"
                break

            if isinstance(payload, list):
                batch = payload
                pag: dict[str, Any] = {}
                nxt = None
                has_more = False
            elif isinstance(payload, dict):
                batch = (
                    payload.get("data")
                    or payload.get("results")
                    or payload.get("leaderboard")
                    or payload.get("items")
                    or []
                )
                pag = payload.get("pagination") or {}
                nxt = pag.get("next_cursor") or payload.get("next_cursor")
                has_more = bool(pag.get("has_more", bool(nxt)))
            else:
                break

            if not batch:
                has_more_left = False
                next_cursor_out = None
                break

            if stop_before_ts is not None:
                hit_boundary = False
                for item in batch:
                    item_ts = None
                    for tk in ts_keys:
                        if tk in item and item[tk] is not None:
                            item_ts = to_epoch(item[tk])
                            if item_ts is not None:
                                break
                    if item_ts is not None and item_ts < stop_before_ts:
                        hit_boundary = True
                    else:
                        rows.append(item)
                if hit_boundary:
                    stopped_by_ts = True
                    has_more_left = False
                    next_cursor_out = None
                    break
            else:
                rows.extend(batch)

            if max_items is not None and len(rows) >= max_items:
                rows = rows[:max_items]
                has_more_left = bool(has_more and nxt)
                next_cursor_out = nxt if has_more_left else None
                break

            if not nxt or not has_more or nxt in seen_cursors:
                has_more_left = False
                next_cursor_out = None
                break

            seen_cursors.add(nxt)
            params = {**anchors, "cursor": nxt}
            has_more_left = True
            next_cursor_out = nxt

        return CursorResult(
            rows=rows,
            has_more=has_more_left,
            next_cursor=next_cursor_out,
            pages_fetched=pages_fetched,
            stopped_early_by_ts=stopped_by_ts,
            error=err_msg,
        )

    async def fetch_leaderboard_slice(
        self,
        category: str,
        time_period: str,
        order_by: str,
        limit_items: int,
        min_pnl_stop: float | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        """Fast leaderboard pull using limit=500 + PNL monotonic early-stop."""
        page_lim = min(500, max(20, int(limit_items)))
        max_pages = max(1, math.ceil(limit_items / page_lim))

        async def _pull(tp: str) -> tuple[list[dict[str, Any]], str]:
            params: dict[str, Any] = {
                "category": category,
                "time_period": tp,
                "order_by": order_by,
                "limit": page_lim,
            }
            anchors = {k: params[k] for k in ("category", "time_period", "order_by")}
            rows: list[dict[str, Any]] = []
            seen: set[str] = set()
            err = ""

            for _ in range(max_pages):
                resp, req_err = await self._get_with_retry(LEADERBOARD_URL, params=params)
                if resp is None:
                    err = req_err
                    break
                if resp.status_code != 200:
                    err = f"HTTP {resp.status_code}: {resp.text[:180].strip()}"
                    break
                try:
                    payload = json_loads(resp.content)
                except Exception as exc:
                    err = f"Invalid JSON: {exc}"
                    break

                batch = (
                    payload
                    if isinstance(payload, list)
                    else (
                        payload.get("data")
                        or payload.get("leaderboard")
                        or payload.get("results")
                        or []
                    )
                )
                if not batch:
                    break
                rows.extend(batch)

                if len(rows) >= limit_items:
                    rows = rows[:limit_items]
                    break

                if order_by.upper() == "PNL" and min_pnl_stop is not None:
                    last_pnl = sf(batch[-1].get("pnl") or batch[-1].get("total_pnl") or batch[-1].get("totalPnl"))
                    if last_pnl < min_pnl_stop:
                        break

                if not isinstance(payload, dict):
                    break
                pag = payload.get("pagination") or {}
                nxt = pag.get("next_cursor") or payload.get("next_cursor")
                has_more = bool(pag.get("has_more", bool(nxt)))
                if not nxt or not has_more or nxt in seen:
                    break
                seen.add(nxt)
                params = {**anchors, "cursor": nxt}

            return rows, err

        rows, err = await _pull(time_period)
        if not rows and time_period.islower():
            rows2, err2 = await _pull(time_period.upper())
            if rows2:
                return rows2, ""
            return [], err or err2
        return rows, err

    async def lookup_profile_name(self, wallet: str) -> str:
        """Concurrent-safe profile name lookup (fixed v2 snake_case time_period)."""
        w_lower = wallet.strip().lower()

        resp, _ = await self._get_with_retry(
            f"{GAMMA_API_BASE}/public-profile",
            params={"address": w_lower},
            timeout=5.0,
            max_attempts=2,
        )
        if resp is not None and resp.status_code == 200:
            try:
                data = json_loads(resp.content)
                if isinstance(data, dict):
                    for key in ("name", "pseudonym", "userName", "user_name", "username"):
                        cand = str(data.get(key) or "").strip()
                        if is_valid_profile_name(cand):
                            return cand
            except Exception:
                pass

        resp, _ = await self._get_with_retry(
            LEADERBOARD_URL,
            params={"category": "OVERALL", "time_period": "all", "user": w_lower, "limit": 5},
            timeout=5.0,
            max_attempts=2,
        )
        if resp is not None and resp.status_code == 200:
            try:
                payload = json_loads(resp.content)
                rows = payload.get("data") or [] if isinstance(payload, dict) else (payload or [])
                for item in rows:
                    if extract_wallet_addr(item) == w_lower:
                        for key in ("user_name", "userName", "name", "pseudonym"):
                            cand = str(item.get(key) or "").strip()
                            if is_valid_profile_name(cand):
                                return cand
            except Exception:
                pass

        resp, _ = await self._get_with_retry(
            f"{GAMMA_API_BASE}/public-search",
            params={"q": w_lower, "search_profiles": "true", "limit_per_type": 5},
            timeout=5.0,
            max_attempts=2,
        )
        if resp is not None and resp.status_code == 200:
            try:
                profiles = (json_loads(resp.content) or {}).get("profiles") or []
                for p in profiles:
                    if extract_wallet_addr(p) == w_lower:
                        for key in ("name", "user_name", "userName", "pseudonym"):
                            cand = str(p.get(key) or "").strip()
                            if is_valid_profile_name(cand):
                                return cand
            except Exception:
                pass

        return ""

    async def resolve_wallet(self, raw_input: str) -> tuple[str, str, str]:
        """Resolve 0x... instantly (0 HTTP calls) or @handle via Gamma search."""
        cleaned = str(raw_input or "").strip()
        if not cleaned:
            return "", "", "Missing wallet address (0x...) or @username."

        if EVM_ADDR_RE.match(cleaned):
            return cleaned.lower(), "", ""

        handle = cleaned.lstrip("@").strip()
        resolved = ""
        found_name = handle
        had_upstream_err = False
        last_upstream_err = ""

        resp, req_err = await self._get_with_retry(
            f"{GAMMA_API_BASE}/public-search",
            params={"q": handle, "search_profiles": "true", "limit_per_type": 10},
            timeout=8.0,
            max_attempts=2,
        )
        if resp is None or resp.status_code == 429 or resp.status_code >= 500:
            had_upstream_err = True
            last_upstream_err = req_err or (f"HTTP {resp.status_code}" if resp is not None else "Network error")
        elif resp.status_code == 200:
            try:
                profiles = (json_loads(resp.content) or {}).get("profiles") or []
                for p in profiles:
                    pw = extract_wallet_addr(p)
                    uname = str(p.get("name") or p.get("pseudonym") or "").strip()
                    if pw and uname.lower() == handle.lower():
                        resolved = pw
                        found_name = uname or handle
                        break
                if not resolved:
                    for p in profiles:
                        pw = extract_wallet_addr(p)
                        if pw:
                            resolved = pw
                            cand = str(p.get("name") or p.get("pseudonym") or "").strip()
                            found_name = cand if is_valid_profile_name(cand) else handle
                            break
            except Exception:
                pass

        if not resolved:
            resp, req_err = await self._get_with_retry(
                f"https://polymarket.com/@{handle}",
                timeout=8.0,
                max_attempts=2,
            )
            if resp is None or resp.status_code == 429 or resp.status_code >= 500:
                had_upstream_err = True
                last_upstream_err = req_err or (f"HTTP {resp.status_code}" if resp is not None else "Network error")
            elif resp.status_code == 200:
                m = re.search(r'"proxyWallet"\s*:\s*"(0x[a-fA-F0-9]{40})"', resp.text)
                if m:
                    resolved = m.group(1).lower()

        if not resolved:
            if had_upstream_err:
                return "", "", f"Upstream error resolving '{cleaned}': {last_upstream_err}"
            return "", "", f"Wallet not found for '{cleaned}'. Paste a 0x... address directly."

        auto_name = sanitize_filename_part(found_name) or f"{resolved[:6]}_{resolved[-4:]}"
        return resolved, auto_name, ""
