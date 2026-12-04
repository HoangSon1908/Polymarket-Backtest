"""Streaming async 3-tier Finder + Watermark Backtest Sync + Horizon Receipts."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import math
import time
from typing import Any, Callable

import pandas as pd

from .api import (
    ACTIVITY_URL,
    POSITIONS_URL,
    VN_TZ,
    PolymarketClient,
    extract_wallet_addr,
    sf,
    to_epoch,
)
from .dossier import sanitize_untrusted_text
from .ledger import build_canonical_ledger, detect_profile_name
from .metrics import (
    calc_dynamic_z_min,
    compute_audit_metrics,
    evaluate_4_pillars,
)
from .store import IntelStore

CATEGORY_OPTIONS: dict[str, str] = {
    "Weather (Thời tiết & Nhiệt độ)": "WEATHER",
    "Esports (CS2, Dota 2, LoL...)": "ESPORTS",
    "Sports (NBA, Tennis, Bóng đá...)": "SPORTS",
    "Finance (Chỉ số, Cổ phiếu, Vàng)": "FINANCE",
    "Economics (Fed, CPI, GDP)": "ECONOMICS",
    "Politics (Chính trị & Bầu cử)": "POLITICS",
    "Crypto (Tiền mã hóa)": "CRYPTO",
    "Culture (Văn hóa & Giải trí)": "CULTURE",
    "Mentions (Từ khóa & Phát ngôn)": "MENTIONS",
    "Tech (Công nghệ & AI)": "TECH",
    "All Categories (Toàn sàn)": "OVERALL",
}

RANGE_OPTIONS: dict[str, str] = {
    "Monthly (30d)": "month",
    "All Time": "all",
    "Weekly (7d)": "week",
    "Gộp chéo (Month + All)": "CROSS_MA",
}

STRATEGY_PRESETS: dict[str, dict[str, Any]] = {
    "Chuẩn Copy-Trade (4/4)": {
        "preset_id": "strict",
        "min_net_pnl": 800.0,
        "min_pv_pct": 3.0,
        "min_markets": 60,
        "max_markets": 4000,
        "window_days": 180,
        "max_inactive_days": 10.0,
        "min_med_pos_weather": 40.0,
        "min_med_pos_other": 250.0,
        "min_hold_hours": 3.0,
        "live_cutoff_hours": 1.5,
        "max_live_cap_pct": 20.0,
        "min_act_matched": 25,
        "min_hold_redeem": 78.0,
        "min_zero_sell_pct": 75.0,
        "min_true_roi": 4.5,
        "min_cap_edge": 2.5,
        "z_strict": True,
        "max_w_entry": 78.0,
        "min_core_band": 70.0,
        "max_high_fav": 15.0,
        "max_hedged_pct": 10.0,
        "require_ex_top5": True,
        "require_open_net_positive": True,
        "max_sell_pages": 6,
        "max_buy_pages": 6,
    },
    "Nới lỏng Săn Gem (3/4+)": {
        "preset_id": "gem",
        "min_net_pnl": 500.0,
        "min_pv_pct": 2.5,
        "min_markets": 40,
        "max_markets": 4000,
        "window_days": 180,
        "max_inactive_days": 14.0,
        "min_med_pos_weather": 25.0,
        "min_med_pos_other": 150.0,
        "min_hold_hours": 2.5,
        "live_cutoff_hours": 1.5,
        "max_live_cap_pct": 25.0,
        "min_act_matched": 20,
        "min_hold_redeem": 72.0,
        "min_zero_sell_pct": 68.0,
        "min_true_roi": 3.5,
        "min_cap_edge": 2.0,
        "z_strict": False,
        "max_w_entry": 80.0,
        "min_core_band": 65.0,
        "max_high_fav": 20.0,
        "max_hedged_pct": 12.0,
        "require_ex_top5": True,
        "require_open_net_positive": True,
        "max_sell_pages": 6,
        "max_buy_pages": 6,
    },
}

PRESET_BY_ID: dict[str, dict[str, Any]] = {v["preset_id"]: v for v in STRATEGY_PRESETS.values()}

SETTLED_STATUSES: tuple[str, ...] = ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST", "MERGEABLE")


def _max_ts(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> float | None:
    best: float | None = None
    for r in rows:
        for k in keys:
            v = to_epoch(r.get(k))
            if v is not None:
                if best is None or v > best:
                    best = v
                break
    return best


async def sync_wallet_data(
    client: PolymarketClient,
    store: IntelStore,
    wallet: str,
    window_days: int = 0,
    max_pos_pages: int = 20,
    max_sell_pages: int = 10,
    max_buy_pages: int = 30,
    resolve_name: bool = True,
    force_refresh: bool = False,
    cache_ttl_sec: int = 3600,
    tier2_prefetch: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str]:
    """
    Concurrent wallet sync with watermark delta-sync, cursor resume, and chronological CLOSED sorting.
    """
    w = wallet.strip().lower()
    now_ts = time.time()
    cutoff_ts = (now_ts - float(window_days) * 86400.0) if window_days and window_days > 0 else None

    meta = store.get_sync_meta(w)
    if (
        not force_refresh
        and meta is not None
        and (now_ts - float(meta.get("last_pos_sync_at") or 0.0)) <= cache_ttl_sec
    ):
        cached_win = int(meta.get("window_days") or 0)
        covers_window = (cached_win == 0) or (window_days > 0 and cached_win >= window_days)
        if covers_window:
            pos = store.get_positions(w)
            act = store.get_activities(w)
            if pos:
                receipt = {
                    "cache_hit": True,
                    "delta_synced": False,
                    "window_days": window_days,
                    "sells_complete": bool(meta.get("sells_complete")),
                    "positions_truncated": bool(meta.get("positions_truncated")),
                    "activity_truncated": bool(meta.get("activity_truncated")),
                    "positions_count": len(pos),
                    "activities_count": len(act),
                    "synced_at_utc": datetime.fromtimestamp(
                        float(meta["last_pos_sync_at"]), tz=timezone.utc
                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                return pos, act, receipt, str(meta.get("profile_name") or "")

    # Decide if incremental delta-sync is valid (previous sync covers requested window)
    can_delta = False
    delta_closed_stop: float | None = None
    delta_act_start: int | None = None
    if not force_refresh and meta is not None and tier2_prefetch is None:
        cached_win = int(meta.get("window_days") or 0)
        covers_window = (cached_win == 0) or (window_days > 0 and cached_win >= window_days)
        if covers_window and meta.get("closed_watermark_ts") and meta.get("act_watermark_ts"):
            can_delta = True
            delta_closed_stop = float(meta["closed_watermark_ts"]) - 300.0
            delta_act_start = max(0, int(float(meta["act_watermark_ts"]) - 300.0))

    effective_closed_stop = (
        max(delta_closed_stop, cutoff_ts)
        if (delta_closed_stop is not None and cutoff_ts is not None)
        else (delta_closed_stop if delta_closed_stop is not None else cutoff_ts)
    )
    effective_act_start = (
        max(delta_act_start, int(cutoff_ts))
        if (delta_act_start is not None and cutoff_ts is not None)
        else (delta_act_start if delta_act_start is not None else (int(cutoff_ts) if cutoff_ts else None))
    )

    # Helper for each position status (resuming from tier2_prefetch cursor if provided!)
    async def _pull_status(st_name: str) -> tuple[str, list[dict[str, Any]], bool, str]:
        pref = (tier2_prefetch or {}).get(st_name)
        base_rows: list[dict[str, Any]] = []
        start_cur: str | None = None

        if pref is not None:
            base_rows = list(pref.get("rows") or [])
            if not pref.get("has_more") or not pref.get("next_cursor"):
                return st_name, base_rows, False, ""
            start_cur = pref.get("next_cursor")

        params: dict[str, Any] = {"user": w, "status": st_name, "limit": 500}
        stop_ts: float | None = None
        pages = max_pos_pages
        if st_name == "CLOSED":
            params["sort_by"] = "TIMESTAMP"
            params["sort_direction"] = "DESC"
            stop_ts = effective_closed_stop
        elif st_name == "OPEN":
            pages = min(max_pos_pages, 6)

        res = await client.fetch_v2_cursor(
            POSITIONS_URL,
            params,
            max_pages=pages,
            stop_before_ts=stop_ts,
            ts_keys=("last_event_at", "updated_at", "first_entry_at"),
            start_cursor=start_cur,
        )
        for r in res.rows:
            r.setdefault("status", st_name)
            r["_queried_status"] = st_name
        combined = base_rows + res.rows
        return st_name, combined, bool(res.has_more and not res.stopped_early_by_ts), res.error

    async def _pull_act(
        act_type: str, side: str | None, max_p: int, use_start: bool
    ) -> tuple[list[dict[str, Any]], bool, str]:
        params: dict[str, Any] = {"user": w, "limit": 500, "type": act_type}
        if side:
            params["side"] = side
        if use_start and effective_act_start:
            params["start"] = effective_act_start
        res = await client.fetch_v2_cursor(
            ACTIVITY_URL,
            params,
            max_pages=max_p,
            stop_before_ts=float(effective_act_start) if (use_start and effective_act_start) else None,
            ts_keys=("timestamp", "created_at"),
        )
        return res.rows, bool(res.has_more and not res.stopped_early_by_ts), res.error

    # Launch ALL streams + profile lookup concurrently!
    tasks: list[Any] = [
        _pull_status("CLOSED"),
        _pull_status("REDEEMABLE"),
        _pull_status("REDEEMABLE_LOST"),
        _pull_status("MERGEABLE"),
        _pull_status("OPEN"),
        _pull_act("TRADE", "SELL", max_sell_pages, use_start=can_delta or (window_days > 0)),
        _pull_act("SPLIT", None, 3, use_start=can_delta),
        _pull_act("MERGE", None, 3, use_start=can_delta),
        _pull_act("TRADE", "BUY", max_buy_pages, use_start=True),
        _pull_act("REDEEM", None, min(max_buy_pages, 10), use_start=True),
    ]
    need_name_lookup = resolve_name and not (meta and meta.get("profile_name"))
    if need_name_lookup:
        tasks.append(client.lookup_profile_name(w))

    results = await asyncio.gather(*tasks, return_exceptions=True)

    new_pos: list[dict[str, Any]] = []
    pos_truncated = False
    pos_errors: list[str] = []
    open_ok = True
    for idx, r in enumerate(results[:5]):
        if isinstance(r, Exception):
            pos_errors.append(str(r))
            if idx == 4:
                open_ok = False
            continue
        st_name, rows, trunc, err_str = r
        new_pos.extend(rows)
        if trunc:
            pos_truncated = True
        if err_str:
            pos_errors.append(f"{st_name}: {err_str}")
            if st_name == "OPEN":
                open_ok = False

    new_act: list[dict[str, Any]] = []
    sells_trunc = False
    buys_trunc = False
    sell_ok = True
    act_errors: list[str] = []
    for idx, r in enumerate(results[5:10]):
        if isinstance(r, Exception):
            act_errors.append(str(r))
            if idx == 0:
                sell_ok = False
            continue
        rows, trunc, err_str = r
        new_act.extend(rows)
        if idx == 0:
            if trunc:
                sells_trunc = True
            if err_str:
                sell_ok = False
        if idx == 3 and trunc:
            buys_trunc = True
        if err_str:
            act_errors.append(err_str)

    looked_up_name = ""
    if need_name_lookup and len(results) > 10 and isinstance(results[10], str):
        looked_up_name = results[10]

    # Persist incrementally into SQLite WAL (never wipe OPEN if OPEN fetch failed!)
    if new_pos or open_ok:
        store.upsert_positions(w, new_pos, replace_open=open_ok)
    store.upsert_activities(w, new_act)

    if can_delta:
        all_pos = store.get_positions(w)
        all_act = store.get_activities(w)
    else:
        all_pos = new_pos if new_pos else store.get_positions(w)
        all_act = new_act if new_act else store.get_activities(w)

    profile_name = (
        (meta.get("profile_name") if meta else "")
        or detect_profile_name(all_pos, all_act)
        or looked_up_name
    )

    closed_rows = [p for p in all_pos if str(p.get("status") or "").upper() == "CLOSED"]
    closed_wm = _max_ts(closed_rows, ("last_event_at", "updated_at", "first_entry_at"))
    act_wm = _max_ts(all_act, ("timestamp", "created_at"))
    sells_complete = sell_ok and (not sells_trunc)
    fatal_upstream_err = pos_errors[0] if (not new_pos and len(pos_errors) >= 5) else ""

    effective_stored_window = (
        0
        if (window_days == 0 or (can_delta and meta and int(meta.get("window_days") or 0) == 0))
        else max(window_days, int(meta.get("window_days") or 0) if (can_delta and meta) else 0)
    )

    if not fatal_upstream_err:
        store.upsert_sync_meta(
            w,
            {
                "profile_name": profile_name,
                "last_pos_sync_at": now_ts,
                "closed_watermark_ts": closed_wm,
                "act_watermark_ts": act_wm,
                "sells_complete": sells_complete,
                "positions_truncated": pos_truncated,
                "activity_truncated": buys_trunc or sells_trunc,
                "window_days": effective_stored_window,
            },
        )

    receipt = {
        "cache_hit": False,
        "delta_synced": can_delta,
        "window_days": window_days,
        "sells_complete": sells_complete,
        "positions_truncated": pos_truncated,
        "activity_truncated": buys_trunc or sells_trunc or (not sell_ok),
        "sells_truncated": sells_trunc or (not sell_ok),
        "buys_truncated": buys_trunc,
        "upstream_errors": (pos_errors + act_errors)[:5],
        "fatal_upstream_error": fatal_upstream_err,
        "positions_count": len(all_pos),
        "activities_count": len(all_act),
        "synced_at_utc": datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return all_pos, all_act, receipt, profile_name


async def run_finder_scan(
    client: PolymarketClient,
    store: IntelStore,
    cat_code: str,
    rng_code: str,
    order_by: str,
    top_n: int,
    include_vol_merge: bool,
    cfg: dict[str, Any],
    workers: int = 24,
    progress_cb: Callable[[float, str], None] | None = None,
    on_candidate: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Streaming async 3-tier fail-fast Finder (zero stage barriers, limit=500 LB, cursor resume)."""
    t0 = time.perf_counter()
    client.limiter.set_max_concurrency(workers)
    window_days = int(cfg.get("window_days", 180))

    last_ui_ts = 0.0

    def _emit_progress(pct: float, msg: str, force: bool = False) -> None:
        nonlocal last_ui_ts
        if progress_cb is None:
            return
        now_m = time.monotonic()
        if force or (now_m - last_ui_ts) >= 0.20:
            last_ui_ts = now_m
            progress_cb(min(0.99, max(0.01, pct)), msg)

    # ---- STEP 1: FAST LEADERBOARD (limit=500 + PNL early-stop + filter BEFORE top_n cap) ----
    _emit_progress(0.05, f"Step 1: Pulling Leaderboard ({cat_code} • {rng_code}, limit=500)...", force=True)
    periods = ["month", "all"] if rng_code == "CROSS_MA" else [rng_code]
    orders = ["PNL", "VOL"] if include_vol_merge else [order_by]
    slices = [(p, o) for p in periods for o in orders]
    per_slice_n = min(1000, int(math.ceil(top_n * 1.5))) if len(slices) == 1 else max(100, int(math.ceil(top_n * 0.85)))

    slice_tasks = [
        client.fetch_leaderboard_slice(
            category=cat_code,
            time_period=p,
            order_by=o,
            limit_items=per_slice_n,
            min_pnl_stop=float(cfg["min_net_pnl"]) if o.upper() == "PNL" else None,
        )
        for p, o in slices
    ]
    slice_results = await asyncio.gather(*slice_tasks)

    wallet_map: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for (p_lbl, o_lbl), (raw, err) in zip(slices, slice_results):
        if err:
            errors.append(err)
        for idx, item in enumerate(raw, start=1):
            w = extract_wallet_addr(item)
            if not w:
                continue
            pnl = sf(item.get("pnl") or item.get("total_pnl") or item.get("totalPnl"))
            vol = sf(item.get("vol") or item.get("volume") or item.get("total_volume") or item.get("totalVolume"))
            rank = int(sf(item.get("rank"), idx))
            uname = sanitize_untrusted_text(
                item.get("user_name")
                or item.get("userName")
                or item.get("name")
                or item.get("pseudonym")
                or "",
                max_len=64,
            ) or f"{w[:6]}...{w[-4:]}"
            pv_pct = round((pnl / vol * 100.0) if vol > 0 else 0.0, 2)
            prev = wallet_map.get(w)
            if prev is None or pnl > prev["pnl_usdc"]:
                wallet_map[w] = {
                    "rank": min(rank, prev["rank"]) if prev else rank,
                    "user_name": uname,
                    "wallet": w,
                    "pnl_usdc": round(pnl, 2),
                    "ui_volume_usdc": round(vol, 2),
                    "pnl_to_ui_vol_pct": pv_pct,
                    "source_slice": f"{p_lbl.upper()}/{o_lbl}",
                    "profile_url": f"https://polymarket.com/profile/{w}",
                }

    if not wallet_map:
        err_msg = errors[0] if errors else "Leaderboard returned empty list."
        return {"error": f"Leaderboard pull failed: {err_msg}"}

    # Apply surface filter BEFORE capping to top_n (fixes silent-denominator truncation)
    all_lb = sorted(wallet_map.values(), key=lambda x: (x["rank"], -x["pnl_usdc"]))
    total_lb = len(all_lb)
    z_min_dyn, evt_max_z = calc_dynamic_z_min(min(total_lb, top_n), strict=bool(cfg["z_strict"]))

    skipped: list[dict[str, Any]] = []
    s1_pass: list[dict[str, Any]] = []
    for row in all_lb:
        if row["pnl_usdc"] < float(cfg["min_net_pnl"]):
            skipped.append(
                {**row, "gate": "Step 1: Surface", "reason": f"PnL ${row['pnl_usdc']:,.0f} < ${cfg['min_net_pnl']:,.0f}"}
            )
        elif row["pnl_to_ui_vol_pct"] < float(cfg["min_pv_pct"]):
            skipped.append(
                {**row, "gate": "Step 1: Surface", "reason": f"P/V {row['pnl_to_ui_vol_pct']:.1f}% < {cfg['min_pv_pct']:.1f}%"}
            )
        else:
            s1_pass.append(row)

    if len(s1_pass) > top_n:
        s1_pass = s1_pass[:top_n]
    drop_s1 = len(skipped)

    if not s1_pass:
        return {
            "candidates": [],
            "cand_df": pd.DataFrame(),
            "skipped": skipped,
            "skipped_df": pd.DataFrame(skipped),
            "meta": {
                "cat": cat_code,
                "rng": rng_code,
                "window_days": window_days,
                "total_lb": total_lb,
                "drop_s1": drop_s1,
                "drop_t1": 0,
                "drop_t2": 0,
                "t3_audited": 0,
                "z_min_dyn": z_min_dyn,
                "evt_max_z": evt_max_z,
                "rate_limit_hits": client.limiter.rate_limit_hits,
                "elapsed": round(time.perf_counter() - t0, 2),
                "scanned_at": datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y"),
            },
        }

    # Batched SQLite prefetch (1 query instead of 500 connect() calls!)
    s1_wallets = [r["wallet"] for r in s1_pass]
    t1_keys = [f"t1_v9:{w}" for w in s1_wallets]
    t2_keys = [f"t2_v9:{w}:{window_days}" for w in s1_wallets]
    kv_prefetched = store.get_kv_many(t1_keys + t2_keys)

    # ---- STREAMING ASYNC QUEUE PIPELINE (T1 -> T2 -> T3, NO STAGE BARRIERS) ----
    q_t1: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    q_t2: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    q_t3: asyncio.Queue[tuple[dict[str, Any], dict[str, Any]] | None] = asyncio.Queue()

    for row in s1_pass:
        q_t1.put_nowait(row)

    now_ts = time.time()
    quick_zs_floor = max(35.0, float(cfg["min_zero_sell_pct"]) - 20.0)
    cutoff_ts = (now_ts - float(window_days) * 86400.0) if window_days > 0 else None

    counters = {"t1_done": 0, "t2_done": 0, "t3_done": 0, "drop_t1": 0, "drop_t2": 0, "t3_total": 0}
    candidates: list[dict[str, Any]] = []
    kv_buf: list[tuple[str, Any]] = []
    kv_lock = asyncio.Lock()

    async def _flush_kv(force: bool = False) -> None:
        async with kv_lock:
            if len(kv_buf) >= 12 or (force and kv_buf):
                batch = list(kv_buf)
                kv_buf.clear()
                store.set_kv_many(batch)

    def _update_overall_progress() -> None:
        n_s1 = max(len(s1_pass), 1)
        frac = (
            0.12
            + 0.30 * (counters["t1_done"] / n_s1)
            + 0.25 * (counters["t2_done"] / max(counters["t1_done"] - counters["drop_t1"], 1))
            + 0.30 * (counters["t3_done"] / max(counters["t3_total"], 1))
        )
        _emit_progress(
            min(0.98, frac),
            f"Streaming Pipeline: T1 {counters['t1_done']}/{n_s1} • T2 {counters['t2_done']} • T3 {counters['t3_done']}/{counters['t3_total']} • Found {len(candidates)}",
        )

    n_t1_workers = min(workers, len(s1_pass))
    n_t2_workers = min(max(6, workers // 2), len(s1_pass))
    n_t3_workers = min(max(4, workers // 3), len(s1_pass))

    async def _t1_worker() -> None:
        while True:
            row = await q_t1.get()
            if row is None:
                q_t1.task_done()
                return
            w = row["wallet"]
            cached = kv_prefetched.get(f"t1_v9:{w}")
            if cached is not None:
                acts = cached
            else:
                res = await client.fetch_v2_cursor(ACTIVITY_URL, {"user": w, "limit": 100}, max_pages=1)
                acts = res.rows
                if acts:
                    async with kv_lock:
                        kv_buf.append((f"t1_v9:{w}", acts))
                    await _flush_kv()

            counters["t1_done"] += 1
            valid_ts = [t for t in (to_epoch(a.get("timestamp") or a.get("created_at")) for a in acts) if t is not None]
            if not valid_ts:
                counters["drop_t1"] += 1
                skipped.append({**row, "gate": "Tier 1: Inactive", "reason": "No recent activity"})
                _update_overall_progress()
                q_t1.task_done()
                continue

            days_inactive = max(0.0, (now_ts - max(valid_ts)) / 86400.0)
            if days_inactive > float(cfg["max_inactive_days"]):
                counters["drop_t1"] += 1
                skipped.append(
                    {**row, "gate": "Tier 1: Freshness", "reason": f"Inactive {days_inactive:.1f}d > {cfg['max_inactive_days']:.0f}d"}
                )
                _update_overall_progress()
                q_t1.task_done()
                continue

            cid_sells: dict[str, int] = {}
            for a in acts:
                cid = str(a.get("condition_id") or "").strip()
                if not cid:
                    continue
                cid_sells.setdefault(cid, 0)
                if str(a.get("type") or "").upper() == "TRADE" and str(a.get("side") or "").upper() == "SELL":
                    cid_sells[cid] += 1
            if len(cid_sells) >= 10:
                q_zs = sum(1 for v in cid_sells.values() if v == 0) / len(cid_sells) * 100.0
                if q_zs < quick_zs_floor:
                    counters["drop_t1"] += 1
                    skipped.append(
                        {**row, "gate": "Tier 1: Early Seller", "reason": f"Quick Zero-Sell {q_zs:.0f}% < {quick_zs_floor:.0f}%"}
                    )
                    _update_overall_progress()
                    q_t1.task_done()
                    continue

            await q_t2.put(row)
            _update_overall_progress()
            q_t1.task_done()

    async def _t2_worker() -> None:
        while True:
            row = await q_t2.get()
            if row is None:
                q_t2.task_done()
                return
            w = row["wallet"]
            t2_key = f"t2_v9:{w}:{window_days}"
            snap = kv_prefetched.get(t2_key)
            if snap is None:
                # Fetch all 4 settled statuses CONCURRENTLY; CLOSED uses unbiased TIMESTAMP DESC!
                async def _one_status(st_name: str) -> tuple[str, dict[str, Any]]:
                    params: dict[str, Any] = {"user": w, "status": st_name, "limit": 500}
                    stop_t = None
                    if st_name == "CLOSED":
                        params["sort_by"] = "TIMESTAMP"
                        params["sort_direction"] = "DESC"
                        stop_t = cutoff_ts
                    res = await client.fetch_v2_cursor(
                        POSITIONS_URL,
                        params,
                        max_pages=1,
                        stop_before_ts=stop_t,
                        ts_keys=("last_event_at", "updated_at", "first_entry_at"),
                    )
                    for r in res.rows:
                        r.setdefault("status", st_name)
                        r["_queried_status"] = st_name
                    return st_name, {
                        "rows": res.rows,
                        "has_more": res.has_more,
                        "next_cursor": res.next_cursor,
                    }

                parts = await asyncio.gather(*(_one_status(s) for s in SETTLED_STATUSES))
                snap = dict(parts)
                async with kv_lock:
                    kv_buf.append((t2_key, snap))
                await _flush_kv()

            counters["t2_done"] += 1
            all_snap_rows = [r for s in SETTLED_STATUSES for r in snap.get(s, {}).get("rows", [])]
            any_more = any(bool(snap.get(s, {}).get("has_more")) for s in SETTLED_STATUSES)

            if not any_more and len(all_snap_rows) < int(cfg["min_markets"]):
                counters["drop_t2"] += 1
                skipped.append(
                    {**row, "gate": "Tier 2: Sample Size", "reason": f"Only {len(all_snap_rows)} < {cfg['min_markets']} settled"}
                )
                _update_overall_progress()
                q_t2.task_done()
                continue

            if not any_more:
                quick_pnl = sum(sf(p.get("realized_pnl")) + sf(p.get("unrealized_pnl")) for p in all_snap_rows)
                if quick_pnl <= 0:
                    counters["drop_t2"] += 1
                    skipped.append({**row, "gate": "Tier 2: Negative PnL", "reason": f"Ledger Net PnL ${quick_pnl:+,.0f} <= 0"})
                    _update_overall_progress()
                    q_t2.task_done()
                    continue

            counters["t3_total"] += 1
            await q_t3.put((row, snap))
            _update_overall_progress()
            q_t2.task_done()

    async def _t3_worker() -> None:
        max_pos_pages = max(2, math.ceil(int(cfg["max_markets"]) / 500))
        while True:
            item = await q_t3.get()
            if item is None:
                q_t3.task_done()
                return
            row, snap = item
            w = row["wallet"]
            try:
                full_pos, full_act, receipt, prof_name = await sync_wallet_data(
                    client=client,
                    store=store,
                    wallet=w,
                    window_days=window_days,
                    max_pos_pages=max_pos_pages,
                    max_sell_pages=int(cfg.get("max_sell_pages", 6)),
                    max_buy_pages=int(cfg.get("max_buy_pages", 6)),
                    resolve_name=False,
                    tier2_prefetch=snap,
                )
                settled_cnt = sum(1 for p in full_pos if str(p.get("status") or "").upper() != "OPEN")
                if receipt.get("positions_truncated") or settled_cnt > int(cfg["max_markets"]):
                    skipped.append(
                        {
                            **row,
                            "gate": "Tier 3: High-Freq / Truncated",
                            "reason": f">{int(cfg['max_markets']):,} settled in {window_days or 'all'}d window",
                        }
                    )
                else:
                    ledger = build_canonical_ledger(
                        full_pos,
                        full_act,
                        sells_complete=bool(receipt.get("sells_complete")),
                        window_days=window_days,
                        now_ts=now_ts,
                    )
                    ev = evaluate_4_pillars(
                        ledger,
                        cfg=cfg,
                        cat_code=cat_code,
                        z_min_dyn=z_min_dyn,
                        evt_max_z=evt_max_z,
                        sells_complete=bool(receipt.get("sells_complete")),
                        now_ts=now_ts,
                    )
                    if ev["gates_passed"] >= 3:
                        rec = {
                            "rank": row["rank"],
                            "user_name": sanitize_untrusted_text(prof_name or row["user_name"], max_len=64),
                            "wallet": w,
                            "profile_url": row["profile_url"],
                            "source_slice": row["source_slice"],
                            **ev,
                            "data_receipt": receipt,
                            "untrusted_fields": ["user_name"],
                        }
                        candidates.append(rec)
                        store.save_snapshot(
                            wallet=w,
                            source="finder",
                            preset=str(cfg.get("preset_id", "custom")),
                            gates_passed=ev["gates_passed"],
                            net_pnl=ev["net_pnl_usd"],
                            roi_pct=ev["roi_pct"],
                            event_z=ev["event_z"],
                            deflated_z=ev["deflated_z"],
                            verdict=ev["verdict_code"],
                            payload=rec,
                        )
                        if on_candidate is not None:
                            on_candidate(rec)
                    else:
                        skipped.append(
                            {
                                **row,
                                "gate": f"Tier 3 ({ev['gates_passed']}/4)",
                                "reason": " • ".join(ev["failed_rules"]),
                            }
                        )
            except Exception as exc:
                skipped.append({**row, "gate": "Tier 3: Error", "reason": str(exc)[:140]})
            finally:
                counters["t3_done"] += 1
                _update_overall_progress()
                q_t3.task_done()

    t1_tasks = [asyncio.create_task(_t1_worker()) for _ in range(n_t1_workers)]
    t2_tasks = [asyncio.create_task(_t2_worker()) for _ in range(n_t2_workers)]
    t3_tasks = [asyncio.create_task(_t3_worker()) for _ in range(n_t3_workers)]

    # Drain stage queues cleanly in cascade
    await q_t1.join()
    for _ in range(n_t1_workers):
        await q_t1.put(None)
    await asyncio.gather(*t1_tasks)

    await q_t2.join()
    for _ in range(n_t2_workers):
        await q_t2.put(None)
    await asyncio.gather(*t2_tasks)

    await q_t3.join()
    for _ in range(n_t3_workers):
        await q_t3.put(None)
    await asyncio.gather(*t3_tasks)

    await _flush_kv(force=True)

    candidates.sort(key=lambda r: (r["gates_passed"], r["deflated_z"], r["event_z"]), reverse=True)
    cand_df = pd.DataFrame(candidates)
    skipped_df = pd.DataFrame(skipped)

    return {
        "candidates": candidates,
        "cand_df": cand_df,
        "skipped": skipped,
        "skipped_df": skipped_df,
        "meta": {
            "cat": cat_code,
            "rng": rng_code,
            "window_days": window_days,
            "total_lb": total_lb,
            "drop_s1": drop_s1,
            "drop_t1": counters["drop_t1"],
            "drop_t2": counters["drop_t2"],
            "t3_audited": counters["t3_total"],
            "z_min_dyn": z_min_dyn,
            "evt_max_z": evt_max_z,
            "rate_limit_hits": client.limiter.rate_limit_hits,
            "elapsed": round(time.perf_counter() - t0, 2),
            "scanned_at": datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y"),
        },
    }


async def run_wallet_audit(
    client: PolymarketClient,
    store: IntelStore,
    raw_input: str,
    window_days: int = 0,
    bootstrap_iters: int = 2000,
    slippage_bps_grid: tuple[int, ...] = (0, 50, 100, 200),
    force_refresh: bool = False,
    resolve_name: bool = True,
) -> dict[str, Any]:
    """Full single-wallet underwriting audit using canonical ledger + 4-axis quantitative engine."""
    t0 = time.perf_counter()
    wallet, preset_name, err = await client.resolve_wallet(raw_input)
    if err:
        return {"error": err, "exit_code": 3 if err.startswith("Upstream error") else 2}

    raw_pos, raw_act, receipt, prof_name = await sync_wallet_data(
        client=client,
        store=store,
        wallet=wallet,
        window_days=window_days,
        max_pos_pages=40,
        max_sell_pages=15,
        max_buy_pages=40,
        resolve_name=resolve_name,
        force_refresh=force_refresh,
    )
    if receipt.get("fatal_upstream_error") and not raw_pos:
        return {"error": f"Upstream API failure: {receipt['fatal_upstream_error']}", "exit_code": 3}
    final_name = preset_name or prof_name or f"{wallet[:6]}_{wallet[-4:]}"

    ledger_df = build_canonical_ledger(
        raw_pos,
        raw_act,
        sells_complete=bool(receipt.get("sells_complete")),
        window_days=window_days,
    )
    metrics = compute_audit_metrics(
        ledger_df,
        data_receipt=receipt,
        bootstrap_iters=bootstrap_iters,
        slippage_bps_grid=slippage_bps_grid,
    )
    metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    if not ledger_df.empty:
        s = metrics["summary"]
        store.save_snapshot(
            wallet=wallet,
            source="backtest",
            preset=f"window_{window_days}d",
            gates_passed=4 if (s["event_z"] >= 1.65 and s["clean_roi_pct"] >= 3.0) else 2,
            net_pnl=s["clean_pnl_usd"],
            roi_pct=s["clean_roi_pct"],
            event_z=s["event_z"],
            deflated_z=s["event_z"],
            verdict="AUDITED",
            payload={"summary": s, "breakeven_slippage_bps": metrics["breakeven_slippage_bps"]},
        )

    return {
        "wallet": wallet,
        "profile_name": final_name,
        "ledger_df": ledger_df,
        "metrics": metrics,
        "data_receipt": receipt,
        "elapsed_sec": metrics["elapsed_sec"],
    }


async def run_receipts_check(
    client: PolymarketClient,
    store: IntelStore,
    since_days: int = 30,
    min_gates: int = 3,
    min_age_hours: float = 12.0,
) -> dict[str, Any]:
    """Horizon Receipts: verify forward out-of-sample PnL of past Finder picks since scan timestamp."""
    snaps = store.get_snapshots(since_days=since_days, min_gates=min_gates, source="finder")
    now_ts = time.time()
    eligible = [s for s in snaps if (now_ts - float(s["scanned_at"])) >= min_age_hours * 3600.0]

    # Deduplicate to earliest snapshot per wallet in window (true forward OOS baseline)
    earliest_by_wallet: dict[str, dict[str, Any]] = {}
    for s in sorted(eligible, key=lambda x: float(x["scanned_at"])):
        earliest_by_wallet.setdefault(s["wallet"], s)

    rows: list[dict[str, Any]] = []
    for w, snap in earliest_by_wallet.items():
        scan_ts = float(snap["scanned_at"])
        raw_pos, raw_act, receipt, prof_name = await sync_wallet_data(
            client=client,
            store=store,
            wallet=w,
            window_days=max(since_days, 30),
            resolve_name=False,
            force_refresh=True,
        )
        ledger = build_canonical_ledger(raw_pos, raw_act, sells_complete=bool(receipt.get("sells_complete")))
        fwd = ledger[
            ledger["is_backtest_clean"]
            & ledger["first_ts"].notna()
            & (ledger["first_ts"] >= scan_ts)
        ]
        fwd_vol = float(fwd["true_cost"].sum()) if not fwd.empty else 0.0
        fwd_pnl = float(fwd["total_pnl"].sum()) if not fwd.empty else 0.0
        rows.append(
            {
                "wallet": w,
                "profile_name": prof_name,
                "scanned_at_utc": datetime.fromtimestamp(scan_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "days_elapsed": round((now_ts - scan_ts) / 86400.0, 1),
                "prior_gates": int(snap["gates_passed"]),
                "prior_roi_pct": round(float(snap["roi_pct"]), 2),
                "prior_event_z": round(float(snap["event_z"]), 2),
                "forward_trades": int(len(fwd)),
                "forward_vol_usd": round(fwd_vol, 2),
                "forward_pnl_usd": round(fwd_pnl, 2),
                "forward_roi_pct": round(fwd_pnl / max(fwd_vol, 1.0) * 100.0, 2) if fwd_vol > 0 else 0.0,
            }
        )

    tot_fwd_vol = sum(r["forward_vol_usd"] for r in rows)
    tot_fwd_pnl = sum(r["forward_pnl_usd"] for r in rows)
    return {
        "since_days": since_days,
        "wallets_tracked": len(rows),
        "total_forward_vol_usd": round(tot_fwd_vol, 2),
        "total_forward_pnl_usd": round(tot_fwd_pnl, 2),
        "aggregate_forward_roi_pct": round(tot_fwd_pnl / max(tot_fwd_vol, 1.0) * 100.0, 2) if tot_fwd_vol > 0 else 0.0,
        "receipts": rows,
    }
