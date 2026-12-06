"""Polymarket Backtest Extractor v2.6 — AI-Audit Single-CSV Edition.

Nâng cấp từ v2.5 (vá 3 lỗi biên phát hiện khi kiểm toán sổ cái thực tế):
- Vá #1 (is_hedged cỡ nhỏ): bỏ sàn cứng $10 gây sót Hedge 2 đầu quy mô $2-$9; gắn cờ khi cả 2 chiều
  cùng condition_id đều >= $0.50 và chân nhỏ >= $1.00 (hoặc >= 10% chân lớn), chống bỏ sót Hedge nhỏ
  mà không gắn nhầm bụi vài cent.
- Vá #2 (phí Taker bị hụt trên REDEEMABLE_LOST mới): khi API chưa chốt sự kiện tất toán cuối lên
  realized_pnl (realized_pnl == 0, sell_count == 0, not act_truncated), đồng bộ lại unrealized_pnl
  để total_pnl = realized_pnl + unrealized_pnl = -true_cost trong biên phí Taker hợp lệ (<= 5.5%).
- Vá #3 (hold_hours giả trên REDEEMABLE_LOST mới): gán hold_hours = NaN khi status=REDEEMABLE_LOST
  có last_event_at chưa vượt quá last_buy_ts + 60s (tránh lệch hold_hours = 0.0h / accum_hours làm
  nhiễu bộ lọc Live-betting < 1.5h).

Kế thừa toàn bộ bản vá cốt lõi từ v2.5:
- Khôi phục kèo thua đã đóng bị trả $0.00 (đối chiếu REDEEM trong /v2/activity + ngưỡng >= $0.10).
- Chuẩn hóa avg_price đồng nhất về giá thực sau phí (true_cost / unrounded_shares) trong biên (+0.02¢, +2.5¢].
- Phân tách rạch ròi status=R (REDEEMABLE thắng chờ Claim) vs status=L (REDEEMABLE_LOST thua).
"""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st
from urllib3.util.retry import Retry

VERSION = "2.6"
st.set_page_config(
    page_title=f"Polymarket Backtest Extractor v{VERSION}",
    page_icon="🧬",
    layout="centered",
)

# ======================== CONSTANTS ========================
BASE_V2_URL = "https://data-api.polymarket.com/v2"
GAMMA_API_BASE = "https://gamma-api.polymarket.com"
POSITIONS_URL = f"{BASE_V2_URL}/positions"
ACTIVITY_URL = f"{BASE_V2_URL}/activity"
DEFAULT_WALLET = "0x474D6503CD4867D611b012ED6c8a6fAAaf5e6b5f"

VN_TZ = timezone(timedelta(hours=7))
EVM_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
_THREAD_LOCAL = threading.local()

ALL_STATUSES = ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST", "MERGEABLE", "OPEN")
STATUS_PRIORITY = {"CLOSED": 5, "REDEEMABLE_LOST": 4, "REDEEMABLE": 3, "MERGEABLE": 2, "OPEN": 1}
STATUS_CODE_MAP = {"CLOSED": "C", "REDEEMABLE": "R", "REDEEMABLE_LOST": "L", "MERGEABLE": "M", "OPEN": "O"}
RECORD_TYPE_MAP = {"SETTLED_CLOB": "CLOB", "SETTLED_SPLIT_MERGE": "SM", "SETTLED_ESTIMATED": "EST", "OPEN": "OPEN"}

CITY_ALIASES = {
    "seoul (incheon)": "Seoul",
    "new york city": "New York",
    "nyc": "New York",
    "washington, d.c.": "Washington DC",
    "washington d.c.": "Washington DC",
    "sao paulo": "São Paulo",
}


# ======================== HTTP & PARSING HELPERS ========================
def get_http_session() -> requests.Session:
    """Mỗi thread tái sử dụng 1 HTTP Keep-Alive Session kèm Retry tự động khi gặp 429/5xx."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        retry_cfg = Retry(
            total=4,
            backoff_factor=0.8,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=retry_cfg)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"Accept": "application/json", "User-Agent": f"Polymarket-Backtest-Extractor/{VERSION}"})
        _THREAD_LOCAL.session = sess
    return sess


def sanitize_filename_part(name: str) -> str:
    """Làm sạch chuỗi để dùng làm tên file CSV an toàn trên mọi hệ điều hành."""
    cleaned = re.sub(r'[\\/*?:"<>|\s]+', "_", str(name or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_.")
    return cleaned


def _is_valid_profile_name(val: str) -> bool:
    s = str(val or "").strip()
    if not s:
        return False
    if s.lower().startswith("0x") and (len(s) >= 10 or "..." in s):
        return False
    return True


def to_epoch(val) -> float:
    if pd.isna(val) or val is None or val == "":
        return np.nan
    try:
        ts = float(val)
        if ts > 1e11:
            ts /= 1000.0
        return ts if ts > 0 else np.nan
    except Exception:
        try:
            return pd.to_datetime(val, utc=True).timestamp()
        except Exception:
            return np.nan


def clean_title_for_ai(title: str, max_len: int = 120) -> str:
    """Chuẩn hóa khoảng trắng và giữ nguyên ngữ cảnh gốc (game, BO1/BO3/BO5, ngày, giải đấu)."""
    s = re.sub(r"\s+", " ", str(title or "")).strip()
    return (s[: max_len - 3].rstrip() + "...") if len(s) > max_len else s


def parse_market_type(title: str) -> str:
    t = str(title or "").lower()
    if "temperature" in t:
        if "lowest" in t:
            return "WEATHER_LOW"
        if "highest" in t:
            return "WEATHER_HIGH"
        return "WEATHER_TEMP"
    if "up or down" in t and any(k in t for k in ("bitcoin", "btc", "ethereum", "eth", "solana", "sol", "xrp")):
        return "CRYPTO_UPDOWN"
    if "map handicap" in t:
        return "MAP_HANDICAP"
    if "rounds handicap" in t:
        return "ROUNDS_HANDICAP"
    if re.search(r"map\s*[123]\s*winner", t):
        return "SINGLE_MAP"
    if "games total" in t or "total maps" in t or "o/u" in t:
        return "TOTAL_MAPS_OU"
    if "(bo1)" in t:
        return "MATCH_BO1"
    if "(bo5)" in t:
        return "MATCH_BO5"
    if "(bo3)" in t:
        return "MATCH_BO3"
    return "OTHER"


def parse_tournament(title: str) -> str:
    t = str(title or "").strip()
    if "temperature in " in t.lower():
        m = re.search(r"temperature in ([^?]+?)\s+be\b", t, flags=re.IGNORECASE)
        if m:
            raw_city = re.sub(r"\s+", " ", m.group(1)).strip()
            norm_city = CITY_ALIASES.get(raw_city.lower(), raw_city)
            return f"Weather:{norm_city}"
    if " - " in t:
        parts = [p.strip() for p in t.split(" - ") if p.strip()]
        stage_only_re = re.compile(
            r"^(group(\s+stage)?|playoffs?|play-?in|closed\s+qualifier|open\s+qualifier|"
            r"swiss(\s+stage)?|stage\s*\d*|series\s*#\d+|cup\s*#\d+)$",
            flags=re.IGNORECASE,
        )
        while len(parts) > 2 and stage_only_re.match(parts[-1]):
            parts.pop()
        suffix = parts[-1]
        for stage in (
            " Group", " Playoffs", " Play-In", " Closed Qualifier",
            " Open Qualifier", " Swiss", " Stage", " Series #", " Cup #",
        ):
            if stage.lower() in suffix.lower():
                idx = suffix.lower().index(stage.lower())
                suffix = suffix[:idx].strip()
        return suffix if suffix else "Unknown"
    if any(k in t.lower() for k in ("handicap", "map 1", "map 2", "map 3", "games total")):
        return "Side_Market"
    return "Unknown"


def build_event_key(row: pd.Series) -> str:
    """Khóa sự kiện thực để gom cụm Cluster-Bootstrap & kiểm định đa ô cùng sự kiện."""
    mtype = str(row.get("market_type") or "")
    title = str(row.get("title") or "")
    if mtype.startswith("WEATHER_"):
        tourney = str(row.get("tournament") or "Weather:Unknown")
        m_date = re.search(r"\bon\s+([A-Za-z]+\s+\d+)", title, flags=re.IGNORECASE)
        dt_part = m_date.group(1).strip().lower() if m_date else str(row.get("entry_time") or "")[:10]
        return f"W|{tourney}|{dt_part}"
    ev_id = str(row.get("api_event_id") or "").strip()
    if ev_id:
        return f"E|{ev_id}"
    ev_slug = str(row.get("event_slug") or "").strip().lower()
    if ev_slug:
        return f"S|{ev_slug}"
    cid = str(row.get("condition_id") or "").strip()
    if cid:
        return f"C|{cid}"
    return f"T|{row.get('token_id') or title}"


# ======================== PROFILE & WALLET RESOLUTION ========================
def lookup_profile_name_by_wallet(wallet: str) -> str:
    """Tra cứu nhanh username/profile name trên Polymarket (chỉ gọi khi payload chưa có tên)."""
    w_lower = wallet.strip().lower()
    sess = get_http_session()

    try:
        resp = sess.get(f"{GAMMA_API_BASE}/public-profile", params={"address": w_lower}, timeout=5)
        if resp.ok and isinstance(resp.json(), dict):
            data = resp.json()
            for key in ("name", "pseudonym", "userName", "user_name", "username"):
                cand = str(data.get(key) or "").strip()
                if _is_valid_profile_name(cand):
                    return cand
    except Exception:
        pass

    try:
        resp = sess.get(
            f"{BASE_V2_URL}/leaderboard",
            params={"category": "OVERALL", "time_period": "ALL", "user": w_lower, "limit": 5},
            timeout=5,
        )
        if resp.ok:
            payload = resp.json()
            rows = payload.get("data") or [] if isinstance(payload, dict) else (payload or [])
            for item in rows:
                pw = str(item.get("proxy_wallet") or item.get("proxyWallet") or item.get("user") or "").strip().lower()
                if pw == w_lower:
                    for key in ("user_name", "userName", "name", "pseudonym"):
                        cand = str(item.get(key) or "").strip()
                        if _is_valid_profile_name(cand):
                            return cand
    except Exception:
        pass

    try:
        resp = sess.get(
            f"{GAMMA_API_BASE}/public-search",
            params={"q": w_lower, "search_profiles": "true", "limit_per_type": 5},
            timeout=5,
        )
        if resp.ok:
            profiles = (resp.json() or {}).get("profiles") or []
            for p in profiles:
                pw = str(p.get("proxyWallet") or p.get("proxy_wallet") or p.get("address") or "").strip().lower()
                if pw == w_lower:
                    for key in ("name", "user_name", "userName", "pseudonym"):
                        cand = str(p.get(key) or "").strip()
                        if _is_valid_profile_name(cand):
                            return cand
    except Exception:
        pass

    return ""


def resolve_wallet_only(raw_input: str) -> tuple[str, str, str]:
    """Phân giải địa chỉ ví 0x... tức thì (0 HTTP call nếu đã nhập 0x...)."""
    cleaned = raw_input.strip()
    if not cleaned:
        return "", "", "Vui lòng nhập địa chỉ ví (0x...) hoặc @username."

    cache: dict[str, tuple[str, str]] = st.session_state.setdefault("wallet_profile_cache", {})
    cache_key = cleaned.lower()
    if cache_key in cache:
        w_cached, n_cached = cache[cache_key]
        return w_cached, n_cached, ""

    if EVM_ADDR_RE.match(cleaned):
        return cleaned, "", ""

    handle = cleaned.lstrip("@").strip()
    resolved_wallet = ""
    found_name = handle
    sess = get_http_session()

    try:
        resp = sess.get(
            f"{GAMMA_API_BASE}/public-search",
            params={"q": handle, "search_profiles": "true", "limit_per_type": 10},
            timeout=8,
        )
        if resp.ok:
            profiles = (resp.json() or {}).get("profiles") or []
            for p in profiles:
                pw = str(p.get("proxyWallet") or p.get("proxy_wallet") or p.get("address") or "").strip()
                uname = str(p.get("name") or p.get("pseudonym") or "").strip()
                if EVM_ADDR_RE.match(pw) and uname.lower() == handle.lower():
                    resolved_wallet = pw
                    found_name = uname or handle
                    break
            if not resolved_wallet:
                for p in profiles:
                    pw = str(p.get("proxyWallet") or p.get("proxy_wallet") or p.get("address") or "").strip()
                    if EVM_ADDR_RE.match(pw):
                        resolved_wallet = pw
                        cand = str(p.get("name") or p.get("pseudonym") or "").strip()
                        found_name = cand if _is_valid_profile_name(cand) else handle
                        break
    except Exception:
        pass

    if not resolved_wallet:
        try:
            page = sess.get(f"https://polymarket.com/@{handle}", timeout=8)
            if page.ok:
                m_json = re.search(r'"proxyWallet"\s*:\s*"(0x[a-fA-F0-9]{40})"', page.text)
                if m_json:
                    resolved_wallet = m_json.group(1)
        except Exception:
            pass

    if not resolved_wallet:
        return "", "", f"Không tìm thấy ví Polymarket cho '{cleaned}'. Hãy dán trực tiếp địa chỉ 0x..."

    auto_name = sanitize_filename_part(found_name) or f"{resolved_wallet[:6]}_{resolved_wallet[-4:]}"
    cache[cache_key] = (resolved_wallet, auto_name)
    return resolved_wallet, auto_name, ""


# ======================== DATA API V2 FETCHER (CURSOR-ONLY) ========================
def fetch_v2_cursor(endpoint: str, base_params: dict, max_pages: int = 150) -> tuple[list[dict], bool]:
    """Kéo toàn bộ dữ liệu theo chuẩn Polymarket Data API v2 (Cursor-only, không dùng offset)."""
    rows: list[dict] = []
    params = dict(base_params)
    params["limit"] = min(int(params.get("limit", 500)), 500)
    anchor_keys = [k for k in ("user", "status", "type", "side") if k in params]
    seen_cursors: set[str] = set()
    sess = get_http_session()
    is_truncated = False

    page_idx = 0
    retries_429 = 0
    while page_idx < max_pages:
        res = sess.get(endpoint, params=params, timeout=20)
        if res.status_code == 429:
            retries_429 += 1
            if retries_429 > 4:
                is_truncated = True
                break
            try:
                wait_s = min(6.0, float(res.headers.get("Retry-After", 1.5 * retries_429)))
            except ValueError:
                wait_s = 1.5 * retries_429
            time.sleep(wait_s)
            continue

        retries_429 = 0
        res.raise_for_status()
        payload = res.json()

        batch = payload.get("data") if isinstance(payload, dict) else payload
        if batch:
            rows.extend(batch)

        if not isinstance(payload, dict):
            break

        pagination = payload.get("pagination") or {}
        next_cursor = pagination.get("next_cursor")
        has_more = bool(pagination.get("has_more", False))

        if not next_cursor or not has_more or next_cursor in seen_cursors:
            break

        page_idx += 1
        if page_idx >= max_pages:
            is_truncated = True
            break

        seen_cursors.add(next_cursor)
        params = {k: base_params[k] for k in anchor_keys}
        params["cursor"] = next_cursor

    return rows, is_truncated


# ======================== CANONICAL LEDGER BUILDER ========================
def _collapse_split_merge_group(g: pd.DataFrame) -> pd.Series:
    """Gộp 2 chân (Yes + No) của cùng 1 market SETTLED_SPLIT_MERGE thành 1 vị thế theo condition_id."""
    g_sorted = g.sort_values("true_cost", ascending=False)
    first = g_sorted.iloc[0]

    tot_cost = round(float(g["true_cost"].sum()), 2)
    tot_realized = round(float(g["realized_pnl"].sum()), 2)
    tot_unrealized = round(float(g["unrealized_pnl"].sum()), 2)
    tot_pnl = round(tot_realized + tot_unrealized, 2)
    tot_shares = round(float(g["shares"].sum()), 1)
    tot_sell_usdc = round(float(g["act_sell_usdc"].sum()), 2)

    b_cnt = int(g["buy_count"].sum())
    s_cnt = int(g["sell_count"].sum())
    sp_cnt = int(g["split_count"].max())
    mg_cnt = int(g["merge_count"].max())

    outcomes_held = "+".join(sorted(o for o in g["outcome"].astype(str).unique() if o))
    w_price = float((g["avg_price"] * g["true_cost"]).sum() / tot_cost) if tot_cost > 0 else 0.5

    valid_entries = [x for x in g["entry_time"].astype(str).tolist() if x]
    valid_exits = [x for x in g["exit_time"].astype(str).tolist() if x]

    acc_valid = g["accum_hours"].dropna()
    hold_valid = g["hold_hours"].dropna()

    row = first.copy()
    row["first_ts"] = g["first_ts"].min()
    row["last_ts"] = g["last_ts"].max()
    row["entry_time"] = min(valid_entries) if valid_entries else ""
    row["exit_time"] = max(valid_exits) if valid_exits else ""
    row["outcome"] = f"BOTH ({outcomes_held})" if outcomes_held else "BOTH"
    row["is_hedged"] = True
    row["avg_price"] = round(w_price, 4)
    row["shares"] = tot_shares
    row["true_cost"] = tot_cost
    row["realized_pnl"] = tot_realized
    row["unrealized_pnl"] = tot_unrealized
    row["total_pnl"] = tot_pnl
    row["act_sell_usdc"] = tot_sell_usdc
    row["buy_count"] = b_cnt
    row["sell_count"] = s_cnt
    row["split_count"] = sp_cnt
    row["merge_count"] = mg_cnt
    row["cur_size"] = np.nan
    row["cur_price"] = np.nan
    row["accum_hours"] = round(float(acc_valid.max()), 1) if not acc_valid.empty else np.nan
    row["hold_hours"] = round(float(hold_valid.max()), 1) if not hold_valid.empty else np.nan
    return row


def process_backtest_ledger(
    raw_positions: list[dict],
    act_rows: list[dict],
    pos_truncated: bool = False,
    act_truncated: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Xử lý sổ cái chuẩn Cách C từ dữ liệu thô /v2/positions & /v2/activity thành 24 cột cho AI."""
    is_truncated = pos_truncated or act_truncated

    if not raw_positions:
        return pd.DataFrame(), {
            "volume": 0.0, "pnl": 0.0, "markets": 0, "roi_pct": 0.0,
            "clean_volume": 0.0, "clean_pnl": 0.0, "clean_markets": 0,
            "clean_roi_pct": 0.0, "clean_winrate": 0.0, "clean_trades": 0,
            "open_count": 0, "open_cost": 0.0, "open_unrealized_pnl": 0.0,
            "fixed_zero_loss_count": 0, "fixed_zero_loss_usdc": 0.0, "norm_price_count": 0,
            "fixed_lost_fee_count": 0, "fixed_lost_fee_usdc": 0.0, "cleared_stale_hold_count": 0,
            "detected_profile_name": "", "is_truncated": is_truncated,
            "pos_truncated": pos_truncated, "act_truncated": act_truncated,
        }

    detected_profile_name = ""
    for item in raw_positions[:20]:
        for k in ("name", "pseudonym", "user_name", "userName"):
            cand = str(item.get(k) or "").strip()
            if _is_valid_profile_name(cand):
                detected_profile_name = cand
                break
        if detected_profile_name:
            break

    df = pd.DataFrame(raw_positions)

    def col(frame: pd.DataFrame, names: list[str], default=None) -> pd.Series:
        for n in names:
            if n in frame.columns:
                return frame[n]
        return pd.Series([default] * len(frame), index=frame.index)

    api_status = col(df, ["status"], "").astype(str).str.upper().str.strip()
    queried_status = col(df, ["_queried_status"], "CLOSED").astype(str).str.upper().str.strip()
    # [VÁ LỖI #4] Giữ đúng REDEEMABLE_LOST nếu API payload ghi chung là REDEEMABLE
    df["status"] = np.where(
        (queried_status == "REDEEMABLE_LOST") & (api_status.isin(["", "REDEEMABLE"])),
        "REDEEMABLE_LOST",
        np.where(api_status != "", api_status, queried_status),
    )

    df["condition_id"] = col(df, ["condition_id", "conditionId"], "").astype(str).str.strip()
    df["token_id"] = col(df, ["token_id", "asset", "asset_id"], "").astype(str).str.strip()
    df["api_event_id"] = col(df, ["event_id", "eventId"], "").astype(str).str.strip()
    df["event_slug"] = col(df, ["event_slug", "eventSlug", "slug"], "").astype(str).str.strip()
    df["title"] = col(df, ["title", "question"], "").astype(str).apply(clean_title_for_ai)
    df["outcome"] = col(df, ["outcome"], "").astype(str).str.strip()

    # Dedup thuần theo token_id với bảng ưu tiên 5 trạng thái
    df["_st_prio"] = df["status"].map(STATUS_PRIORITY).fillna(0).astype(int)
    df = df.sort_values("_st_prio", ascending=False, kind="stable")
    df["_dedup_key"] = np.where(
        df["token_id"] != "",
        "tk:" + df["token_id"],
        "co:" + df["condition_id"] + "|" + df["outcome"].str.lower(),
    )
    df = (
        df.drop_duplicates(subset=["_dedup_key"], keep="first")
        .drop(columns=["_dedup_key", "_st_prio"])
        .reset_index(drop=True)
    )

    df["avg_price"] = pd.to_numeric(col(df, ["avg_price", "avgPrice"]), errors="coerce").fillna(0.0)
    df["entry_cost_usdc"] = pd.to_numeric(col(df, ["entry_cost_usdc", "initial_value"]), errors="coerce").fillna(0.0)
    df["total_size_api"] = pd.to_numeric(col(df, ["total_size", "size", "current_size"]), errors="coerce").fillna(0.0)
    df["current_size"] = pd.to_numeric(col(df, ["current_size"]), errors="coerce").fillna(0.0)
    df["current_value"] = pd.to_numeric(col(df, ["current_value"]), errors="coerce").fillna(0.0)
    df["cur_price_api"] = pd.to_numeric(col(df, ["cur_price", "current_price"]), errors="coerce")

    realized_s = pd.to_numeric(col(df, ["realized_pnl"]), errors="coerce").fillna(0.0)
    unrealized_raw = pd.to_numeric(col(df, ["unrealized_pnl"]), errors="coerce")
    implied_unrealized = np.where(df["status"] == "OPEN", df["current_value"] - df["entry_cost_usdc"], 0.0)
    unrealized_s = unrealized_raw.fillna(pd.Series(implied_unrealized, index=df.index)).fillna(0.0)
    df["realized_pnl"] = realized_s
    df["unrealized_pnl"] = unrealized_s
    df["total_pnl"] = df["realized_pnl"] + df["unrealized_pnl"]

    # [VÁ LỖI #4 bổ sung] Tách rõ REDEEMABLE thua thành REDEEMABLE_LOST (L)
    is_redeem_lost = (
        (df["status"] == "REDEEMABLE")
        & (df["total_pnl"] < -0.01)
        & (df["current_value"] <= 0.01)
    )
    df["status"] = np.where(is_redeem_lost, "REDEEMABLE_LOST", df["status"])

    df["pos_last_ts"] = col(df, ["last_event_at", "updated_at", "timestamp"]).apply(to_epoch)
    df["pos_first_ts"] = col(df, ["first_entry_at", "created_at"]).apply(to_epoch)

    if act_rows:
        if not detected_profile_name:
            for item in act_rows[:30]:
                for k in ("name", "pseudonym", "user_name", "userName"):
                    cand = str(item.get(k) or "").strip()
                    if _is_valid_profile_name(cand):
                        detected_profile_name = cand
                        break
                if detected_profile_name:
                    break

        adf = pd.DataFrame(act_rows)
        adf["act_type"] = col(adf, ["type", "activity_type"], "TRADE").astype(str).str.upper()
        adf["act_token"] = col(adf, ["token_id", "asset", "asset_id"], "").astype(str).str.strip()
        adf["act_cid"] = col(adf, ["condition_id", "conditionId"], "").astype(str).str.strip()
        adf["act_side"] = col(adf, ["side"], "").astype(str).str.upper()
        adf["act_price"] = pd.to_numeric(col(adf, ["price"]), errors="coerce").fillna(0.0)
        adf["act_size"] = pd.to_numeric(col(adf, ["size"]), errors="coerce").fillna(0.0)
        adf["act_usdc"] = pd.to_numeric(col(adf, ["usdc_size", "amount_usdc", "amount"]), errors="coerce").fillna(0.0)
        adf["act_usdc"] = np.where(adf["act_usdc"] > 0, adf["act_usdc"], adf["act_price"] * adf["act_size"])
        adf["act_ts"] = col(adf, ["timestamp", "created_at"]).apply(to_epoch)

        trades = adf[adf["act_type"] == "TRADE"]
        valid_trade = trades[trades["act_token"] != ""]
        buys = valid_trade[valid_trade["act_side"] == "BUY"]
        sells = valid_trade[valid_trade["act_side"] == "SELL"]

        if not buys.empty:
            b_agg = buys.groupby("act_token", as_index=False).agg(
                act_buy_usdc=("act_usdc", "sum"),
                act_buy_shares=("act_size", "sum"),
                buy_count=("act_usdc", "count"),
                first_buy_ts=("act_ts", "min"),
                last_buy_ts=("act_ts", "max"),
            )
            df = df.merge(b_agg, left_on="token_id", right_on="act_token", how="left")
        else:
            df["act_buy_usdc"] = 0.0
            df["act_buy_shares"] = 0.0
            df["buy_count"] = 0
            df["first_buy_ts"] = np.nan
            df["last_buy_ts"] = np.nan

        if not sells.empty:
            s_agg = sells.groupby("act_token", as_index=False).agg(
                act_sell_usdc=("act_usdc", "sum"),
                sell_count=("act_usdc", "count"),
                last_sell_ts=("act_ts", "max"),
            )
            df = df.merge(s_agg, left_on="token_id", right_on="act_token", how="left")
        else:
            df["act_sell_usdc"] = 0.0
            df["sell_count"] = 0
            df["last_sell_ts"] = np.nan

        splits = adf[(adf["act_type"] == "SPLIT") & (adf["act_cid"] != "")]
        if not splits.empty:
            sp_agg = splits.groupby("act_cid", as_index=False).agg(
                split_usdc=("act_usdc", "sum"),
                split_shares=("act_size", "sum"),
                split_count=("act_usdc", "count"),
                first_split_ts=("act_ts", "min"),
            )
            df = df.merge(sp_agg, left_on="condition_id", right_on="act_cid", how="left")
        else:
            df["split_usdc"] = 0.0
            df["split_shares"] = 0.0
            df["split_count"] = 0
            df["first_split_ts"] = np.nan

        merges = adf[(adf["act_type"] == "MERGE") & (adf["act_cid"] != "")]
        if not merges.empty:
            mg_agg = merges.groupby("act_cid", as_index=False).agg(
                merge_usdc=("act_usdc", "sum"),
                merge_count=("act_usdc", "count"),
                last_merge_ts=("act_ts", "max"),
            )
            df = df.merge(mg_agg, left_on="condition_id", right_on="act_cid", how="left")
        else:
            df["merge_usdc"] = 0.0
            df["merge_count"] = 0
            df["last_merge_ts"] = np.nan

        # [VÁ LỖI #1 v2.5] Tổng hợp sự kiện REDEEM từ /v2/activity để đối chiếu payout thực nhận
        redeems = adf[(adf["act_type"] == "REDEEM") & (adf["act_cid"] != "")]
        if not redeems.empty:
            rd_agg = redeems.groupby("act_cid", as_index=False).agg(
                act_redeem_usdc=("act_usdc", "sum"),
                redeem_count=("act_usdc", "count"),
            )
            df = df.merge(rd_agg, left_on="condition_id", right_on="act_cid", how="left")
        else:
            df["act_redeem_usdc"] = 0.0
            df["redeem_count"] = 0
    else:
        for c in ("act_buy_usdc", "act_buy_shares", "act_sell_usdc", "split_usdc", "split_shares", "merge_usdc", "act_redeem_usdc"):
            df[c] = 0.0
        for c in ("buy_count", "sell_count", "split_count", "merge_count", "redeem_count"):
            df[c] = 0
        for c in ("first_buy_ts", "last_buy_ts", "last_sell_ts", "first_split_ts", "last_merge_ts"):
            df[c] = np.nan

    for c in ("buy_count", "sell_count", "split_count", "merge_count", "redeem_count"):
        df[c] = df[c].fillna(0).astype(int)
    for c in ("act_buy_usdc", "act_buy_shares", "act_sell_usdc", "split_usdc", "split_shares", "merge_usdc", "act_redeem_usdc"):
        df[c] = df[c].fillna(0.0)

    # Tái lập vốn gốc 1 chiều (true_cost) & giá vào lệnh (avg_price)
    clob_cost = np.maximum(df["entry_cost_usdc"], df["act_buy_usdc"])
    split_side_cost = np.where(df["split_usdc"] > 0, df["split_usdc"] * 0.5, df["split_shares"] * 0.5)

    can_imply_win_cost = (
        (clob_cost <= 0.05)
        & (split_side_cost <= 0)
        & (df["avg_price"] > 0.001)
        & (df["avg_price"] < 0.999)
        & (df["realized_pnl"] > 0)
        & (df["merge_count"] == 0)
    )
    can_imply_loss_cost = (
        (clob_cost <= 0.05)
        & (split_side_cost <= 0)
        & (df["realized_pnl"] < 0)
        & (df["merge_count"] == 0)
    )
    implied_cost_val = np.where(
        can_imply_win_cost,
        df["realized_pnl"] * df["avg_price"] / (1.0 - df["avg_price"]),
        np.where(can_imply_loss_cost, df["realized_pnl"].abs(), 0.0),
    )

    df["true_cost"] = np.where(
        clob_cost > 0.05,
        clob_cost,
        np.where(
            split_side_cost > 0,
            split_side_cost,
            np.where(implied_cost_val > 0.05, implied_cost_val, clob_cost),
        ),
    )

    df["cost_source"] = np.where(
        clob_cost > 0.05,
        np.where(df["act_buy_usdc"] >= df["entry_cost_usdc"], "ACTIVITY_TRADE", "POSITIONS_API"),
        np.where(
            split_side_cost > 0,
            "ACTIVITY_SPLIT",
            np.where(implied_cost_val > 0.05, "IMPLIED_FROM_PNL", "UNAVAILABLE"),
        ),
    )

    implied_p = np.where(
        df["act_buy_shares"] > 0,
        df["act_buy_usdc"] / df["act_buy_shares"].replace(0, np.nan),
        np.where(df["split_count"] > 0, 0.5, 0.0),
    )
    df["avg_price"] = np.where(df["avg_price"] > 0, df["avg_price"], implied_p)

    # Loại dòng rác hoàn toàn không có giao dịch lẫn số dư
    non_dust_mask = (
        (df["status"] == "OPEN")
        | (df["total_pnl"].abs() > 1e-6)
        | (df["true_cost"] > 0.01)
        | (df["buy_count"] > 0)
        | (df["sell_count"] > 0)
        | (df["split_count"] > 0)
        | (df["merge_count"] > 0)
    )
    df = df[non_dust_mask].reset_index(drop=True)

    # Tách thời gian thực (tránh lỗi hold_hours = 0.0 giả khi thiếu Activity hoặc REDEEMABLE_LOST chưa chốt mốc Resolve)
    true_entry_ts = df["first_buy_ts"].fillna(df["first_split_ts"]).fillna(df["pos_first_ts"])
    true_exit_ts = df["pos_last_ts"].fillna(df["last_merge_ts"]).fillna(df["last_sell_ts"])

    df["first_ts"] = true_entry_ts.fillna(df["pos_last_ts"])
    df["last_ts"] = true_exit_ts.fillna(df["last_buy_ts"]).fillna(df["first_ts"])

    df["accum_hours"] = np.where(
        df["first_buy_ts"].notna() & df["last_buy_ts"].notna() & (df["last_buy_ts"] >= df["first_buy_ts"]),
        ((df["last_buy_ts"] - df["first_buy_ts"]) / 3600.0).clip(lower=0.0),
        np.nan,
    )
    df["accum_hours"] = pd.Series(df["accum_hours"], index=df.index).round(1)

    # [VÁ #3 v2.6] Chặn hold_hours giả (= accum_hours / 0.0h) khi REDEEMABLE_LOST chưa có mốc Resolve
    stale_lost_exit = (
        (df["status"] == "REDEEMABLE_LOST")
        & (df["sell_count"] == 0)
        & df["last_buy_ts"].notna()
        & true_exit_ts.notna()
        & (true_exit_ts <= df["last_buy_ts"] + 60.0)
    )
    cleared_stale_hold_count = int(stale_lost_exit.sum())

    df["hold_hours"] = np.where(
        (df["status"] != "OPEN")
        & (~stale_lost_exit)
        & true_entry_ts.notna()
        & true_exit_ts.notna()
        & (true_exit_ts >= true_entry_ts),
        ((true_exit_ts - true_entry_ts) / 3600.0).clip(lower=0.0),
        np.nan,
    )
    df["hold_hours"] = pd.Series(df["hold_hours"], index=df.index).round(1)

    dt_first = pd.to_datetime(df["first_ts"], unit="s", utc=True, errors="coerce").dt.tz_convert(VN_TZ)
    dt_last = pd.to_datetime(df["last_ts"], unit="s", utc=True, errors="coerce").dt.tz_convert(VN_TZ)
    df["entry_time"] = dt_first.dt.strftime("%Y-%m-%d %H:%M").fillna("")
    df["exit_time"] = dt_last.dt.strftime("%Y-%m-%d %H:%M").fillna("")

    is_open = df["status"] == "OPEN"
    has_split_merge = (df["split_count"] > 0) | (df["merge_count"] > 0) | (df["cost_source"] == "ACTIVITY_SPLIT")
    is_valid_clob_price = (
        (~is_open)
        & (~has_split_merge)
        & (df["cost_source"].isin(["POSITIONS_API", "ACTIVITY_TRADE"]))
        & (df["true_cost"] > 0.05)
        & (df["avg_price"] > 0.0)
        & (df["avg_price"] <= 1.0)
    )
    df["record_type"] = np.where(
        is_open,
        "OPEN",
        np.where(has_split_merge, "SETTLED_SPLIT_MERGE", np.where(is_valid_clob_price, "SETTLED_CLOB", "SETTLED_ESTIMATED")),
    )

    # Số Shares chưa làm tròn (dùng để chuẩn hóa giá thực sau phí trước khi làm tròn xuất CSV)
    safe_p = np.where(df["avg_price"] > 0.001, df["avg_price"], np.nan)
    raw_shares = np.where(
        df["act_buy_shares"] > 0,
        df["act_buy_shares"],
        np.where(
            df["split_shares"] > 0,
            df["split_shares"],
            np.where(
                is_open & (df["current_size"] > 0),
                df["current_size"],
                np.where(df["total_size_api"] > 0, df["total_size_api"], df["true_cost"] / safe_p),
            ),
        ),
    )
    raw_shares_s = pd.Series(raw_shares, index=df.index).fillna(0.0)

    # [VÁ LỖI #2 v2.5] Chuẩn hóa avg_price đồng nhất về giá thực sau phí (true_cost / unrounded_shares)
    # Khắc phục lệch chuẩn .xx99 giữa status=CLOSED (sau phí) và status=REDEEMABLE/OPEN (trước phí)
    eff_p_unrounded = np.where(raw_shares_s > 0.1, df["true_cost"] / raw_shares_s.replace(0, np.nan), np.nan)
    eff_p_s = pd.Series(eff_p_unrounded, index=df.index)
    price_fee_gap = eff_p_s - df["avg_price"]
    need_price_norm = (
        df["record_type"].isin(["SETTLED_CLOB", "OPEN"])
        & (df["sell_count"] == 0)
        & (df["split_count"] == 0)
        & (df["merge_count"] == 0)
        & (df["true_cost"] > 0.05)
        & (df["avg_price"] > 0.005)
        & (df["avg_price"] < 0.985)
        & (eff_p_s <= 0.9995)
        & (price_fee_gap > 0.0002)
        & (price_fee_gap <= 0.025)
    )
    norm_price_count = int(need_price_norm.sum())
    df["avg_price"] = np.where(need_price_norm, eff_p_s, df["avg_price"])
    df["shares"] = raw_shares_s.round(1)

    # Trạng thái mark-to-market riêng cho nhóm OPEN
    safe_cur_size = np.where(df["current_size"] > 0, df["current_size"], np.nan)
    derived_cur_p = pd.Series(df["current_value"] / safe_cur_size, index=df.index).clip(0.0, 1.0)
    valid_api_p = df["cur_price_api"].where((df["cur_price_api"] >= 0.0) & (df["cur_price_api"] <= 1.0))
    open_cur_p = valid_api_p.fillna(derived_cur_p)
    df["cur_size"] = np.where(is_open, df["current_size"].round(1), np.nan)
    df["cur_price"] = np.where(is_open, open_cur_p.round(3), np.nan)

    # [VÁ #1 v2.6] Bắt Hedge 2 đầu cỡ nhỏ theo ngưỡng linh hoạt (tính trước khi vá zero-PnL)
    # Yêu cầu mỗi chiều >= $0.50 và chân nhỏ >= $1.00 hoặc đạt >= 10% chân lớn (chống bỏ sót Hedge $2-$9)
    hedged_set: set[str] = set()
    valid_hedge_legs = df[(df["condition_id"] != "") & (df["true_cost"] >= 0.50)]
    for cid_val, grp in valid_hedge_legs.groupby("condition_id", sort=False):
        if grp["outcome"].nunique() < 2:
            continue
        leg_costs = grp.groupby("outcome")["true_cost"].sum()
        min_leg = float(leg_costs.min())
        max_leg = float(leg_costs.max())
        if min_leg >= 1.00 or (max_leg > 0.0 and (min_leg / max_leg) >= 0.10):
            hedged_set.add(cid_val)
    df["is_hedged"] = df["condition_id"].isin(hedged_set)

    # [VÁ LỖI #1 v2.5] Khôi phục kèo thua đã đóng bị API trả realized_pnl = $0.00 (chống dương ảo)
    safe_p_norm = df["avg_price"].clip(0.001, 0.9999)
    implied_win_pnl = df["true_cost"] * (1.0 - safe_p_norm) / safe_p_norm
    zero_pnl_closed_cand = (
        (df["status"] == "CLOSED")
        & (df["record_type"] == "SETTLED_CLOB")
        & (~df["is_hedged"])
        & ((df["buy_count"] > 0) | (not act_truncated))
        & (df["sell_count"] == 0)
        & (df["split_count"] == 0)
        & (df["merge_count"] == 0)
        & (df["realized_pnl"].abs() < 1e-6)
        & (df["unrealized_pnl"].abs() < 1e-6)
        & (df["true_cost"] > 0.05)
        & (df["avg_price"] > 0.005)
        & (df["avg_price"] < 0.985)
        & (implied_win_pnl >= 0.10)
    )
    # Nếu có REDEEM payout thật >= 50% vốn -> kèo thắng thiếu realized_pnl; ngược lại -> thua trắng -true_cost
    zero_pnl_rescue_win = zero_pnl_closed_cand & (df["act_redeem_usdc"] >= df["true_cost"] * 0.5)
    zero_pnl_true_loss = zero_pnl_closed_cand & (~zero_pnl_rescue_win)

    fixed_zero_loss_count = int(zero_pnl_true_loss.sum())
    fixed_zero_loss_usdc = round(float(df.loc[zero_pnl_true_loss, "true_cost"].sum()), 2)

    df["realized_pnl"] = np.where(
        zero_pnl_rescue_win,
        df["act_redeem_usdc"] - df["true_cost"],
        np.where(zero_pnl_true_loss, -df["true_cost"], df["realized_pnl"]),
    )

    # [VÁ #2 v2.6] Đồng bộ phần phí Taker bị hụt trên REDEEMABLE_LOST mới chưa chốt realized_pnl
    # Giữ nguyên hệ thức total_pnl = realized_pnl + unrealized_pnl bằng cách cập nhật unrealized_pnl
    lost_fee_gap = (df["realized_pnl"] + df["unrealized_pnl"]) + df["true_cost"]
    max_taker_fee_cap = np.maximum(0.25, df["true_cost"] * 0.055 * (1.0 - df["avg_price"].clip(0.0, 0.99)) + 0.05)
    fix_lost_fee_mask = (
        (not act_truncated)
        & (df["status"] == "REDEEMABLE_LOST")
        & (df["record_type"] == "SETTLED_CLOB")
        & (df["sell_count"] == 0)
        & (df["split_count"] == 0)
        & (df["merge_count"] == 0)
        & (df["realized_pnl"].abs() < 1e-6)
        & (df["true_cost"] > 0.05)
        & ((df["realized_pnl"] + df["unrealized_pnl"]) < -0.01)
        & (lost_fee_gap > 0.02)
        & (lost_fee_gap <= max_taker_fee_cap)
    )
    fixed_lost_fee_count = int(fix_lost_fee_mask.sum())
    fixed_lost_fee_usdc = round(float(lost_fee_gap[fix_lost_fee_mask].sum()), 2)
    if fixed_lost_fee_count > 0:
        df["unrealized_pnl"] = np.where(
            fix_lost_fee_mask,
            -df["true_cost"] - df["realized_pnl"],
            df["unrealized_pnl"],
        )

    # Làm tròn tài chính chuẩn hóa
    df["avg_price"] = df["avg_price"].round(4)
    df["true_cost"] = df["true_cost"].round(2)
    df["realized_pnl"] = df["realized_pnl"].round(2)
    df["unrealized_pnl"] = df["unrealized_pnl"].round(2)
    df["total_pnl"] = (df["realized_pnl"] + df["unrealized_pnl"]).round(2)
    df["act_sell_usdc"] = df["act_sell_usdc"].round(2)

    df["market_type"] = df["title"].apply(parse_market_type)
    df["tournament"] = df["title"].apply(parse_tournament)
    df["event_key"] = df.apply(build_event_key, axis=1)

    # Gộp 2 chân SPLIT/MERGE theo condition_id (Cách C)
    sm_mask = (df["record_type"] == "SETTLED_SPLIT_MERGE") & (df["condition_id"] != "")
    sm_df = df[sm_mask].copy()
    other_df = df[~sm_mask].copy()

    if not sm_df.empty:
        collapsed_rows = [
            _collapse_split_merge_group(grp)
            for _, grp in sm_df.groupby("condition_id", sort=False)
        ]
        df = pd.concat([other_df, pd.DataFrame(collapsed_rows)], ignore_index=True)
    else:
        df = other_df.reset_index(drop=True)

    df = df.sort_values("first_ts", ascending=True, na_position="last").reset_index(drop=True)

    # Gán khóa số nguyên tuần tự event_id (1..K) và mkt_id (1..M) thay thế chuỗi hex dài
    ev_keys = df["event_key"].astype(str)
    ev_map = {k: i + 1 for i, k in enumerate(ev_keys.unique())}
    df["event_id"] = ev_keys.map(ev_map).astype(int)

    mkt_raw = np.where(df["condition_id"] != "", df["condition_id"], "ROW_" + df.index.astype(str))
    mkt_series = pd.Series(mkt_raw, index=df.index)
    mkt_map = {k: i + 1 for i, k in enumerate(mkt_series.unique())}
    df["mkt_id"] = mkt_series.map(mkt_map).astype(int)

    # Chuẩn hóa mã ngắn gọn cho AI-Audit CSV
    df["is_clean"] = (~df["record_type"].isin(["OPEN", "SETTLED_ESTIMATED"])).astype(int)
    df["is_hedged"] = df["is_hedged"].fillna(False).astype(int)
    df["status"] = df["status"].replace(STATUS_CODE_MAP)
    df["record_type"] = df["record_type"].replace(RECORD_TYPE_MAP)
    df["sell_usdc"] = np.where(df["sell_count"] > 0, df["act_sell_usdc"].round(2), np.nan)

    ai_cols = [
        "entry_time", "exit_time", "status", "record_type", "is_clean",
        "event_id", "mkt_id", "is_hedged",
        "title", "outcome", "market_type", "tournament",
        "avg_price", "shares", "true_cost", "realized_pnl", "total_pnl",
        "buy_count", "sell_count", "sell_usdc",
        "cur_size", "cur_price", "accum_hours", "hold_hours",
    ]
    out_df = df[ai_cols].copy()

    vol_1w = float(out_df["true_cost"].sum())
    pnl_net = float(out_df["total_pnl"].sum())
    mkt_cnt = int(out_df["mkt_id"].nunique())
    roi_val = (pnl_net / vol_1w * 100.0) if vol_1w > 0 else 0.0

    clean_sub = out_df[out_df["is_clean"] == 1]
    clean_vol = float(clean_sub["true_cost"].sum())
    clean_pnl = float(clean_sub["total_pnl"].sum())
    clean_mkts = int(clean_sub["mkt_id"].nunique()) if not clean_sub.empty else 0
    clean_roi = (clean_pnl / clean_vol * 100.0) if clean_vol > 0 else 0.0
    clean_wr = float((clean_sub["total_pnl"] > 0).mean() * 100.0) if not clean_sub.empty else 0.0

    open_sub = out_df[out_df["status"] == "O"]
    open_cnt = int(len(open_sub))
    open_cost = float(open_sub["true_cost"].sum()) if open_cnt else 0.0
    open_upnl = float((open_sub["total_pnl"] - open_sub["realized_pnl"]).sum()) if open_cnt else 0.0

    summary = {
        "volume": vol_1w, "pnl": pnl_net, "markets": mkt_cnt, "roi_pct": roi_val,
        "clean_volume": clean_vol, "clean_pnl": clean_pnl, "clean_markets": clean_mkts,
        "clean_roi_pct": clean_roi, "clean_winrate": clean_wr, "clean_trades": int(len(clean_sub)),
        "open_count": open_cnt, "open_cost": open_cost, "open_unrealized_pnl": open_upnl,
        "fixed_zero_loss_count": fixed_zero_loss_count,
        "fixed_zero_loss_usdc": fixed_zero_loss_usdc,
        "norm_price_count": norm_price_count,
        "fixed_lost_fee_count": fixed_lost_fee_count,
        "fixed_lost_fee_usdc": fixed_lost_fee_usdc,
        "cleared_stale_hold_count": cleared_stale_hold_count,
        "detected_profile_name": detected_profile_name,
        "is_truncated": is_truncated, "pos_truncated": pos_truncated, "act_truncated": act_truncated,
    }
    return out_df, summary


def build_backtest_ledger(wallet: str) -> tuple[pd.DataFrame, dict]:
    """Kéo song song /v2/positions (5 trạng thái) & /v2/activity rồi chuẩn hóa sổ cái."""
    w = wallet.strip()

    def _pull_pos(st_val: str) -> tuple[list[dict], bool]:
        batch, tr = fetch_v2_cursor(POSITIONS_URL, {"user": w, "status": st_val, "limit": 500}, max_pages=120)
        for item in batch:
            item["_queried_status"] = st_val
        return batch, tr

    with ThreadPoolExecutor(max_workers=6) as pool:
        pos_futures = [pool.submit(_pull_pos, st_val) for st_val in ALL_STATUSES]
        act_future = pool.submit(fetch_v2_cursor, ACTIVITY_URL, {"user": w, "limit": 500}, 150)

        raw_positions: list[dict] = []
        pos_truncated = False
        for fut in pos_futures:
            batch, tr = fut.result()
            raw_positions.extend(batch)
            pos_truncated = pos_truncated or tr
        act_rows, act_truncated = act_future.result()

    return process_backtest_ledger(raw_positions, act_rows, pos_truncated=pos_truncated, act_truncated=act_truncated)


# ======================== COMPACT AUDIT DIGEST (~600 TOKENS) ========================
def build_ai_prompt_digest(df: pd.DataFrame, wallet: str, label: str, is_truncated: bool = False) -> str:
    """Tóm tắt định lượng nhanh (~600 tokens) gồm Clean Backtest, OOS theo exit_time và trạng thái OPEN."""
    now_str = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M VN")
    clean = df[df["is_clean"] == 1].copy()
    open_df = df[df["status"] == "O"].copy()

    if clean.empty:
        return f"AUDIT SUMMARY v{VERSION} | {label} ({wallet}) | {now_str}: Không có kèo đã tất toán (OPEN={len(open_df)})."

    clean["is_win"] = (clean["total_pnl"] > 0).astype(int)
    clean["month"] = clean["entry_time"].astype(str).str.slice(0, 7).replace("", "Unknown")

    def _calc_z_clust(sub: pd.DataFrame) -> float:
        p = sub["avg_price"].clip(0.02, 0.98)
        c = sub["true_cost"].clip(lower=0.0)
        tmp = pd.DataFrame({"ev": sub["event_id"].values, "std": (c * np.sqrt((1.0 - p) / p)).values})
        grp_std = tmp.groupby("ev", sort=False)["std"].sum()
        denom = float(np.sqrt((grp_std ** 2).sum()))
        return float(sub["total_pnl"].sum()) / denom if denom > 0 else 0.0

    def _agg_table(sub: pd.DataFrame, group_col: str, top_n: int = 8) -> str:
        g = (
            sub.groupby(group_col, dropna=False, observed=False)
            .agg(
                n=("total_pnl", "count"),
                wr=("is_win", "mean"),
                avg_p=("avg_price", "mean"),
                vol=("true_cost", "sum"),
                pnl=("total_pnl", "sum"),
            )
            .sort_values("vol", ascending=False)
            .head(top_n)
        )
        lines = [
            f"  - {idx}: N={int(r.n)}, WR={r.wr*100:.1f}%, AvgP={r.avg_p*100:.1f}c, "
            f"Vol=${r.vol:,.0f}, PnL=${r.pnl:+,.1f} (ROI {r.pnl/max(r.vol, 1)*100:+.1f}%)"
            for idx, r in g.iterrows()
            if r.n > 0
        ]
        return "\n".join(lines) if lines else "  - N/A"

    clean["price_band"] = pd.cut(
        clean["avg_price"],
        bins=[-0.01, 0.35, 0.50, 0.60, 0.85, 1.01],
        labels=["<35c", "35-50c", "50-60c", "60-85c", ">85c"],
    )
    med_cost = float(clean["true_cost"].median())
    if med_cost < 200.0:
        clean["size_band"] = pd.cut(
            clean["true_cost"],
            bins=[-1, 10, 50, 150, 500, 1e9],
            labels=["<10", "10-50", "50-150", "150-500", ">500"],
        )
    else:
        clean["size_band"] = pd.cut(
            clean["true_cost"],
            bins=[-1, 400, 2000, 10000, 20000, 1e9],
            labels=["<400", "400-2k", "2k-10k", "10k-20k", ">20k"],
        )

    tot_vol = float(clean["true_cost"].sum())
    tot_pnl = float(clean["total_pnl"].sum())
    z_clust = _calc_z_clust(clean)
    n_events = int(clean["event_id"].nunique())
    ex_top5 = tot_pnl - float(clean.nlargest(5, "total_pnl")["total_pnl"].sum())
    hedge_share = float(clean.loc[clean["is_hedged"] == 1, "true_cost"].sum()) / max(tot_vol, 1.0) * 100.0

    acc_valid = clean["accum_hours"].dropna()
    hold_valid = clean["hold_hours"].dropna()
    med_accum_str = f"{float(acc_valid.median()):.1f}h" if not acc_valid.empty else "N/A"
    med_hold_str = f"{float(hold_valid.median()):.1f}h" if not hold_valid.empty else "N/A"

    act_matched = clean[(clean["buy_count"] + clean["sell_count"]) > 0]
    zs_pct = float((act_matched["sell_count"] == 0).mean() * 100.0) if not act_matched.empty else 0.0
    act_cov = len(act_matched) / max(len(clean), 1) * 100.0

    clean["_sort_t"] = np.where(clean["exit_time"].astype(str) != "", clean["exit_time"], clean["entry_time"])
    clean_sorted = clean.sort_values("_sort_t", ascending=True).reset_index(drop=True)
    split_idx = int(len(clean_sorted) * 0.7)
    if split_idx >= 5 and (len(clean_sorted) - split_idx) >= 5:
        is_df = clean_sorted.iloc[:split_idx]
        oos_df = clean_sorted.iloc[split_idx:]
        oos_line = (
            f"[Kiểm định Thời gian 70/30 OOS theo exit_time]\n"
            f"  - IS (70% đầu, N={len(is_df)}): WR={is_df['is_win'].mean()*100:.1f}%, "
            f"Vol=${is_df['true_cost'].sum():,.0f}, PnL=${is_df['total_pnl'].sum():+,.1f} "
            f"(ROI {is_df['total_pnl'].sum()/max(is_df['true_cost'].sum(), 1)*100:+.1f}%, Z_clust={_calc_z_clust(is_df):.2f})\n"
            f"  - OOS (30% cuối, N={len(oos_df)}): WR={oos_df['is_win'].mean()*100:.1f}%, "
            f"Vol=${oos_df['true_cost'].sum():,.0f}, PnL=${oos_df['total_pnl'].sum():+,.1f} "
            f"(ROI {oos_df['total_pnl'].sum()/max(oos_df['true_cost'].sum(), 1)*100:+.1f}%, Z_clust={_calc_z_clust(oos_df):.2f})\n"
        )
    else:
        oos_line = ""

    if not open_df.empty:
        open_cost = float(open_df["true_cost"].sum())
        open_upnl = float((open_df["total_pnl"] - open_df["realized_pnl"]).sum())
        active_cnt = int(((open_df["cur_price"] > 0.02) & (open_df["cur_price"] < 0.98)).sum())
        zombie_cnt = len(open_df) - active_cnt
        open_line = (
            f"OPEN: N={len(open_df)} (Active={active_cnt}, Near0/100c={zombie_cnt}), "
            f"Locked=${open_cost:,.0f}, UnrealizedPnL=${open_upnl:+,.2f}\n"
        )
    else:
        open_line = "OPEN: 0 lệnh đang mở\n"

    trunc_banner = (
        "⚠️ WARNING: Dữ liệu chạm trần phân trang (TRUNCATED) — cẩn trọng khi đánh giá lịch sử cũ.\n"
        if is_truncated
        else ""
    )

    return (
        f"AUDIT SUMMARY v{VERSION} | {label} ({wallet}) | {now_str}\n"
        f"{trunc_banner}"
        f"Clean: N={len(clean)} ({n_events} events), WR={clean['is_win'].mean()*100:.1f}%, "
        f"AvgP={clean['avg_price'].mean()*100:.1f}c, Med$=${med_cost:,.1f}, Vol=${tot_vol:,.0f}, "
        f"PnL=${tot_pnl:+,.2f} (ROI {tot_pnl/max(tot_vol, 1)*100:+.2f}%), Z_clust={z_clust:.2f}\n"
        f"Risk: PnL_exTop5=${ex_top5:+,.2f}, ZeroSell={zs_pct:.1f}% (ActCov {act_cov:.0f}%), "
        f"HedgeVol={hedge_share:.1f}%, MedAccum={med_accum_str}, MedHold={med_hold_str}\n"
        f"{open_line}"
        f"{oos_line}"
        f"[Theo Tháng]\n{_agg_table(clean, 'month', 6)}\n"
        f"[Theo Dải Giá]\n{_agg_table(clean, 'price_band', 5)}\n"
        f"[Theo Quy Mô Vốn Ví Gốc]\n{_agg_table(clean, 'size_band', 5)}\n"
        f"[Theo Market Type]\n{_agg_table(clean, 'market_type', 8)}\n"
        f"[Top Giải Đấu / Thành Phố]\n{_agg_table(clean, 'tournament', 8)}"
    )


# ======================== UI ========================
def render_ui() -> None:
    st.title(f"🧬 Polymarket Backtest Extractor v{VERSION}")
    st.caption("Xuất 1 file CSV chuẩn hóa 24 cột (đủ Clean + OPEN) đã vá lỗi PnL $0, giá sau phí, Hedge nhỏ & REDEEMABLE_LOST.")

    col_w, col_n = st.columns([2.2, 1.3])
    wallet_input = col_w.text_input("Địa chỉ ví (0x...) hoặc @username", value=DEFAULT_WALLET)
    custom_name_input = col_n.text_input("Tên file gợi nhớ (tùy chọn)", placeholder="Bỏ trống = tự lấy tên profile")

    if st.button("⚡ TRÍCH XUẤT DỮ LIỆU", type="primary", use_container_width=True):
        with st.spinner("Đang đồng bộ đa luồng & chuẩn hóa sổ cái v2..."):
            try:
                resolved_wallet, preset_name, err_msg = resolve_wallet_only(wallet_input)
                if err_msg:
                    st.error(err_msg)
                    st.stop()

                ledger_df, summary = build_backtest_ledger(resolved_wallet)

                auto_name = preset_name
                if not auto_name:
                    api_prof = sanitize_filename_part(summary.get("detected_profile_name", ""))
                    if api_prof:
                        auto_name = api_prof
                    else:
                        found_name = lookup_profile_name_by_wallet(resolved_wallet)
                        auto_name = sanitize_filename_part(found_name) or f"{resolved_wallet[:6]}_{resolved_wallet[-4:]}"
                    st.session_state.setdefault("wallet_profile_cache", {})[wallet_input.strip().lower()] = (
                        resolved_wallet,
                        auto_name,
                    )

                st.session_state["backtest_pack_v26"] = {
                    "ledger_df": ledger_df,
                    "summary": summary,
                    "resolved_wallet": resolved_wallet,
                    "auto_name": auto_name,
                }
            except Exception as e:
                st.error(f"Lỗi gọi API: {e}")
                st.stop()

    if "backtest_pack_v26" in st.session_state:
        pack = st.session_state["backtest_pack_v26"]
        ledger_df: pd.DataFrame = pack["ledger_df"]
        summary: dict = pack["summary"]
        resolved_wallet: str = pack["resolved_wallet"]
        auto_name: str = pack["auto_name"]

        if ledger_df.empty:
            st.warning(f"Không có dữ liệu cho ví `{resolved_wallet}`.")
        else:
            is_trunc = bool(summary.get("is_truncated", False))
            if is_trunc:
                parts = []
                if summary.get("pos_truncated"):
                    parts.append("Positions (>60k dòng/trạng thái)")
                if summary.get("act_truncated"):
                    parts.append("Activity (>75k giao dịch)")
                st.warning(
                    f"⚠️ **Cảnh báo cắt cụt (Truncation):** Ví quá dày, API đã chạm trần phân trang ở "
                    f"**{' & '.join(parts)}**. File xuất sẽ tự gắn hậu tố `_TRUNC` để AI lưu ý."
                )

            final_label = sanitize_filename_part(custom_name_input) or auto_name
            csv_filename = f"{final_label}_TRUNC.csv" if is_trunc else f"{final_label}.csv"
            csv_bytes = ledger_df.to_csv(index=False).encode("utf-8-sig")
            file_kb = len(csv_bytes) / 1024.0

            fix_notes = []
            if summary.get("fixed_zero_loss_count", 0) > 0:
                fix_notes.append(
                    f"🔧 Khôi phục **{summary['fixed_zero_loss_count']}** kèo thua $0 (`-${summary['fixed_zero_loss_usdc']:,.2f}`)"
                )
            if summary.get("norm_price_count", 0) > 0:
                fix_notes.append(f"📐 Chuẩn hóa giá sau phí **{summary['norm_price_count']}** dòng")
            if summary.get("fixed_lost_fee_count", 0) > 0:
                fix_notes.append(
                    f"🧾 Đồng bộ phí Taker **{summary['fixed_lost_fee_count']}** kèo `L` mới (`-${summary['fixed_lost_fee_usdc']:,.2f}`)"
                )
            if summary.get("cleared_stale_hold_count", 0) > 0:
                fix_notes.append(f"⏱️ Khử `hold_hours` giả **{summary['cleared_stale_hold_count']}** kèo `L`")
            fix_suffix = (" • " + " • ".join(fix_notes)) if fix_notes else ""

            st.caption(
                f"Ví: `{resolved_wallet}` • Profile: **{auto_name}** • "
                f"**{len(ledger_df):,}** dòng ({summary['clean_trades']:,} Clean / {summary['open_count']:,} OPEN) • "
                f"Dung lượng: **{file_kb:,.1f} KB**{fix_suffix}"
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Volume (Mua 1 chiều)", f"${summary['volume']:,.0f}")
            c2.metric("PNL", f"${summary['pnl']:+,.2f}")
            c3.metric("Market", f"{summary['markets']:,}")
            c4.metric("ROI", f"{summary['roi_pct']:+.3f}%")

            st.info(
                f"📊 **Tập chuẩn Backtest (`is_clean = 1`):** "
                f"**{summary['clean_trades']:,}** lệnh ({summary['clean_markets']:,} markets) • "
                f"WR: **{summary['clean_winrate']:.2f}%** • "
                f"PNL: **${summary['clean_pnl']:+,.2f}** • "
                f"ROI: **{summary['clean_roi_pct']:+.3f}%**\n\n"
                f"🔓 **Vị thế đang mở (`status = O`):** "
                f"**{summary['open_count']:,}** lệnh • Vốn giam: **${summary['open_cost']:,.0f}** • "
                f"Unrealized PnL: **${summary['open_unrealized_pnl']:+,.2f}**"
            )

            st.download_button(
                label=f"📥 TẢI FILE CSV CHO AI ({csv_filename})",
                data=csv_bytes,
                file_name=csv_filename,
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )

            with st.expander("📋 Tóm tắt nhanh ~600 tokens (Tùy chọn copy hỏi nhanh không cần tải CSV)", expanded=False):
                digest_txt = build_ai_prompt_digest(
                    ledger_df,
                    resolved_wallet,
                    final_label,
                    is_truncated=is_trunc,
                )
                st.code(digest_txt, language="text")


if __name__ == "__main__":
    render_ui()
