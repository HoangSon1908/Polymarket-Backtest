import math
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st

st.set_page_config(
    page_title="Weather Delay & Adverse Selection Auditor",
    page_icon="🔬",
    layout="wide",
)

# ======================== CONSTANTS ========================
DEFAULT_WALLET = "BeresBalu"
DATA_API = "https://data-api.polymarket.com"
GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"
VN_TZ = timezone(timedelta(hours=7))

DELAY_HORIZONS = (2, 5, 9)  # Khóa cứng 3 mốc (giờ) để tránh Multiple Testing
WEATHER_FEE_RATE = 0.01     # Phí Taker danh mục Weather: 1% * shares * p * (1 - p)
HEDGE_MIN_USDC = 10.0

EVM_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
WEATHER_TEMP_RE = re.compile(
    r"(highest|lowest)\s+temperature|temperature\s+in|°\s*[cf]\b", re.IGNORECASE
)
CITY_RE = re.compile(r"temperature\s+in\s+(.+?)\s+be\s+", re.IGNORECASE)


# ======================== HTTP & HELPERS ========================
@st.cache_resource
def get_session() -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=24, pool_maxsize=24)
    sess.mount("https://", adapter)
    sess.headers.update({"Accept": "application/json", "User-Agent": "Weather-Delay-Auditor/1.1"})
    return sess


def sf(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val) if val not in (None, "") else default
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def to_epoch(val: Any) -> float | None:
    if val in (None, ""):
        return None
    if isinstance(val, (int, float)):
        ts = float(val)
        return ts / 1000.0 if ts > 1e12 else ts
    s = str(val).strip()
    if s.isdigit():
        ts = float(s)
        return ts / 1000.0 if ts > 1e12 else ts
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def fmt_ts_vn(ts: float | None) -> str:
    if ts is None or math.isnan(ts):
        return "—"
    return datetime.fromtimestamp(ts, tz=VN_TZ).strftime("%Y-%m-%d %H:%M")


def extract_city(title: str) -> str:
    m = CITY_RE.search(title or "")
    return m.group(1).strip() if m else "Other"


def resolve_wallet_input(raw_input: str) -> tuple[str, str, str]:
    s = raw_input.strip()
    if not s:
        return "", "", "Vui lòng nhập địa chỉ ví 0x... hoặc @username."
    if EVM_RE.match(s):
        return s.lower(), f"{s[:6]}...{s[-4:]}", ""
    q = s.lstrip("@").strip()
    sess = get_session()
    try:
        r = sess.get(f"{GAMMA_API}/public-search", params={"q": q, "search_profiles": "true"}, timeout=10)
        if r.ok:
            profiles = (r.json() or {}).get("profiles") or []
            q_low = q.lower()
            exact = [
                p for p in profiles
                if any(str(p.get(k) or "").strip().lower() == q_low for k in ("name", "pseudonym", "username"))
            ]
            cand = exact[0] if exact else (profiles[0] if profiles else None)
            if cand:
                addr = str(cand.get("proxyWallet") or cand.get("proxy_wallet") or cand.get("address") or "").strip()
                if EVM_RE.match(addr):
                    lbl = str(cand.get("name") or cand.get("pseudonym") or q).strip()
                    return addr.lower(), lbl, ""
    except Exception:
        pass
    return "", "", f"Không tìm thấy ví cho '{s}'. Hãy dán thẳng địa chỉ 0x..."


# ======================== DATA API v2 (CURSOR-ONLY) ========================
def fetch_v2_cursor(
    endpoint: str,
    base_params: dict[str, Any],
    max_pages: int = 30,
) -> tuple[list[dict], str]:
    """Kéo dữ liệu chuẩn Polymarket Data API v2 (Cursor-only), trả về (rows, error_msg)."""
    sess = get_session()
    params = dict(base_params)
    results: list[dict] = []
    seen_cursors: set[str] = set()
    last_err = ""

    for _ in range(max_pages):
        resp = None
        for attempt in range(3):
            try:
                resp = sess.get(f"{DATA_API}{endpoint}", params=params, timeout=15)
                if resp.status_code == 429:
                    last_err = "HTTP 429 (Rate limit)"
                    time.sleep(1.0 * (attempt + 1))
                    continue
                if not resp.ok:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:160]}"
                    return results, last_err
                last_err = ""
                break
            except Exception as exc:
                last_err = str(exc)[:160]
                if attempt == 2:
                    return results, last_err
                time.sleep(0.6)

        if resp is None or not resp.ok:
            break

        payload = resp.json()
        if isinstance(payload, list):
            results.extend(payload)
            break
        batch = payload.get("data") or []
        results.extend(batch)
        pag = payload.get("pagination") or {}
        nxt = pag.get("next_cursor") or payload.get("next_cursor")
        has_more = pag.get("has_more", True) if pag else bool(nxt)
        if not nxt or nxt == "LTE=" or not has_more or nxt in seen_cursors or not batch:
            break
        seen_cursors.add(nxt)
        params = dict(base_params)
        params["cursor"] = nxt

    return results, last_err


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_settled_weather_ledger(
    wallet: str,
    max_pos_pages: int = 12,
    max_act_pages: int = 15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Kéo toàn bộ vị thế đã tất toán từ /v2/positions (CLOSED, REDEEMABLE, REDEEMABLE_LOST, MERGEABLE)
    kết hợp /v2/activity (không ép tham số type để tránh HTTP 400, lọc BUY trong Python).
    """
    statuses = ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST", "MERGEABLE")
    raw_pos: list[dict] = []
    pos_errors: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {
            pool.submit(
                fetch_v2_cursor,
                "/v2/positions",
                {"user": wallet, "status": st_name, "limit": 500},
                max_pos_pages,
            ): st_name
            for st_name in statuses
        }
        fut_act = pool.submit(
            fetch_v2_cursor,
            "/v2/activity",
            {"user": wallet, "limit": 500},
            max_act_pages,
        )
        for fut, st_name in futs.items():
            items, err = fut.result()
            if err:
                pos_errors[st_name] = err
            for item in items:
                item["_status"] = st_name
                raw_pos.append(item)
        raw_act, act_err = fut_act.result()

    # Gom thời điểm BUY & vốn BUY từ /v2/activity theo token_id và (condition_id, outcome)
    act_by_tid: dict[str, dict[str, float]] = {}
    act_by_co: dict[str, dict[str, float]] = {}
    buy_events_cnt = 0

    for ev in raw_act:
        side = str(ev.get("side") or ev.get("action") or "").strip().upper()
        ev_type = str(ev.get("type") or ev.get("activity_type") or "").strip().upper()
        if side != "BUY" and ev_type != "BUY":
            continue
        ts = to_epoch(ev.get("timestamp") or ev.get("created_at") or ev.get("match_time"))
        if ts is None:
            continue
        buy_events_cnt += 1
        tid = str(ev.get("token_id") or ev.get("asset") or ev.get("asset_id") or "").strip()
        cid = str(ev.get("condition_id") or ev.get("conditionId") or "").strip()
        out_l = str(ev.get("outcome") or "").strip().lower()
        usdc = sf(ev.get("usdc_amount") or ev.get("usdc_size") or ev.get("usdcSize") or ev.get("amount"))

        for store, key in ((act_by_tid, tid), (act_by_co, f"{cid}:{out_l}" if (cid and out_l) else "")):
            if not key:
                continue
            rec = store.get(key)
            if rec is None:
                store[key] = {"first_ts": ts, "last_ts": ts, "buy_usdc": usdc, "buy_cnt": 1.0}
            else:
                rec["first_ts"] = min(rec["first_ts"], ts)
                rec["last_ts"] = max(rec["last_ts"], ts)
                rec["buy_usdc"] += usdc
                rec["buy_cnt"] += 1.0

    # Dedup theo token_id
    prio = {"CLOSED": 4, "REDEEMABLE": 3, "REDEEMABLE_LOST": 2, "MERGEABLE": 1}
    by_tid: dict[str, dict] = {}
    for p in raw_pos:
        tid = str(p.get("token_id") or p.get("asset") or p.get("asset_id") or "").strip()
        if not tid:
            continue
        old = by_tid.get(tid)
        if old is None or prio.get(p["_status"], 0) > prio.get(old["_status"], 0):
            by_tid[tid] = p

    cid_outcomes: dict[str, set[str]] = {}
    rows: list[dict] = []
    act_matched_cnt = 0

    for tid, p in by_tid.items():
        title = str(p.get("title") or p.get("question") or "").strip()
        if not WEATHER_TEMP_RE.search(title):
            continue
        outcome = str(p.get("outcome") or p.get("side") or "").strip()
        cid = str(p.get("condition_id") or p.get("conditionId") or "").strip()
        avg_p = sf(p.get("avg_price") or p.get("avgPrice"))
        if not (0.01 <= avg_p <= 0.99):
            continue

        realized = sf(p.get("realized_pnl") or p.get("realizedPnl"))
        unrealized = sf(p.get("unrealized_pnl") or p.get("unrealizedPnl"))
        total_pnl = realized + unrealized

        act = act_by_tid.get(tid) or act_by_co.get(f"{cid}:{outcome.lower()}")
        if act is not None:
            act_matched_cnt += 1

        pos_cost = sf(p.get("entry_cost_usdc") or p.get("total_cost_usdc") or p.get("initial_value"))
        act_cost = act["buy_usdc"] if act else 0.0
        true_cost = max(pos_cost, act_cost)

        if true_cost <= 0.05:
            if total_pnl < -0.05:
                true_cost = abs(total_pnl)
            elif total_pnl > 0.05 and avg_p < 0.99:
                true_cost = total_pnl * avg_p / (1.0 - avg_p)
        if true_cost <= 0.10:
            continue

        shares = sf(p.get("total_bought_size") or p.get("initial_size") or p.get("current_size"))
        if shares <= 0.1 and avg_p > 0:
            shares = true_cost / avg_p

        entry_ts = (
            (act["first_ts"] if act else None)
            or to_epoch(p.get("first_entry_at") or p.get("created_at") or p.get("last_event_at"))
        )
        last_ts = (
            (act["last_ts"] if act else None)
            or to_epoch(p.get("last_event_at") or p.get("updated_at"))
            or entry_ts
        )
        if entry_ts is None:
            continue

        if cid and true_cost >= HEDGE_MIN_USDC:
            cid_outcomes.setdefault(cid, set()).add(outcome.lower())

        dt_vn = datetime.fromtimestamp(entry_ts, tz=VN_TZ)
        rows.append({
            "token_id": tid,
            "condition_id": cid,
            "title": title,
            "city": extract_city(title),
            "outcome": outcome,
            "status": p["_status"],
            "has_act_ts": int(act is not None),
            "entry_ts": float(entry_ts),
            "last_ts": float(last_ts),
            "entry_time_vn": dt_vn.strftime("%Y-%m-%d %H:%M"),
            "month": dt_vn.strftime("%Y-%m"),
            "avg_price": round(avg_p, 4),
            "shares": round(shares, 1),
            "true_cost": round(true_cost, 2),
            "total_pnl": round(total_pnl, 2),
            "is_win": int(total_pnl > 0.0),
        })

    diag = {
        "raw_pos_cnt": len(raw_pos),
        "raw_act_cnt": len(raw_act),
        "buy_events_cnt": buy_events_cnt,
        "act_matched_cnt": act_matched_cnt,
        "act_err": act_err,
        "pos_errors": pos_errors,
    }
    if not rows:
        return pd.DataFrame(), diag

    df = pd.DataFrame(rows)
    df["is_hedged"] = df["condition_id"].apply(lambda c: int(bool(c) and len(cid_outcomes.get(c, set())) >= 2))
    df = df.sort_values("entry_ts").reset_index(drop=True)
    return df, diag


# ======================== CLOB PRICE HISTORY FETCHER ========================
def _pick_price_at(
    pts: list[tuple[float, float]],
    target_ts: float,
    max_back_sec: float = 6 * 3600.0,
    max_fwd_sec: float = 3 * 3600.0,
) -> float | None:
    """
    Ưu tiên lấy giá giao dịch gần nhất TRƯỚC HOẶC TẠI target_ts (forward-fill tối đa 6h).
    Nếu không có điểm trước đó, lấy điểm gần nhất sau target_ts trong vòng 3h.
    """
    if not pts:
        return None
    last_before: tuple[float, float] | None = None
    first_after: tuple[float, float] | None = None

    for t, p in pts:
        if t <= target_ts:
            last_before = (t, p)
        else:
            first_after = (t, p)
            break

    if last_before is not None and (target_ts - last_before[0]) <= max_back_sec:
        return last_before[1]
    if first_after is not None and (first_after[0] - target_ts) <= max_fwd_sec:
        return first_after[1]
    return None


def fetch_single_token_delayed_prices(
    token_id: str,
    base_ts: float,
    horizons: tuple[int, ...] = DELAY_HORIZONS,
) -> dict[str, Any]:
    sess = get_session()
    max_h = max(horizons)
    start_ts = int(base_ts - 6 * 3600)
    end_ts = int(base_ts + (max_h + 4) * 3600)

    hist: list[dict] = []
    status_tag = "EMPTY"

    param_variants = (
        {"market": token_id, "interval": "max", "fidelity": 60},
        {"market": token_id, "interval": "max"},
        {"market": token_id, "startTs": start_ts, "endTs": end_ts, "fidelity": 60},
    )

    for params in param_variants:
        for attempt in range(2):
            try:
                r = sess.get(f"{CLOB_API}/prices-history", params=params, timeout=12)
                status_tag = f"HTTP_{r.status_code}"
                if r.status_code == 429:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                if r.ok:
                    d = r.json() or {}
                    hist = d.get("history") or []
                break
            except Exception as exc:
                status_tag = f"ERR_{type(exc).__name__}"
                time.sleep(0.4)
        if hist:
            break

    pts: list[tuple[float, float]] = []
    for h in hist:
        t = to_epoch(h.get("t"))
        p = sf(h.get("p"), -1.0)
        if t is not None and 0.0 <= p <= 1.0:
            pts.append((t, p))
    pts.sort(key=lambda x: x[0])

    out: dict[str, Any] = {
        "token_id": token_id,
        "clob_status": status_tag,
        "hist_pts": len(pts),
        "hist_min_ts": pts[0][0] if pts else np.nan,
        "hist_max_ts": pts[-1][0] if pts else np.nan,
    }
    for h in horizons:
        out[f"p_{h}h"] = _pick_price_at(pts, base_ts + h * 3600.0)
    return out


# ======================== 4-AXIS ANTI-OVERFIT ENGINE ========================
def calc_group_metrics(
    sub: pd.DataFrame,
    price_col: str,
    spread_c: float,
    use_taker_fee: bool,
    n_boot: int = 3000,
) -> dict[str, Any]:
    df = sub.dropna(subset=[price_col]).copy()
    n = len(df)
    if n == 0:
        return {"N": 0}

    p_mid = df[price_col].values.astype(float)
    p_exec = np.clip(p_mid + spread_c / 100.0, 0.01, 0.995)
    win = df["is_win"].values.astype(float)

    fee = (WEATHER_FEE_RATE * p_exec * (1.0 - p_exec)) if use_taker_fee else np.zeros_like(p_exec)
    pnl_raw = np.where(win == 1.0, 1.0 - p_mid, -p_mid)
    pnl_net = np.where(win == 1.0, 1.0 - p_exec - fee, -p_exec - fee)

    vol_mid = p_mid.sum()
    vol_net = p_exec.sum()
    wr = win.mean() * 100.0
    avg_entry = df["avg_price"].mean() * 100.0
    avg_delay = p_mid.mean() * 100.0
    edge_pp = wr - avg_delay

    raw_roi = pnl_raw.sum() / vol_mid * 100.0
    net_roi = pnl_net.sum() / vol_net * 100.0

    var_net = np.sum(p_mid * (1.0 - p_mid))
    z_net = pnl_net.sum() / math.sqrt(var_net) if var_net > 0 else 0.0

    is_mask = (df["month"] < "2026-12").values
    oos_mask = (df["month"] >= "2026-12").values
    if is_mask.sum() >= 5 and oos_mask.sum() >= 5:
        is_roi = pnl_net[is_mask].sum() / p_exec[is_mask].sum() * 100.0
        oos_roi = pnl_net[oos_mask].sum() / p_exec[oos_mask].sum() * 100.0
        time_lbl = f"{is_roi:+.1f}% / {oos_roi:+.1f}%"
    else:
        sp = max(1, int(n * 0.7))
        is_roi = pnl_net[:sp].sum() / p_exec[:sp].sum() * 100.0
        oos_roi = pnl_net[sp:].sum() / p_exec[sp:].sum() * 100.0 if sp < n else float("nan")
        time_lbl = f"{is_roi:+.1f}% / {oos_roi:+.1f}%" if not math.isnan(oos_roi) else f"{is_roi:+.1f}% / —"

    df["_pnl_net"] = pnl_net
    df["_vol_net"] = p_exec
    c_pnl = df.groupby("city")["_pnl_net"].sum()
    best_c = str(c_pnl.idxmax()) if not c_pnl.empty else "—"
    logo_df = df[df["city"] != best_c]
    logo_roi = (logo_df["_pnl_net"].sum() / logo_df["_vol_net"].sum() * 100.0) if len(logo_df) > 0 else 0.0

    ex_top5_roi = (
        df.sort_values("_pnl_net", ascending=False).iloc[5:]["_pnl_net"].sum()
        / df.sort_values("_pnl_net", ascending=False).iloc[5:]["_vol_net"].sum()
        * 100.0
        if n > 6 else float("nan")
    )
    ex_bot3_roi = (
        df.sort_values("_pnl_net", ascending=True).iloc[3:]["_pnl_net"].sum()
        / df.sort_values("_pnl_net", ascending=True).iloc[3:]["_vol_net"].sum()
        * 100.0
        if n > 4 else float("nan")
    )

    rng = np.random.default_rng(42)
    idx = rng.integers(0, n, size=(n_boot, n))
    bp = pnl_net[idx].sum(axis=1)
    bv = p_exec[idx].sum(axis=1)
    broi = bp / bv * 100.0
    p_pos = float((bp > 0).mean() * 100.0)
    ci_l, ci_h = np.percentile(broi, [2.5, 97.5])

    cum = np.cumsum(pnl_net)
    pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    mdd_sh = float((cum - pk).min())

    return {
        "N": n,
        "W/L": f"{int(win.sum())}/{n - int(win.sum())}",
        "WR%": round(wr, 1),
        "Whale TB": round(avg_entry, 1),
        "Giá trễ TB": round(avg_delay, 1),
        "Edge (pp)": round(edge_pp, 2),
        "Raw ROI%": round(raw_roi, 2),
        "Net ROI%": round(net_roi, 2),
        "Z-score": round(z_net, 2),
        "IS / OOS (T12)": time_lbl,
        "LOGO": f"{logo_roi:+.1f}% (-{best_c})",
        "Ex-Top5 ROI%": round(ex_top5_roi, 1) if not math.isnan(ex_top5_roi) else np.nan,
        "Ex-Bot3 ROI%": round(ex_bot3_roi, 1) if not math.isnan(ex_bot3_roi) else np.nan,
        "Boot P(>0)": f"{p_pos:.1f}% [{ci_l:+.1f}%, {ci_h:+.1f}%]",
        "MDD (sh)": round(mdd_sh, 2),
        "_is_roi": is_roi,
        "_oos_roi": oos_roi,
        "_pnl_arr": pnl_net,
        "_vol_arr": p_exec,
    }


def perm_test_two_groups(a_pnl: np.ndarray, a_vol: np.ndarray, b_pnl: np.ndarray, b_vol: np.ndarray, n_perm: int = 5000) -> float:
    if len(a_pnl) < 3 or len(b_pnl) < 3:
        return float("nan")
    obs = (a_pnl.sum() / a_vol.sum()) - (b_pnl.sum() / b_vol.sum())
    all_p = np.concatenate([a_pnl, b_pnl])
    all_v = np.concatenate([a_vol, b_vol])
    na = len(a_pnl)
    rng = np.random.default_rng(42)
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(all_p))
        ia, ib = perm[:na], perm[na:]
        diff = (all_p[ia].sum() / all_v[ia].sum()) - (all_p[ib].sum() / all_v[ib].sum())
        if abs(diff) >= abs(obs):
            cnt += 1
    return cnt / n_perm


# ======================== UI & MAIN FLOW ========================
if "audit_df" not in st.session_state:
    st.session_state.update({"audit_df": None, "diag": {}, "wallet_lbl": "", "run_ts": ""})

with st.sidebar:
    st.header("🔬 Cấu hình Kiểm định Độ trễ")
    wallet_in = st.text_input("Ví Whale (0x... hoặc @username)", value=DEFAULT_WALLET).strip()
    anchor_mode = st.radio(
        "Mốc tính độ trễ (+2h / +5h / +9h)",
        ["Lần mua ĐẦU (entry_time)", "Lần mua CUỐI (last_buy_time)"],
        index=0,
    )
    scope_mode = st.radio(
        "Tập mẫu kiểm định",
        [
            "Toàn bộ 45–80¢ (Mọi size — Power cao)",
            "Chỉ Full-size >= 120sh (Khớp Scanner)",
        ],
        index=0,
    )
    only_act_ts = st.checkbox(
        "Chỉ tính kèo có giờ mua thật từ /v2/activity",
        value=True,
        help="Loại các kèo cũ không còn trong cửa sổ activity (vốn bị rơi về giờ Redeem sau khi kèo đã đóng).",
    )
    st.divider()
    spread_c = st.slider("Haircut Spread trên Mid-price (¢)", 0.0, 3.0, 1.0, 0.5)
    use_taker_fee = st.checkbox("Trừ phí Taker Weather 1%·p(1-p)", value=True)
    workers = st.slider("Luồng kéo CLOB song song", 4, 16, 8, 2)
    max_pages = st.slider("Số trang API v2 tối đa (×500)", 4, 25, 15, 1)

st.title("🔬 Weather Delay & Adverse Selection Auditor")
st.caption(
    "Kiểm định độc lập sự suy giảm Win Rate & ROI khi khớp muộn (+2h / +5h / +9h) so với ví gốc "
    "bằng Polymarket Data API v2 (Cursor-only) + CLOB `/prices-history`."
)

run_btn = st.button("🚀 KÉO DỮ LIỆU & CHẠY KIỂM ĐỊNH", type="primary")

if run_btn:
    addr, lbl, err = resolve_wallet_input(wallet_in)
    if err:
        st.error(err)
    else:
        with st.spinner(f"Bước 1/2: Đang kéo sổ cái Weather & Activity của {lbl} qua Data API v2..."):
            ledger, diag = fetch_settled_weather_ledger(addr, max_pos_pages=max_pages, max_act_pages=max_pages)

        if ledger.empty:
            st.warning("Không tìm thấy vị thế Weather đã tất toán nào.")
        else:
            base = ledger[
                (ledger["outcome"].str.lower() == "yes")
                & (ledger["is_hedged"] == 0)
                & (ledger["avg_price"] >= 0.45)
                & (ledger["avg_price"] <= 0.80)
            ].copy().reset_index(drop=True)

            if base.empty:
                st.warning("Không có kèo Weather Yes 45–80¢ nào đạt chuẩn.")
            else:
                ts_col = "entry_ts" if "ĐẦU" in anchor_mode else "last_ts"
                prog = st.progress(0.0, text=f"Bước 2/2: Đang kéo CLOB /prices-history cho {len(base)} kèo...")
                results_map: dict[str, dict[str, Any]] = {}
                total = len(base)

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {
                        pool.submit(
                            fetch_single_token_delayed_prices,
                            str(row["token_id"]),
                            float(row[ts_col]),
                            DELAY_HORIZONS,
                        ): str(row["token_id"])
                        for _, row in base.iterrows()
                    }
                    done = 0
                    for fut in as_completed(futs):
                        res_item = fut.result()
                        results_map[res_item["token_id"]] = res_item
                        done += 1
                        if done % 10 == 0 or done == total:
                            prog.progress(done / total, text=f"Bước 2/2: Đã kéo {done}/{total} kèo từ CLOB...")
                prog.empty()

                hist_df = pd.DataFrame(results_map.values())
                merged = base.merge(hist_df, on="token_id", how="left")
                for h in DELAY_HORIZONS:
                    merged[f"diff_{h}h_c"] = (merged[f"p_{h}h"] - merged["avg_price"]) * 100.0

                diag["clob_status_counts"] = dict(Counter(merged["clob_status"].fillna("NA")))
                diag["hist_nonempty"] = int((merged["hist_pts"].fillna(0) > 0).sum())
                diag["base_act_matched"] = int(merged["has_act_ts"].sum())

                st.session_state["audit_df"] = merged
                st.session_state["diag"] = diag
                st.session_state["wallet_lbl"] = f"{lbl} ({addr[:6]}...{addr[-4:]})"
                st.session_state["run_ts"] = datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y")

df_all = st.session_state["audit_df"]
diag = st.session_state["diag"]

if df_all is not None and not df_all.empty:
    work = df_all.copy()
    if only_act_ts:
        work = work[work["has_act_ts"] == 1].copy()
    if "120sh" in scope_mode:
        work = work[work["shares"] >= 120.0].copy()

    st.success(
        f"🕒 {st.session_state['run_ts']} • Ví: **{st.session_state['wallet_lbl']}** • "
        f"Tập đang xem: **{len(work)} / {len(df_all)} kèo** "
        f"(IS T9–T11: {(work['month'] < '2026-12').sum()} | OOS T12: {(work['month'] >= '2026-12').sum()})"
    )

    # Khung chẩn đoán API (tự mở nếu độ phủ bằng 0 để không bao giờ bị mù lỗi)
    cov_5h_all = int(work["p_5h"].notna().sum()) if len(work) else 0
    with st.expander("🩺 Chẩn đoán API & Độ phủ dữ liệu CLOB", expanded=(cov_5h_all == 0)):
        st.write(
            f"- `/v2/positions`: `{diag.get('raw_pos_cnt', 0)}` dòng | Lỗi: `{diag.get('pos_errors') or 'Không'}`\n"
            f"- `/v2/activity`: `{diag.get('raw_act_cnt', 0)}` dòng (`{diag.get('buy_events_cnt', 0)}` lệnh BUY) | "
            f"Khớp giờ mua thật: **`{diag.get('base_act_matched', 0)} / {len(df_all)}`** kèo | Lỗi: `{diag.get('act_err') or 'Không'}`\n"
            f"- CLOB `/prices-history`: `{diag.get('clob_status_counts', {})}` | "
            f"Số kèo có lịch sử giá (`hist_pts > 0`): **`{diag.get('hist_nonempty', 0)} / {len(df_all)}`**"
        )
        samp = df_all.tail(3)[["token_id", "title", "has_act_ts", "entry_time_vn", "clob_status", "hist_pts", "hist_min_ts", "hist_max_ts", "p_5h"]].copy()
        samp["hist_min_vn"] = samp["hist_min_ts"].apply(lambda x: fmt_ts_vn(None if pd.isna(x) else float(x)))
        samp["hist_max_vn"] = samp["hist_max_ts"].apply(lambda x: fmt_ts_vn(None if pd.isna(x) else float(x)))
        st.dataframe(samp[["title", "has_act_ts", "entry_time_vn", "clob_status", "hist_pts", "hist_min_vn", "hist_max_vn", "p_5h"]], use_container_width=True, hide_index=True)

    # ---- BẢNG 1: TỔNG QUAN 3 MỐC ĐỘ TRỄ (+2h / +5h / +9h) ----
    st.subheader("1. So sánh Tổng quan 3 mốc độ trễ: Giá GIẢM (< 0¢) vs Giá GIỮ/TĂNG (>= 0¢)")
    summary_rows = []
    for h in DELAY_HORIZONS:
        p_col, d_col = f"p_{h}h", f"diff_{h}h_c"
        valid_h = work.dropna(subset=[p_col])
        g_down = valid_h[valid_h[d_col] < 0.0]
        g_up = valid_h[valid_h[d_col] >= 0.0]
        m_down = calc_group_metrics(g_down, p_col, spread_c, use_taker_fee, n_boot=2000)
        m_up = calc_group_metrics(g_up, p_col, spread_c, use_taker_fee, n_boot=2000)
        p_perm = (
            perm_test_two_groups(m_up["_pnl_arr"], m_up["_vol_arr"], m_down["_pnl_arr"], m_down["_vol_arr"])
            if m_down["N"] >= 3 and m_up["N"] >= 3 else float("nan")
        )
        for grp_lbl, md in ((f"+{h}h • 📉 Giá GIẢM (<0¢)", m_down), (f"+{h}h • 📈 Giá GIỮ/TĂNG (>=0¢)", m_up)):
            if md["N"] == 0:
                continue
            summary_rows.append({
                "Mốc & Nhóm": grp_lbl,
                "N": md["N"],
                "WR%": md["WR%"],
                "Giá trễ TB (¢)": md["Giá trễ TB"],
                "Edge (pp)": md["Edge (pp)"],
                "Raw ROI%": md["Raw ROI%"],
                "Net ROI%": md["Net ROI%"],
                "Z-score": md["Z-score"],
                "IS / OOS (T12)": md["IS / OOS (T12)"],
                "LOGO": md["LOGO"],
                "Boot P(>0) & 95% CI": md["Boot P(>0)"],
                "p-perm (Tăng vs Giảm)": f"{p_perm:.4f}" if not math.isnan(p_perm) else "—",
            })
    if summary_rows:
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    else:
        st.warning("Chưa có kèo nào khớp được giá lịch sử từ CLOB — hãy xem khung **🩺 Chẩn đoán API** ngay phía trên.")

    # ---- BẢNG 2: CHI TIẾT 4 TRỤC CHỐNG OVERFIT THEO TỪNG DẢI BIẾN ĐỘNG ----
    st.subheader("2. Chi tiết 4 trục chống Overfit theo Dải biến động giá")
    sel_h = st.radio(
        "Chọn mốc độ trễ phân tích sâu:",
        options=list(DELAY_HORIZONS),
        index=1,
        horizontal=True,
        format_func=lambda x: f"+{x} giờ",
    )

    p_col, d_col = f"p_{sel_h}h", f"diff_{sel_h}h_c"
    vh = work.dropna(subset=[p_col]).copy()
    cov_pct = len(vh) / len(work) * 100.0 if len(work) else 0.0
    st.caption(f"Độ phủ dữ liệu CLOB tại mốc **+{sel_h}h**: **{len(vh)} / {len(work)} kèo ({cov_pct:.1f}%)**.")

    buckets = [
        ("A. Toàn tập gốc (Không chặn)", vh),
        ("B. Chỉ Giá GIỮ/TĂNG (>= 0¢)", vh[vh[d_col] >= 0.0]),
        ("C. Chỉ Giá GIẢM (< 0¢)", vh[vh[d_col] < 0.0]),
        ("   ├─ Giảm sâu (<= -5¢)", vh[vh[d_col] <= -5.0]),
        ("   ├─ Giảm vừa (-5¢ đến -2¢)", vh[(vh[d_col] > -5.0) & (vh[d_col] <= -2.0)]),
        ("   └─ Giảm nhẹ (-2¢ đến 0¢)", vh[(vh[d_col] > -2.0) & (vh[d_col] < 0.0)]),
        ("D. Chặn Dao rơi sâu (> -5¢)", vh[vh[d_col] > -5.0]),
        ("E. Chặn Thủng sàn 45¢ (p_delay >= 45¢)", vh[vh[p_col] >= 0.45]),
    ]

    det_rows = []
    for lbl, sub in buckets:
        md = calc_group_metrics(sub, p_col, spread_c, use_taker_fee, n_boot=3000)
        if md["N"] == 0:
            continue
        det_rows.append({
            "Nhóm kiểm định": lbl,
            "N": md["N"],
            "W/L": md["W/L"],
            "WR%": md["WR%"],
            "Whale TB (¢)": md["Whale TB"],
            "Trễ TB (¢)": md["Giá trễ TB"],
            "Edge (pp)": md["Edge (pp)"],
            "Raw ROI%": md["Raw ROI%"],
            "Net ROI%": md["Net ROI%"],
            "Z": md["Z-score"],
            "IS / OOS (T12)": md["IS / OOS (T12)"],
            "LOGO": md["LOGO"],
            "Ex-Top5%": md["Ex-Top5 ROI%"],
            "Ex-Bot3%": md["Ex-Bot3 ROI%"],
            "Boot P(>0) & 95% CI": md["Boot P(>0)"],
            "MDD (sh)": md["MDD (sh)"],
        })

    if det_rows:
        st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)

    # ---- KẾT LUẬN TỰ ĐỘNG ----
    m_drop = calc_group_metrics(vh[vh[d_col] < 0.0], p_col, spread_c, use_taker_fee, n_boot=2000)
    if len(vh) == 0 or m_drop["N"] == 0:
        st.warning(f"⚠️ **Mốc +{sel_h}h:** Chưa có dữ liệu giá lịch sử CLOB để kết luận (hãy kiểm tra khung Chẩn đoán API phía trên).")
    elif m_drop["N"] >= 30 and m_drop["Net ROI%"] < 0 and m_drop["_is_roi"] < 0 and m_drop["_oos_roi"] < 0 and m_drop["Z-score"] <= -1.65:
        st.error(
            f"🛑 **KẾT LUẬN (Mốc +{sel_h}h): ĐẠT CHUẨN CHẶN** — Nhóm Giá Giảm âm đồng nhất cả IS lẫn OOS T12 "
            f"(N={m_drop['N']}, Net ROI={m_drop['Net ROI%']:+.2f}%, Z={m_drop['Z-score']:+.2f})."
        )
    elif m_drop["N"] >= 20 and m_drop["Net ROI%"] < 0:
        st.warning(
            f"⚠️ **KẾT LUẬN (Mốc +{sel_h}h): CHƯA ĐỦ MẪU / CHỈ PAPER-TRACK** — Nhóm Giá Giảm đang âm nhẹ "
            f"(N={m_drop['N']}, Net ROI={m_drop['Net ROI%']:+.2f}%, Z={m_drop['Z-score']:+.2f}), chưa vượt ngưỡng bác bỏ đồng nhất IS/OOS. Giữ nguyên trạng thái BẢO THỦ."
        )
    else:
        st.info(
            f"✅ **KẾT LUẬN (Mốc +{sel_h}h): BÁC BỎ GIẢ THUYẾT CHẶN** — Nhóm Giá Giảm vẫn có Net ROI không âm rõ rệt "
            f"(N={m_drop['N']}, Net ROI={m_drop.get('Net ROI%', 0):+.2f}%, Z={m_drop.get('Z-score', 0):+.2f}). Không cần thêm bộ lọc chặn giá giảm."
        )

    csv_bytes = work.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "📥 Tải toàn bộ dữ liệu kiểm định (.csv)",
        data=csv_bytes,
        file_name=f"weather_delay_audit_{datetime.now(VN_TZ).strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )
