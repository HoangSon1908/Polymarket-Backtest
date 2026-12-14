import math
import re
import time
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

DELAY_HORIZONS = (2, 5, 9)  # Khóa trước 3 mốc (giờ) từ entry_time để chống Multiple Testing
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
    sess.headers.update({"Accept": "application/json", "User-Agent": "Weather-Delay-Auditor/1.0"})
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


def extract_city(title: str) -> str:
    m = CITY_RE.search(title or "")
    if m:
        return m.group(1).strip()
    return "Other"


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
def fetch_v2_cursor(endpoint: str, base_params: dict[str, Any], max_pages: int = 30) -> list[dict]:
    """Kéo dữ liệu chuẩn Polymarket Data API v2 (Cursor-only, không dùng v1/offset)."""
    sess = get_session()
    params = dict(base_params)
    results: list[dict] = []
    seen_cursors: set[str] = set()

    for _ in range(max_pages):
        resp = None
        for attempt in range(3):
            try:
                resp = sess.get(f"{DATA_API}{endpoint}", params=params, timeout=15)
                if resp.status_code == 429:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                break
            except Exception:
                if attempt == 2:
                    return results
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
    return results


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_settled_weather_ledger(wallet: str, max_pos_pages: int = 12, max_act_pages: int = 12) -> pd.DataFrame:
    """
    Kéo toàn bộ vị thế đã tất toán từ /v2/positions (CLOSED, REDEEMABLE, REDEEMABLE_LOST, MERGEABLE)
    kết hợp /v2/activity (TRADE) để lấy chính xác thời điểm vào lệnh đầu/cuối và vốn thực tế.
    """
    statuses = ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST", "MERGEABLE")
    raw_pos: list[dict] = []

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
            {"user": wallet, "type": "TRADE", "limit": 500},
            max_act_pages,
        )
        for fut, st_name in futs.items():
            for item in fut.result():
                item["_status"] = st_name
                raw_pos.append(item)
        raw_act = fut_act.result()

    # Gom thời điểm BUY & vốn BUY từ /v2/activity theo token_id
    act_map: dict[str, dict[str, float]] = {}
    for ev in raw_act:
        side = str(ev.get("side") or ev.get("action") or "").upper()
        if side != "BUY":
            continue
        tid = str(ev.get("token_id") or ev.get("asset") or "").strip()
        ts = to_epoch(ev.get("timestamp") or ev.get("created_at"))
        usdc = sf(ev.get("usdc_amount") or ev.get("usdcSize") or ev.get("amount"))
        if not tid or ts is None:
            continue
        rec = act_map.get(tid)
        if rec is None:
            act_map[tid] = {"first_ts": ts, "last_ts": ts, "buy_usdc": usdc, "buy_cnt": 1.0}
        else:
            rec["first_ts"] = min(rec["first_ts"], ts)
            rec["last_ts"] = max(rec["last_ts"], ts)
            rec["buy_usdc"] += usdc
            rec["buy_cnt"] += 1.0

    # Dedup theo token_id (ưu tiên trạng thái đã tất toán rõ ràng)
    prio = {"CLOSED": 4, "REDEEMABLE": 3, "REDEEMABLE_LOST": 2, "MERGEABLE": 1}
    by_tid: dict[str, dict] = {}
    for p in raw_pos:
        tid = str(p.get("token_id") or p.get("asset") or "").strip()
        if not tid:
            continue
        old = by_tid.get(tid)
        if old is None or prio.get(p["_status"], 0) > prio.get(old["_status"], 0):
            by_tid[tid] = p

    # Phát hiện Hedge 2 đầu (cùng condition_id có >= 2 outcome vốn >= HEDGE_MIN_USDC)
    cid_outcomes: dict[str, set[str]] = {}
    rows: list[dict] = []

    for tid, p in by_tid.items():
        title = str(p.get("title") or p.get("question") or "").strip()
        if not WEATHER_TEMP_RE.search(title):
            continue
        outcome = str(p.get("outcome") or p.get("side") or "").strip()
        cid = str(p.get("condition_id") or p.get("conditionId") or "").strip()
        avg_p = sf(p.get("avg_price") or p.get("avgPrice"))
        if not (0.01 <= avg_p <= 0.99):
            continue

        # Chuẩn Data API v2: total_pnl = realized_pnl + unrealized_pnl
        realized = sf(p.get("realized_pnl") or p.get("realizedPnl"))
        unrealized = sf(p.get("unrealized_pnl") or p.get("unrealizedPnl"))
        total_pnl = realized + unrealized

        act = act_map.get(tid)
        pos_cost = sf(p.get("entry_cost_usdc") or p.get("total_cost_usdc") or p.get("initial_value"))
        act_cost = act["buy_usdc"] if act else 0.0
        true_cost = max(pos_cost, act_cost)

        # Fallback khôi phục vốn nếu vị thế CLOSED cũ trả entry_cost_usdc = 0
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

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["is_hedged"] = df["condition_id"].apply(lambda c: int(bool(c) and len(cid_outcomes.get(c, set())) >= 2))
    df = df.sort_values("entry_ts").reset_index(drop=True)
    return df


# ======================== CLOB PRICE HISTORY FETCHER ========================
def _pick_price_at(history: list[dict], target_ts: float, max_gap_sec: float = 7200.0) -> float | None:
    """Lấy giá Mid/Last-trade gần target_ts nhất (chấp nhận độ lệch tối đa 2h)."""
    if not history:
        return None
    pts = []
    for h in history:
        t = to_epoch(h.get("t"))
        p = sf(h.get("p"), -1.0)
        if t is not None and 0.0 <= p <= 1.0:
            pts.append((t, p))
    if not pts:
        return None
    pts.sort(key=lambda x: x[0])

    best_p = None
    best_gap = float("inf")
    for t, p in pts:
        gap = abs(t - target_ts)
        if gap < best_gap:
            best_gap = gap
            best_p = p
    if best_gap <= max_gap_sec:
        return best_p
    return None


def fetch_single_token_delayed_prices(
    token_id: str,
    base_ts: float,
    horizons: tuple[int, ...] = DELAY_HORIZONS,
) -> dict[str, Any]:
    sess = get_session()
    max_h = max(horizons)
    start_ts = int(base_ts - 3600)
    end_ts = int(base_ts + (max_h + 2) * 3600)

    hist: list[dict] = []
    for params in (
        {"market": token_id, "startTs": start_ts, "endTs": end_ts, "fidelity": 30},
        {"market": token_id, "interval": "max", "fidelity": 60},
    ):
        for attempt in range(2):
            try:
                r = sess.get(f"{CLOB_API}/prices-history", params=params, timeout=10)
                if r.status_code == 429:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                if r.ok:
                    d = r.json() or {}
                    hist = d.get("history") or []
                break
            except Exception:
                time.sleep(0.4)
        if hist:
            break

    out: dict[str, Any] = {"token_id": token_id, "hist_pts": len(hist)}
    for h in horizons:
        out[f"p_{h}h"] = _pick_price_at(hist, base_ts + h * 3600.0)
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

    # Đơn vị Fixed 1 Share (cost = p_exec) để khớp cơ chế Fixed Shares và không bị méo theo size ví gốc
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

    # Z-score dưới giả thuyết giá p_mid là fair
    var_net = np.sum(p_mid * (1.0 - p_mid))
    z_net = pnl_net.sum() / math.sqrt(var_net) if var_net > 0 else 0.0

    # (a) Thời gian: IS (T9-T11) vs OOS (T12), fallback 70/30 nếu chỉ có 1 tháng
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

    # (b) Độ tập trung: LOGO (bỏ TP lãi nhất) & Ex-Top 5 / Ex-Bot 3 đối xứng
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

    # (d) Bootstrap 95% CI & Empirical MaxDD (đơn vị 1 share)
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
        "_win_arr": win,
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
    st.session_state.update({"audit_df": None, "wallet_lbl": "", "run_ts": ""})

with st.sidebar:
    st.header("🔬 Cấu hình Kiểm định Độ trễ")
    wallet_in = st.text_input("Ví Whale (0x... hoặc @username)", value=DEFAULT_WALLET).strip()
    anchor_mode = st.radio(
        "Mốc tính độ trễ (+2h / +5h / +9h)",
        ["Lần mua ĐẦU (entry_time)", "Lần mua CUỐI (last_buy_time)"],
        index=0,
        help="Khóa cứng 3 mốc +2h (lúc thức), +5h (trung bình), +9h (sau giấc ngủ) để tránh p-hacking.",
    )
    scope_mode = st.radio(
        "Tập mẫu kiểm định",
        [
            "Toàn bộ 45–80¢ (Mọi size — Power cao)",
            "Chỉ Full-size >= 120sh (Khớp Scanner)",
        ],
        index=0,
    )
    st.divider()
    spread_c = st.slider(
        "Haircut Spread bổ sung trên Mid-price (¢)",
        min_value=0.0,
        max_value=3.0,
        value=1.0,
        step=0.5,
        help="CLOB /prices-history trả về giá Mid/Last-trade. Cộng thêm 1.0–1.5¢ để mô phỏng ma sát Ask thực tế.",
    )
    use_taker_fee = st.checkbox("Trừ phí Taker Weather 1%·p(1-p)", value=True)
    workers = st.slider("Luồng kéo CLOB song song", 4, 16, 10, 2)
    max_pages = st.slider("Số trang API v2 tối đa (×500)", 4, 20, 12, 2)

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
        with st.spinner(f"Bước 1/2: Đang kéo sổ cái Weather đã tất toán của {lbl} qua Data API v2..."):
            ledger = fetch_settled_weather_ledger(addr, max_pos_pages=max_pages, max_act_pages=max_pages)

        if ledger.empty:
            st.warning("Không tìm thấy vị thế Weather đã tất toán nào.")
        else:
            # Lọc đúng khung cơ chế: Weather Yes, không Hedge, dải 45-80%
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

                st.session_state["audit_df"] = merged
                st.session_state["wallet_lbl"] = f"{lbl} ({addr[:6]}...{addr[-4:]})"
                st.session_state["run_ts"] = datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y")

df_all = st.session_state["audit_df"]
if df_all is not None and not df_all.empty:
    work = df_all[df_all["shares"] >= 120.0].copy() if "120sh" in scope_mode else df_all.copy()
    st.success(
        f"🕒 {st.session_state['run_ts']} • Ví: **{st.session_state['wallet_lbl']}** • "
        f"Tập đang xem: **{len(work)} kèo** (IS T9–T11: {(work['month'] < '2026-12').sum()} | OOS T12: {(work['month'] >= '2026-12').sum()})"
    )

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
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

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
    det_df = pd.DataFrame(det_rows)
    st.dataframe(det_df, use_container_width=True, hide_index=True)

    # ---- KẾT LUẬN TỰ ĐỘNG THEO NGUYÊN TẮC GÁNH NẶNG CHỨNG MINH ----
    m_drop = calc_group_metrics(vh[vh[d_col] < 0.0], p_col, spread_c, use_taker_fee, n_boot=2000)
    if m_drop["N"] >= 30 and m_drop["Net ROI%"] < 0 and m_drop["_is_roi"] < 0 and m_drop["_oos_roi"] < 0 and m_drop["Z-score"] <= -1.65:
        st.error(
            f"🛑 **KẾT LUẬN (Mốc +{sel_h}h): ĐẠT CHUẨN CHẶN** — Nhóm Giá Giảm âm đồng nhất cả IS lẫn OOS T12 "
            f"(N={m_drop['N']}, Net ROI={m_drop['Net ROI%']:+.2f}%, Z={m_drop['Z-score']:+.2f})."
        )
    elif m_drop["N"] >= 20 and m_drop["Net ROI%"] < 0:
        st.warning(
            f"⚠️ **KẾT LUẬN (Mốc +{sel_h}h): CHƯA ĐỦ MẪU / CHỈ PAPER-TRACK** — Nhóm Giá Giảm đang âm nhẹ "
            f"(N={m_drop['N']}, Net ROI={m_drop['Net ROI%']:+.2f}%, Z={m_drop['Z-score']:+.2f}), nhưng chưa vượt ngưỡng bác bỏ đồng nhất IS/OOS. Giữ nguyên trạng thái BẢO THỦ."
        )
    else:
        st.info(
            f"✅ **KẾT LUẬN (Mốc +{sel_h}h): BÁC BỎ GIẢ THUYẾT CHẶN** — Nhóm Giá Giảm vẫn có Net ROI không âm rõ rệt "
            f"(N={m_drop['N']}, Net ROI={m_drop.get('Net ROI%', 0):+.2f}%, Z={m_drop.get('Z-score', 0):+.2f}). Không cần thêm bộ lọc chặn giá giảm."
        )

    # ---- XUẤT CSV ----
    csv_bytes = work.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "📥 Tải toàn bộ dữ liệu kiểm định (.csv)",
        data=csv_bytes,
        file_name=f"weather_delay_audit_{datetime.now(VN_TZ).strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )
