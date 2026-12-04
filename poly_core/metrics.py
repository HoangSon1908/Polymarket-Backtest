"""Exact quantitative underwriting, 4-pillar scoring, OOS, LOGO, bootstrap, slippage, and wallet overlap."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd


def calc_evt_max_z(n_scanned: int) -> float:
    """Expected maximum noise Z under H0 via Extreme Value Theory."""
    n = max(int(n_scanned), 2)
    a = math.sqrt(2.0 * math.log(n))
    return max(0.0, a - (math.log(max(math.log(n), 1.0001)) + math.log(4.0 * math.pi)) / (2.0 * a))


def calc_dynamic_z_min(n_scanned: int, strict: bool = True) -> tuple[float, float]:
    em = calc_evt_max_z(n_scanned)
    z_req = max(1.65, round(0.75 * em, 2)) if strict else max(1.45, round(0.65 * em, 2))
    return z_req, round(em, 2)


def calc_clustered_z(df: pd.DataFrame, cluster_col: str = "event_cluster_id") -> float:
    """Capital-weighted binomial Z-score clustered by event (or condition_id)."""
    if df.empty:
        return 0.0
    col = cluster_col if cluster_col in df.columns else "condition_id"
    p_clip = df["avg_price"].clip(0.02, 0.98)
    std_row = df["true_cost"].clip(lower=0.0) * np.sqrt((1.0 - p_clip) / p_clip)
    tmp = pd.DataFrame({"grp": df[col].astype(str), "std": std_row.values})
    grp_std = tmp.groupby("grp", sort=False)["std"].sum()
    denom = float(np.sqrt((grp_std**2).sum()))
    if denom <= 0:
        return 0.0
    return float(df["total_pnl"].sum()) / denom


def _realized_payout_edge_pct(df: pd.DataFrame) -> tuple[float, float, float]:
    """
    Compute capital-weighted entry price, expiry-consistent realized payout %, and true capital edge %.
    Prevents +$1 early scalps on $1,000 bets from masquerading as 100% expiry wins.
    """
    tot_cost = float(df["true_cost"].sum())
    if tot_cost <= 0:
        return 0.0, 0.0, 0.0
    p_clip = df["avg_price"].clip(0.02, 0.98)
    cost = df["true_cost"].clip(lower=0.0)
    w_entry = float((p_clip * cost).sum() / tot_cost) * 100.0

    # Realized payout per share: (cost + pnl) / (cost / p) = p * (1 + pnl / cost)
    # Clipped to [0, 1] for binary markets; equals 1.0 on full expiry win and 0.0 on full loss.
    roi_frac = np.where(cost > 0.05, df["total_pnl"] / cost.replace(0, np.nan), 0.0)
    realized_payout = np.clip(p_clip * (1.0 + np.nan_to_num(roi_frac, nan=0.0)), 0.0, 1.0)
    is_hold = df["exit_style"] == "HOLD_TO_EXPIRY"
    effective_wr_row = np.where(is_hold, df["is_win"].astype(float), realized_payout)
    w_eff_wr = float((effective_wr_row * cost).sum() / tot_cost) * 100.0
    cap_edge = w_eff_wr - w_entry
    return round(w_entry, 2), round(w_eff_wr, 2), round(cap_edge, 2)


def evaluate_4_pillars(
    pos_df: pd.DataFrame,
    cfg: dict[str, Any],
    cat_code: str,
    z_min_dyn: float,
    evt_max_z: float,
    sells_complete: bool = False,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """
    Evaluate 4 copy-trade pillars with strict anti-hollow-twin guards:
    - NaN hold_hours (<5 valid samples) FAILS Pillar 1 instead of silently passing.
    - When sells_complete=True, Pillar 2 evaluates across 100% of settled positions.
    - Pillar 3 uses Event-Clustered Z (not uncorrelated condition_id) and scalp-proof cap_edge.
    Returns 100% typed numeric fields (no formatted emoji strings as data).
    """
    settled = pos_df[pos_df["status"] != "OPEN"].copy() if not pos_df.empty else pd.DataFrame()
    open_df = pos_df[pos_df["status"] == "OPEN"].copy() if not pos_df.empty else pd.DataFrame()

    if settled.empty:
        return {
            "gates_passed": 0,
            "verdict_code": "NO_SETTLED",
            "maturity_code": "RISING",
            "pos_months": 0,
            "n_months": 0,
            "med_pos_usd": 0.0,
            "size_scope": "none",
            "n_settled": 0,
            "n_matched": 0,
            "med_hold_hours": None,
            "live_cap_pct": 0.0,
            "zero_sell_pct": 0.0,
            "redeem_pnl_pct": 0.0,
            "net_pnl_usd": 0.0,
            "total_cost_usd": 0.0,
            "roi_pct": 0.0,
            "w_entry_pct": 0.0,
            "cap_edge_pct": 0.0,
            "event_z": 0.0,
            "cond_z": 0.0,
            "deflated_z": round(-evt_max_z, 3),
            "core_band_pct": 0.0,
            "high_fav_pct": 0.0,
            "hedged_pct": 0.0,
            "ex_top5_pnl_usd": 0.0,
            "open_pnl_usd": 0.0,
            "coverage_pct": 0.0,
            "failed_rules": ["no_settled_positions"],
        }

    ref_now = time.time() if now_ts is None else now_ts
    min_size_req = float(cfg["min_med_pos_weather"] if cat_code == "WEATHER" else cfg["min_med_pos_other"])

    # Pillar 1: Size (30d recent fallback all) & Hold Time (NaN is a FAIL, never a free pass)
    ts_col = settled["last_ts"].fillna(settled["first_ts"])
    recent_30d = settled[ts_col.notna() & (ts_col >= ref_now - 30.0 * 86400.0)]
    if len(recent_30d) >= 10:
        med_pos = float(recent_30d["true_cost"].median())
        size_scope = "30d"
    else:
        med_pos = float(settled["true_cost"].median())
        size_scope = "all"

    if sells_complete:
        eval_pool = settled
    else:
        eval_pool = settled[settled["has_act_match"]]

    n_matched = int(len(eval_pool))
    coverage_pct = round(n_matched / max(len(settled), 1) * 100.0, 1)

    valid_hold = eval_pool["hold_hours"].dropna()
    if len(valid_hold) < 5:
        valid_hold = settled["hold_hours"].dropna()

    has_valid_hold = len(valid_hold) >= 5
    med_hold: float | None = round(float(valid_hold.median()), 2) if has_valid_hold else None

    if has_valid_hold:
        hold_pool = settled[settled["hold_hours"].notna()]
        live_cap_pct = (
            float(hold_pool.loc[hold_pool["hold_hours"] < float(cfg["live_cutoff_hours"]), "true_cost"].sum())
            / max(float(hold_pool["true_cost"].sum()), 1.0)
            * 100.0
        )
    else:
        live_cap_pct = 100.0

    f1: list[str] = []
    if med_pos < min_size_req:
        f1.append(f"Size({size_scope}) ${med_pos:.0f}<${min_size_req:.0f}")
    if n_matched < int(cfg["min_act_matched"]):
        f1.append(f"Matched {n_matched}<{int(cfg['min_act_matched'])}")
    if med_hold is None:
        f1.append("Hold N/A (<5 samples)")
    elif med_hold < float(cfg["min_hold_hours"]):
        f1.append(f"Hold {med_hold:.1f}h<{cfg['min_hold_hours']}h")
    if live_cap_pct > float(cfg["max_live_cap_pct"]):
        f1.append(f"Live {live_cap_pct:.0f}%>{cfg['max_live_cap_pct']:.0f}%")
    g1_ok = len(f1) == 0

    # Pillar 2: Zero-Sell count % AND Hold-to-Expiry positive PnL %
    zero_sell_pct = float((eval_pool["sell_count"] == 0).mean() * 100.0) if n_matched > 0 else 0.0
    pool_pos_pnl = float(eval_pool.loc[eval_pool["total_pnl"] > 0, "total_pnl"].sum())
    hold_pos_pnl = float(
        eval_pool.loc[(eval_pool["exit_style"] == "HOLD_TO_EXPIRY") & (eval_pool["total_pnl"] > 0), "total_pnl"].sum()
    )
    redeem_pnl_pct = (hold_pos_pnl / pool_pos_pnl * 100.0) if pool_pos_pnl > 0 else 0.0

    f2: list[str] = []
    if zero_sell_pct < float(cfg["min_zero_sell_pct"]):
        f2.append(f"ZeroSell {zero_sell_pct:.0f}%<{cfg['min_zero_sell_pct']:.0f}%")
    if redeem_pnl_pct < float(cfg["min_hold_redeem"]):
        f2.append(f"REDEEM {redeem_pnl_pct:.0f}%<{cfg['min_hold_redeem']:.0f}%")
    g2_ok = len(f2) == 0

    # Pillar 3: True ROI, Scalp-Proof Capital Edge, Event-Clustered Z
    tot_cost = float(settled["true_cost"].sum())
    tot_pnl = float(settled["total_pnl"].sum())
    roi_pct = (tot_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0
    w_entry, _w_eff_wr, cap_edge = _realized_payout_edge_pct(settled)

    event_z = calc_clustered_z(settled, "event_cluster_id")
    cond_z = calc_clustered_z(settled, "condition_id")
    deflated_z = event_z - evt_max_z

    f3: list[str] = []
    if roi_pct < float(cfg["min_true_roi"]):
        f3.append(f"ROI {roi_pct:+.1f}%<{cfg['min_true_roi']:.1f}%")
    if cap_edge < float(cfg["min_cap_edge"]):
        f3.append(f"Edge {cap_edge:+.1f}%<+{cfg['min_cap_edge']:.1f}%")
    if event_z < z_min_dyn:
        f3.append(f"EventZ {event_z:.2f}<{z_min_dyn:.2f}")
    g3_ok = len(f3) == 0

    # Pillar 4: Price Band, High-Fav Cap, Hedge, exTop5, Open Baghold
    core_cost = float(settled.loc[(settled["avg_price"] >= 0.20) & (settled["avg_price"] <= 0.80), "true_cost"].sum())
    core_pct = core_cost / max(tot_cost, 1.0) * 100.0
    high_fav_pct = float(settled.loc[settled["avg_price"] >= 0.85, "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
    hedged_pct = float(settled.loc[settled["is_hedged"], "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
    top5_pnl = float(settled.nlargest(5, "total_pnl")["total_pnl"].sum())
    ex_top5 = tot_pnl - top5_pnl
    open_pnl = float(open_df["total_pnl"].sum()) if not open_df.empty else 0.0
    open_baghold = bool(cfg.get("require_open_net_positive", True)) and (open_pnl < -0.35 * max(tot_pnl, 1.0))

    f4: list[str] = []
    if w_entry > float(cfg["max_w_entry"]):
        f4.append(f"WEntry {w_entry:.0f}c>{cfg['max_w_entry']:.0f}c")
    if core_pct < float(cfg["min_core_band"]):
        f4.append(f"Core20-80 {core_pct:.0f}%<{cfg['min_core_band']:.0f}%")
    if high_fav_pct > float(cfg["max_high_fav"]):
        f4.append(f">=85c {high_fav_pct:.0f}%>{cfg['max_high_fav']:.0f}%")
    if hedged_pct > float(cfg["max_hedged_pct"]):
        f4.append(f"Hedge {hedged_pct:.0f}%>{cfg['max_hedged_pct']:.0f}%")
    if cfg.get("require_ex_top5", True) and ex_top5 <= 0:
        f4.append(f"exTop5 ${ex_top5:+,.0f}<=0")
    if open_baghold:
        f4.append(f"OpenBaghold ${open_pnl:+,.0f}")
    g4_ok = len(f4) == 0

    ts_valid = ts_col.dropna()
    if len(ts_valid) >= 10:
        months = pd.to_datetime(ts_valid, unit="s", utc=True).dt.strftime("%Y-%m")
        m_pnl = settled.loc[ts_valid.index].groupby(months)["total_pnl"].sum()
        n_months = int(len(m_pnl))
        pos_months = int((m_pnl > 0).sum())
        if n_months >= 3 and pos_months >= 3:
            maturity_code = "MATURE"
        elif n_months >= 2 and pos_months >= 2:
            maturity_code = "GROWING"
        else:
            maturity_code = "RISING"
    else:
        n_months, pos_months = 0, 0
        maturity_code = "RISING"

    gates = int(g1_ok) + int(g2_ok) + int(g3_ok) + int(g4_ok)
    verdict_code = "PASS_4_OF_4" if gates == 4 else ("NEAR_3_OF_4" if gates == 3 else f"FAIL_{gates}_OF_4")

    return {
        "gates_passed": gates,
        "verdict_code": verdict_code,
        "maturity_code": maturity_code,
        "pos_months": pos_months,
        "n_months": n_months,
        "med_pos_usd": round(med_pos, 2),
        "size_scope": size_scope,
        "n_settled": int(len(settled)),
        "n_matched": n_matched,
        "med_hold_hours": med_hold,
        "live_cap_pct": round(live_cap_pct, 2),
        "zero_sell_pct": round(zero_sell_pct, 2),
        "redeem_pnl_pct": round(redeem_pnl_pct, 2),
        "net_pnl_usd": round(tot_pnl, 2),
        "total_cost_usd": round(tot_cost, 2),
        "roi_pct": round(roi_pct, 2),
        "w_entry_pct": w_entry,
        "cap_edge_pct": cap_edge,
        "event_z": round(event_z, 3),
        "cond_z": round(cond_z, 3),
        "deflated_z": round(deflated_z, 3),
        "core_band_pct": round(core_pct, 2),
        "high_fav_pct": round(high_fav_pct, 2),
        "hedged_pct": round(hedged_pct, 2),
        "ex_top5_pnl_usd": round(ex_top5, 2),
        "open_pnl_usd": round(open_pnl, 2),
        "coverage_pct": coverage_pct,
        "failed_rules": f1 + f2 + f3 + f4,
    }


def _agg_breakdown(sub: pd.DataFrame, group_col: str, top_n: int = 8) -> list[dict[str, Any]]:
    if sub.empty or group_col not in sub.columns:
        return []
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
    out = []
    for idx, r in g.iterrows():
        if int(r["n"]) <= 0:
            continue
        vol = float(r["vol"])
        pnl = float(r["pnl"])
        out.append(
            {
                "label": str(idx),
                "n": int(r["n"]),
                "wr_pct": round(float(r["wr"]) * 100.0, 2),
                "avg_price_c": round(float(r["avg_p"]) * 100.0, 2),
                "volume_usd": round(vol, 2),
                "pnl_usd": round(pnl, 2),
                "roi_pct": round(pnl / max(vol, 1.0) * 100.0, 2),
            }
        )
    return out


def _simulate_slippage_row_pnl(clean: pd.DataFrame, bps: float) -> tuple[float, float, float]:
    """
    Simulate entry-price slippage (+bps) on clean rows with constant USDC stake.
    Strictly monotonic non-increasing in bps for positive-cost positions.
    """
    if clean.empty:
        return 0.0, 0.0, 0.0
    cost = clean["true_cost"].clip(lower=0.0).to_numpy(dtype="float64")
    pnl = clean["total_pnl"].to_numpy(dtype="float64")
    p_orig = clean["avg_price"].clip(0.01, 0.99).to_numpy(dtype="float64")
    tot_cost = float(cost.sum())
    if tot_cost <= 0:
        return 0.0, 0.0, 0.0

    delta = float(bps) / 10000.0
    p_adj = np.minimum(0.995, p_orig + delta)
    # Gross payout = max(0, cost + pnl) scales linearly with shares (p_orig / p_adj)
    gross_payout = np.maximum(0.0, cost + pnl)
    payout_adj = gross_payout * (p_orig / p_adj)
    pnl_adj = np.where(cost > 0.05, payout_adj - cost, pnl)
    sim_pnl = float(pnl_adj.sum())
    sim_roi = sim_pnl / tot_cost * 100.0
    return round(sim_pnl, 2), round(sim_roi, 3), round(tot_cost, 2)


def _compute_breakeven_slippage_bps(clean: pd.DataFrame) -> float:
    base_pnl, _, _ = _simulate_slippage_row_pnl(clean, 0.0)
    if base_pnl <= 0:
        return 0.0
    lo, hi = 0.0, 2500.0
    hi_pnl, _, _ = _simulate_slippage_row_pnl(clean, hi)
    if hi_pnl > 0:
        return hi
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        mid_pnl, _, _ = _simulate_slippage_row_pnl(clean, mid)
        if mid_pnl > 0:
            lo = mid
        else:
            hi = mid
    return round(lo, 1)


def compute_audit_metrics(
    ledger_df: pd.DataFrame,
    data_receipt: dict[str, Any] | None = None,
    bootstrap_iters: int = 2000,
    slippage_bps_grid: tuple[int, ...] = (0, 50, 100, 200),
    seed: int = 42,
) -> dict[str, Any]:
    """
    Full deterministic 4-axis underwriting engine:
    1. Chronological 70/30 IS/OOS split (NaN timestamps excluded BEFORE split).
    2. LOGO (Leave-One-Event-Out + Leave-One-Group-Out).
    3. Event-Clustered Block Bootstrap 95% CI (vectorized NumPy, deterministic seed).
    4. Taker / Copy-Lag Slippage Grid + Breakeven Slippage bps.
    """
    if ledger_df.empty:
        return {
            "summary": {
                "volume_usd": 0.0,
                "pnl_usd": 0.0,
                "markets": 0,
                "events": 0,
                "roi_pct": 0.0,
                "clean_volume_usd": 0.0,
                "clean_pnl_usd": 0.0,
                "clean_markets": 0,
                "clean_events": 0,
                "clean_trades": 0,
                "clean_roi_pct": 0.0,
                "clean_winrate_pct": 0.0,
                "event_z": 0.0,
                "cond_z": 0.0,
                "pnl_ex_top5_usd": 0.0,
                "hedge_vol_pct": 0.0,
                "med_accum_hours": None,
                "med_hold_hours": None,
                "entry_fees_usd": 0.0,
            },
            "oos_time_split": None,
            "logo_event": None,
            "logo_group": None,
            "bootstrap": None,
            "slippage_grid": [],
            "breakeven_slippage_bps": 0.0,
            "breakdowns": {},
            "cost_source_breakdown": {},
            "data_receipt": data_receipt or {},
        }

    vol_all = float(ledger_df["true_cost"].sum())
    pnl_all = float(ledger_df["total_pnl"].sum())
    mkt_all = int(ledger_df.loc[ledger_df["condition_id"] != "", "condition_id"].nunique())
    ev_all = int(ledger_df["event_cluster_id"].nunique())
    roi_all = (pnl_all / vol_all * 100.0) if vol_all > 0 else 0.0

    clean = (
        ledger_df[ledger_df["is_backtest_clean"]].copy()
        if "is_backtest_clean" in ledger_df.columns
        else ledger_df.copy()
    )
    clean_vol = float(clean["true_cost"].sum()) if not clean.empty else 0.0
    clean_pnl = float(clean["total_pnl"].sum()) if not clean.empty else 0.0
    clean_mkts = int(clean.loc[clean["condition_id"] != "", "condition_id"].nunique()) if not clean.empty else 0
    clean_evs = int(clean["event_cluster_id"].nunique()) if not clean.empty else 0
    clean_roi = (clean_pnl / clean_vol * 100.0) if clean_vol > 0 else 0.0
    clean_wr = float(clean["is_win"].mean() * 100.0) if not clean.empty else 0.0
    event_z = calc_clustered_z(clean, "event_cluster_id")
    cond_z = calc_clustered_z(clean, "condition_id")

    top5_pnl = float(clean.nlargest(5, "total_pnl")["total_pnl"].sum()) if not clean.empty else 0.0
    ex_top5 = clean_pnl - top5_pnl
    hedge_share = (
        float(clean.loc[clean["is_hedged"], "true_cost"].sum()) / max(clean_vol, 1.0) * 100.0
        if not clean.empty
        else 0.0
    )
    valid_accum = clean["accum_hours"].dropna() if not clean.empty else pd.Series(dtype="float64")
    valid_hold = clean["hold_hours"].dropna() if not clean.empty else pd.Series(dtype="float64")
    med_accum = round(float(valid_accum.median()), 2) if not valid_accum.empty else None
    med_hold = round(float(valid_hold.median()), 2) if not valid_hold.empty else None
    entry_fees = float(clean["entry_fees_usdc"].sum()) if not clean.empty and "entry_fees_usdc" in clean.columns else 0.0

    # 1. Chronological 70/30 IS/OOS split (NaN timestamps excluded BEFORE split!)
    oos_split: dict[str, Any] | None = None
    if not clean.empty:
        timed = clean[clean["first_ts"].notna()].sort_values("first_ts", ascending=True)
        missing_ts_cnt = int(len(clean) - len(timed))
        if len(timed) >= 10:
            split_ts = float(timed["first_ts"].quantile(0.70))
            is_df = timed[timed["first_ts"] <= split_ts]
            oos_df = timed[timed["first_ts"] > split_ts]
            if len(is_df) < 5 or len(oos_df) < 5:
                split_idx = int(len(timed) * 0.70)
                is_df = timed.iloc[:split_idx]
                oos_df = timed.iloc[split_idx:]
            if len(is_df) >= 5 and len(oos_df) >= 5:
                is_vol, is_pnl = float(is_df["true_cost"].sum()), float(is_df["total_pnl"].sum())
                oos_vol, oos_pnl = float(oos_df["true_cost"].sum()), float(oos_df["total_pnl"].sum())
                oos_split = {
                    "split_method": "chronological_70_30",
                    "split_ts": split_ts,
                    "missing_ts_rows_excluded": missing_ts_cnt,
                    "in_sample": {
                        "n": int(len(is_df)),
                        "events": int(is_df["event_cluster_id"].nunique()),
                        "wr_pct": round(float(is_df["is_win"].mean() * 100.0), 2),
                        "volume_usd": round(is_vol, 2),
                        "pnl_usd": round(is_pnl, 2),
                        "roi_pct": round(is_pnl / max(is_vol, 1.0) * 100.0, 2),
                        "event_z": round(calc_clustered_z(is_df, "event_cluster_id"), 3),
                    },
                    "out_of_sample": {
                        "n": int(len(oos_df)),
                        "events": int(oos_df["event_cluster_id"].nunique()),
                        "wr_pct": round(float(oos_df["is_win"].mean() * 100.0), 2),
                        "volume_usd": round(oos_vol, 2),
                        "pnl_usd": round(oos_pnl, 2),
                        "roi_pct": round(oos_pnl / max(oos_vol, 1.0) * 100.0, 2),
                        "event_z": round(calc_clustered_z(oos_df, "event_cluster_id"), 3),
                    },
                }

    # 2. Real LOGO (Leave-One-Event-Out & Leave-One-Group-Out)
    logo_event: dict[str, Any] | None = None
    logo_group: dict[str, Any] | None = None
    if not clean.empty and clean_evs >= 2:
        ev_pnls = clean.groupby("event_cluster_id")["total_pnl"].sum()
        top_ev_id = str(ev_pnls.idxmax())
        top_ev_pnl = float(ev_pnls.max())
        rem = clean[clean["event_cluster_id"] != top_ev_id]
        rem_vol = float(rem["true_cost"].sum())
        rem_pnl = float(rem["total_pnl"].sum())
        ev_title_series = clean.loc[clean["event_cluster_id"] == top_ev_id, "event_title"]
        ev_title = str(ev_title_series.iloc[0] or clean.loc[clean["event_cluster_id"] == top_ev_id, "title"].iloc[0])
        logo_event = {
            "dropped_event_id": top_ev_id,
            "dropped_event_title": ev_title,
            "dropped_pnl_usd": round(top_ev_pnl, 2),
            "remaining_n": int(len(rem)),
            "remaining_pnl_usd": round(rem_pnl, 2),
            "remaining_roi_pct": round(rem_pnl / max(rem_vol, 1.0) * 100.0, 2),
            "remaining_event_z": round(calc_clustered_z(rem, "event_cluster_id"), 3),
        }

    if not clean.empty and clean["group_label"].nunique() >= 2:
        grp_pnls = clean.groupby("group_label")["total_pnl"].sum()
        top_grp = str(grp_pnls.idxmax())
        top_grp_pnl = float(grp_pnls.max())
        rem_g = clean[clean["group_label"] != top_grp]
        rem_g_vol = float(rem_g["true_cost"].sum())
        rem_g_pnl = float(rem_g["total_pnl"].sum())
        logo_group = {
            "dropped_group": top_grp,
            "dropped_pnl_usd": round(top_grp_pnl, 2),
            "remaining_n": int(len(rem_g)),
            "remaining_pnl_usd": round(rem_g_pnl, 2),
            "remaining_roi_pct": round(rem_g_pnl / max(rem_g_vol, 1.0) * 100.0, 2),
            "remaining_event_z": round(calc_clustered_z(rem_g, "event_cluster_id"), 3),
        }

    # 3. Event-Clustered Block Bootstrap (vectorized NumPy, deterministic seed)
    bootstrap_res: dict[str, Any] | None = None
    if not clean.empty and bootstrap_iters > 0:
        ev_blk = clean.groupby("event_cluster_id", sort=False).agg(
            cost=("true_cost", "sum"),
            pnl=("total_pnl", "sum"),
        )
        k_blocks = int(len(ev_blk))
        if k_blocks >= 3:
            ev_cost = ev_blk["cost"].to_numpy(dtype="float64")
            ev_pnl = ev_blk["pnl"].to_numpy(dtype="float64")
            rng = np.random.default_rng(seed)
            # Chunk to keep peak RAM small even for huge wallets
            iters = int(bootstrap_iters)
            rois = np.empty(iters, dtype="float64")
            batch = 500
            for start_i in range(0, iters, batch):
                end_i = min(iters, start_i + batch)
                idx = rng.integers(0, k_blocks, size=(end_i - start_i, k_blocks))
                b_cost = ev_cost[idx].sum(axis=1)
                b_pnl = ev_pnl[idx].sum(axis=1)
                rois[start_i:end_i] = np.where(b_cost > 0.0, b_pnl / b_cost * 100.0, 0.0)
            p025, p50, p975 = np.percentile(rois, [2.5, 50.0, 97.5])
            bootstrap_res = {
                "iters": iters,
                "seed": seed,
                "n_event_blocks": k_blocks,
                "roi_ci95": [round(float(p025), 2), round(float(p975), 2)],
                "roi_median_pct": round(float(p50), 2),
                "p_roi_positive": round(float((rois > 0.0).mean()), 4),
                "p_roi_gt_3pct": round(float((rois > 3.0).mean()), 4),
            }

    # 4. Taker / Copy-Lag Slippage Grid
    slippage_grid: list[dict[str, Any]] = []
    breakeven_bps = 0.0
    if not clean.empty:
        for bps in slippage_bps_grid:
            s_pnl, s_roi, _ = _simulate_slippage_row_pnl(clean, float(bps))
            slippage_grid.append({"slippage_bps": int(bps), "pnl_usd": s_pnl, "roi_pct": s_roi})
        breakeven_bps = _compute_breakeven_slippage_bps(clean)

    # Breakdowns
    breakdowns: dict[str, list[dict[str, Any]]] = {}
    if not clean.empty:
        clean["price_band"] = pd.cut(
            clean["avg_price"],
            bins=[-0.01, 0.20, 0.40, 0.60, 0.80, 1.01],
            labels=["<20c", "20-40c", "40-60c", "60-80c", ">80c"],
        )
        clean["size_band"] = pd.cut(
            clean["true_cost"],
            bins=[-1, 100, 500, 2000, 10000, 1e9],
            labels=["<100", "100-500", "500-2k", "2k-10k", ">10k"],
        )
        breakdowns = {
            "by_month": _agg_breakdown(clean, "month", 8),
            "by_price_band": _agg_breakdown(clean, "price_band", 5),
            "by_size_band": _agg_breakdown(clean, "size_band", 5),
            "by_market_type": _agg_breakdown(clean, "market_type", 8),
            "by_group": _agg_breakdown(clean, "group_label", 8),
        }

    cost_src_counts = {str(k): int(v) for k, v in ledger_df["cost_source"].value_counts().items()}

    return {
        "summary": {
            "volume_usd": round(vol_all, 2),
            "pnl_usd": round(pnl_all, 2),
            "markets": mkt_all,
            "events": ev_all,
            "roi_pct": round(roi_all, 3),
            "clean_volume_usd": round(clean_vol, 2),
            "clean_pnl_usd": round(clean_pnl, 2),
            "clean_markets": clean_mkts,
            "clean_events": clean_evs,
            "clean_trades": int(len(clean)),
            "clean_roi_pct": round(clean_roi, 3),
            "clean_winrate_pct": round(clean_wr, 2),
            "event_z": round(event_z, 3),
            "cond_z": round(cond_z, 3),
            "pnl_ex_top5_usd": round(ex_top5, 2),
            "hedge_vol_pct": round(hedge_share, 2),
            "med_accum_hours": med_accum,
            "med_hold_hours": med_hold,
            "entry_fees_usd": round(entry_fees, 2),
        },
        "oos_time_split": oos_split,
        "logo_event": logo_event,
        "logo_group": logo_group,
        "bootstrap": bootstrap_res,
        "slippage_grid": slippage_grid,
        "breakeven_slippage_bps": breakeven_bps,
        "breakdowns": breakdowns,
        "cost_source_breakdown": cost_src_counts,
        "data_receipt": data_receipt or {},
    }


def compare_wallets(ledgers_by_wallet: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Pairwise event overlap (Jaccard), same-side agreement %, and event-level PnL correlation."""
    wallets = list(ledgers_by_wallet.keys())
    event_sets: dict[str, set[str]] = {}
    event_pnls: dict[str, pd.Series] = {}
    cid_sides: dict[str, dict[str, str]] = {}

    for w, df in ledgers_by_wallet.items():
        if df.empty:
            event_sets[w] = set()
            event_pnls[w] = pd.Series(dtype="float64")
            cid_sides[w] = {}
            continue
        clean = df[df["is_backtest_clean"]] if "is_backtest_clean" in df.columns else df
        event_sets[w] = set(clean["event_cluster_id"].dropna().astype(str).unique()) - {"", "cid:"}
        event_pnls[w] = clean.groupby("event_cluster_id")["total_pnl"].sum()
        # Dominant outcome by true_cost per condition_id
        dom = clean.sort_values("true_cost", ascending=False).drop_duplicates("condition_id")
        cid_sides[w] = {
            str(r["condition_id"]): str(r["outcome"]).strip().lower()
            for _, r in dom.iterrows()
            if str(r["condition_id"])
        }

    pairs: list[dict[str, Any]] = []
    for i in range(len(wallets)):
        for j in range(i + 1, len(wallets)):
            w1, w2 = wallets[i], wallets[j]
            s1, s2 = event_sets[w1], event_sets[w2]
            inter = s1 & s2
            union = s1 | s2
            jaccard = (len(inter) / len(union) * 100.0) if union else 0.0

            shared_cids = set(cid_sides[w1].keys()) & set(cid_sides[w2].keys())
            if shared_cids:
                same_side = sum(1 for c in shared_cids if cid_sides[w1][c] == cid_sides[w2][c])
                same_side_pct: float | None = round(same_side / len(shared_cids) * 100.0, 1)
            else:
                same_side_pct = None

            corr: float | None = None
            if len(inter) >= 3:
                aligned = pd.concat([event_pnls[w1], event_pnls[w2]], axis=1, join="inner").dropna()
                if len(aligned) >= 3 and aligned.iloc[:, 0].std() > 0 and aligned.iloc[:, 1].std() > 0:
                    corr = round(float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1])), 3)

            pairs.append(
                {
                    "wallet_a": w1,
                    "wallet_b": w2,
                    "shared_events": len(inter),
                    "event_jaccard_pct": round(jaccard, 2),
                    "shared_markets": len(shared_cids),
                    "same_side_agreement_pct": same_side_pct,
                    "event_pnl_corr": corr,
                    "clone_risk": (
                        "HIGH"
                        if (jaccard >= 40.0 and (same_side_pct or 0) >= 80.0)
                        else ("MEDIUM" if jaccard >= 20.0 else "LOW")
                    ),
                }
            )

    return {"wallets": wallets, "pairs": pairs}
