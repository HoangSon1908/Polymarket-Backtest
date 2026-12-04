"""ONE canonical vectorized ledger builder shared identically by Finder and Backtest."""

from __future__ import annotations

import re
import time
from typing import Any

import numpy as np
import pandas as pd

from .api import VN_TZ, is_valid_profile_name

_WEATHER_CITY_RE = re.compile(r"temperature in ([A-Za-z\s\.]+?)(?:\s+be\b|\s+on\b|\?)", re.IGNORECASE)
_MAP_WIN_RE = re.compile(r"map\s*[12345]\s*winner", re.IGNORECASE)
_CRYPTO_TICKER_RE = re.compile(r"\b(bitcoin|btc|ethereum|eth|solana|sol|xrp|doge|bnb|hype)\b", re.IGNORECASE)
_SPORTS_LEAGUE_RE = re.compile(
    r"\b(nba|nfl|nhl|mlb|ufc|atp|wta|epl|premier league|champions league|la liga|serie a|bundesliga|ncaa|f1)\b",
    re.IGNORECASE,
)
_MACRO_TOPIC_RE = re.compile(r"\b(fed|fomc|cpi|gdp|inflation|interest rate|recession|tariff|treasury)\b", re.IGNORECASE)
_SLUG_DATE_TAIL_RE = re.compile(r"-20\d{2}(?:-\d{2}-\d{2})?.*$")

_STAGE_SUFFIXES = (
    " Group",
    " Playoffs",
    " Play-In",
    " Closed Qualifier",
    " Open Qualifier",
    " Swiss",
    " Stage",
    " Series #",
    " Cup #",
)


def to_epoch_series(series: pd.Series) -> pd.Series:
    """Vectorized timestamp parser (~100x faster than row-wise .apply(to_epoch))."""
    if series.empty:
        return pd.Series(dtype="float64", index=series.index)
    num = pd.to_numeric(series, errors="coerce")
    num = num.where(num > 0, np.nan)
    num = np.where(num > 1e11, num / 1000.0, num)
    out = pd.Series(num, index=series.index, dtype="float64")

    need_dt = out.isna() & series.notna() & (series.astype(str).str.strip() != "")
    if need_dt.any():
        parsed = pd.to_datetime(series[need_dt], format="mixed", utc=True, errors="coerce")
        valid_dt = parsed.notna()
        if valid_dt.any():
            # Unit-agnostic epoch seconds (safe across pandas 2.x ns and 3.x us resolutions)
            epochs = (parsed[valid_dt] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
            out.loc[parsed[valid_dt].index] = epochs.to_numpy(dtype="float64")
    return out


def parse_market_type(title: str, event_slug: str = "") -> str:
    t = f"{title} {event_slug}".lower()
    if "temperature" in t or "highest-temperature" in t:
        return "WEATHER_TEMP"
    if "precipitation" in t or "rain" in t or "snow" in t or "hurricane" in t:
        return "WEATHER_OTHER"
    if "map handicap" in t:
        return "MAP_HANDICAP"
    if "rounds handicap" in t:
        return "ROUNDS_HANDICAP"
    if _MAP_WIN_RE.search(t):
        return "SINGLE_MAP"
    if "games total" in t or "total maps" in t or "o/u" in t or "over/under" in t:
        return "TOTAL_OU"
    if "(bo1)" in t:
        return "MATCH_BO1"
    if "(bo5)" in t:
        return "MATCH_BO5"
    if "(bo3)" in t:
        return "MATCH_BO3"
    if "spread" in t or "handicap" in t:
        return "SPREAD_HANDICAP"
    if _SPORTS_LEAGUE_RE.search(t) or " vs " in t or " vs. " in t:
        return "SPORTS_MATCH"
    if _CRYPTO_TICKER_RE.search(t):
        return "CRYPTO_PRICE"
    if _MACRO_TOPIC_RE.search(t):
        return "MACRO_ECON"
    if any(k in t for k in ("election", "president", "senate", "congress", "trump", "biden", "nominee", "vote")):
        return "POLITICS"
    if any(k in t for k in ("stock", "nasdaq", "s&p", "earnings", "close above", "gold", "oil")):
        return "FINANCE"
    return "OTHER"


def parse_group_label(title: str, event_title: str = "", event_slug: str = "") -> str:
    """Multi-category group label for LOGO & breakdown across all 11 Polymarket categories."""
    src = (event_title or title or "").strip()
    low = src.lower()

    if "temperature in " in low:
        m = _WEATHER_CITY_RE.search(src)
        if m:
            return f"Weather:{m.group(1).strip()}"

    if " - " in src:
        suffix = src.split(" - ", 1)[1].strip()
        for stage in _STAGE_SUFFIXES:
            idx = suffix.lower().find(stage.lower())
            if idx != -1:
                suffix = suffix[:idx].strip()
        if suffix:
            return suffix[:64]

    m_league = _SPORTS_LEAGUE_RE.search(f"{src} {event_slug}")
    if m_league:
        return f"Sports:{m_league.group(1).upper()}"

    m_crypto = _CRYPTO_TICKER_RE.search(f"{src} {event_slug}")
    if m_crypto:
        tok = m_crypto.group(1).upper()
        alias = {"BITCOIN": "BTC", "ETHEREUM": "ETH", "SOLANA": "SOL"}.get(tok, tok)
        return f"Crypto:{alias}"

    m_macro = _MACRO_TOPIC_RE.search(f"{src} {event_slug}")
    if m_macro:
        return f"Macro:{m_macro.group(1).upper()}"

    if event_slug:
        stem = _SLUG_DATE_TAIL_RE.sub("", event_slug.strip().lower()).strip("-")
        if stem:
            parts = stem.split("-")
            return "-".join(parts[:3])[:48]

    if any(k in low for k in ("handicap", "map 1", "map 2", "map 3", "games total")):
        return "Side_Market"
    return "Unknown"


def detect_profile_name(raw_pos: list[dict[str, Any]], raw_act: list[dict[str, Any]]) -> str:
    for source in (raw_pos[:25], raw_act[:30]):
        for item in source:
            for k in ("name", "pseudonym", "user_name", "userName"):
                cand = str(item.get(k) or "").strip()
                if is_valid_profile_name(cand):
                    return cand
    return ""


def _col(frame: pd.DataFrame, names: list[str], default: Any = None) -> pd.Series:
    for n in names:
        if n in frame.columns:
            return frame[n]
    return pd.Series([default] * len(frame), index=frame.index)


def _collapse_split_merge_vectorized(sm_df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized collapse of 2-leg SPLIT/MERGE positions by condition_id."""
    sm_sorted = sm_df.sort_values("true_cost", ascending=False)
    sm_sorted = sm_sorted.copy()
    sm_sorted["_w_p"] = sm_sorted["avg_price"] * sm_sorted["true_cost"]

    agg = sm_sorted.groupby("condition_id", sort=False).agg(
        first_ts=("first_ts", "min"),
        last_ts=("last_ts", "max"),
        status=("status", "first"),
        cost_source=("cost_source", "first"),
        hold_source=("hold_source", "first"),
        event_id=("event_id", "first"),
        event_slug=("event_slug", "first"),
        event_title=("event_title", "first"),
        event_cluster_id=("event_cluster_id", "first"),
        title=("title", "first"),
        market_type=("market_type", "first"),
        tournament=("tournament", "first"),
        group_label=("group_label", "first"),
        token_id=("token_id", lambda s: "|".join(sorted({str(x) for x in s if str(x)}))),
        outcome=("outcome", lambda s: "BOTH (" + "+".join(sorted({str(x) for x in s if str(x)})) + ")"),
        total_size=("total_size", "sum"),
        entry_fees_usdc=("entry_fees_usdc", "sum"),
        true_cost=("true_cost", "sum"),
        realized_pnl=("realized_pnl", "sum"),
        unrealized_pnl=("unrealized_pnl", "sum"),
        total_pnl=("total_pnl", "sum"),
        _w_p=("_w_p", "sum"),
        buy_count=("buy_count", "sum"),
        sell_count=("sell_count", "sum"),
        redeem_count=("redeem_count", "sum"),
        split_count=("split_count", "max"),
        merge_count=("merge_count", "max"),
        has_act_match=("has_act_match", "any"),
        accum_hours=("accum_hours", "max"),
        hold_hours=("hold_hours", "max"),
    ).reset_index()

    agg["record_type"] = "SETTLED_SPLIT_MERGE"
    agg["is_hedged"] = True
    agg["avg_price"] = np.where(agg["true_cost"] > 0, agg["_w_p"] / agg["true_cost"], 0.5).round(4)
    agg = agg.drop(columns=["_w_p"])

    agg["true_cost"] = agg["true_cost"].round(2)
    agg["realized_pnl"] = agg["realized_pnl"].round(2)
    agg["unrealized_pnl"] = agg["unrealized_pnl"].round(2)
    agg["total_pnl"] = agg["total_pnl"].round(2)
    agg["roi_pct"] = np.where(agg["true_cost"] > 0.05, (agg["total_pnl"] / agg["true_cost"]) * 100.0, np.nan).round(2)
    agg["is_win"] = agg["total_pnl"] > 0
    agg["is_expiry_win"] = False
    agg["avg_clip_usdc"] = (agg["true_cost"] / np.maximum(agg["buy_count"] + agg["split_count"], 1)).round(2)
    agg["exit_style"] = np.where(
        agg["merge_count"] > 0,
        "MERGED_2_SIDES",
        np.where(agg["sell_count"] > 0, "SPLIT_SOLD_SIDE", "SPLIT_HOLD"),
    )

    dt_first = pd.to_datetime(agg["first_ts"], unit="s", utc=True, errors="coerce").dt.tz_convert(VN_TZ)
    dt_last = pd.to_datetime(agg["last_ts"], unit="s", utc=True, errors="coerce").dt.tz_convert(VN_TZ)
    agg["entry_time_vn"] = dt_first.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    agg["last_time_vn"] = dt_last.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    agg["month"] = dt_first.dt.strftime("%Y-%m").fillna("Unknown")
    return agg


LEDGER_COLUMNS: list[str] = [
    "entry_time_vn",
    "last_time_vn",
    "month",
    "first_ts",
    "last_ts",
    "status",
    "record_type",
    "is_backtest_clean",
    "is_clob_only",
    "cost_source",
    "hold_source",
    "condition_id",
    "token_id",
    "event_id",
    "event_slug",
    "event_title",
    "event_cluster_id",
    "title",
    "outcome",
    "market_type",
    "tournament",
    "group_label",
    "is_hedged",
    "avg_price",
    "total_size",
    "entry_fees_usdc",
    "true_cost",
    "realized_pnl",
    "unrealized_pnl",
    "total_pnl",
    "roi_pct",
    "is_win",
    "is_expiry_win",
    "buy_count",
    "sell_count",
    "redeem_count",
    "split_count",
    "merge_count",
    "has_act_match",
    "avg_clip_usdc",
    "accum_hours",
    "hold_hours",
    "exit_style",
]


def build_canonical_ledger(
    raw_pos: list[dict[str, Any]],
    raw_act: list[dict[str, Any]],
    sells_complete: bool = False,
    window_days: int = 0,
    now_ts: float | None = None,
) -> pd.DataFrame:
    """Build ONE canonical ledger used identically by Finder and Backtest."""
    if not raw_pos:
        return pd.DataFrame(columns=LEDGER_COLUMNS)

    df = pd.DataFrame(raw_pos)
    df["status"] = _col(df, ["status", "_queried_status"], "CLOSED").astype(str).str.upper()
    df["condition_id"] = _col(df, ["condition_id"], "").astype(str).str.strip()
    df["token_id"] = _col(df, ["token_id", "asset", "asset_id"], "").astype(str).str.strip()
    df["event_id"] = _col(df, ["event_id"], "").astype(str).str.strip()
    df["event_slug"] = _col(df, ["event_slug", "slug"], "").astype(str).str.strip()
    df["event_title"] = _col(df, ["event_title"], "").astype(str).str.strip()
    df["title"] = _col(df, ["title", "question"], "").astype(str).str.strip()
    df["outcome"] = _col(df, ["outcome"], "").astype(str).str.strip()

    # Canonical dedup: (token_id, status) preserves OPEN + CLOSED re-entries
    df["_dedup_key"] = np.where(
        df["token_id"] != "",
        df["token_id"] + "|" + df["status"],
        df["condition_id"] + "|" + df["outcome"].str.lower() + "|" + df["status"],
    )
    df = df.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"]).reset_index(drop=True)

    df["avg_price"] = pd.to_numeric(_col(df, ["avg_price"]), errors="coerce").fillna(0.0)
    df["total_size"] = pd.to_numeric(_col(df, ["total_size"]), errors="coerce").fillna(0.0)
    df["current_size"] = pd.to_numeric(_col(df, ["current_size"]), errors="coerce").fillna(0.0)
    df["entry_cost_usdc"] = pd.to_numeric(_col(df, ["entry_cost_usdc"]), errors="coerce").fillna(0.0)
    df["total_cost_usdc"] = pd.to_numeric(_col(df, ["total_cost_usdc"]), errors="coerce").fillna(0.0)
    df["entry_fees_usdc"] = pd.to_numeric(_col(df, ["entry_fees_usdc"]), errors="coerce").fillna(0.0)
    df["current_value"] = pd.to_numeric(_col(df, ["current_value"]), errors="coerce").fillna(0.0)

    realized_s = pd.to_numeric(_col(df, ["realized_pnl"]), errors="coerce").fillna(0.0)
    unrealized_raw = pd.to_numeric(_col(df, ["unrealized_pnl"]), errors="coerce")
    implied_unrealized = np.where(df["status"] == "OPEN", df["current_value"] - df["entry_cost_usdc"], 0.0)
    unrealized_s = unrealized_raw.fillna(pd.Series(implied_unrealized, index=df.index)).fillna(0.0)
    df["realized_pnl"] = realized_s
    df["unrealized_pnl"] = unrealized_s
    df["total_pnl"] = df["realized_pnl"] + df["unrealized_pnl"]

    df["pos_last_ts"] = to_epoch_series(_col(df, ["last_event_at", "updated_at", "timestamp"]))
    df["pos_first_ts"] = to_epoch_series(_col(df, ["first_entry_at", "created_at"]))

    # Activity aggregation (vectorized groupby)
    if raw_act:
        adf = pd.DataFrame(raw_act)
        adf["act_type"] = _col(adf, ["type", "activity_type"], "TRADE").astype(str).str.upper()
        adf["act_token"] = _col(adf, ["token_id", "asset", "asset_id"], "").astype(str).str.strip()
        adf["act_cid"] = _col(adf, ["condition_id"], "").astype(str).str.strip()
        adf["act_side"] = _col(adf, ["side"], "").astype(str).str.upper()
        adf["act_price"] = pd.to_numeric(_col(adf, ["price"]), errors="coerce").fillna(0.0)
        adf["act_size"] = pd.to_numeric(_col(adf, ["size"]), errors="coerce").fillna(0.0)
        adf["act_usdc"] = pd.to_numeric(_col(adf, ["usdc_size", "amount_usdc", "amount"]), errors="coerce").fillna(0.0)
        adf["act_usdc"] = np.where(adf["act_usdc"] > 0, adf["act_usdc"], adf["act_price"] * adf["act_size"])
        adf["act_ts"] = to_epoch_series(_col(adf, ["timestamp", "created_at"]))

        trades = adf[(adf["act_type"] == "TRADE") & (adf["act_token"] != "")]
        buys = trades[trades["act_side"] == "BUY"].copy()
        sells = trades[trades["act_side"] == "SELL"]
        redeems = adf[(adf["act_type"] == "REDEEM") & (adf["act_token"] != "")]
        redeems_cid = adf[(adf["act_type"] == "REDEEM") & (adf["act_token"] == "") & (adf["act_cid"] != "")]

        if not buys.empty:
            buys["_w_weight"] = np.maximum(buys["act_usdc"], 1.0)
            buys["_ts_w"] = buys["act_ts"].fillna(0.0) * buys["_w_weight"]
            buys["_ts_w_denom"] = np.where(buys["act_ts"].notna(), buys["_w_weight"], 0.0)
            b_agg = buys.groupby("act_token", as_index=False).agg(
                act_buy_usdc=("act_usdc", "sum"),
                act_buy_shares=("act_size", "sum"),
                buy_count=("act_usdc", "count"),
                first_buy_ts=("act_ts", "min"),
                last_buy_ts=("act_ts", "max"),
                buy_ts_w=("_ts_w", "sum"),
                buy_ts_denom=("_ts_w_denom", "sum"),
            )
            df = df.merge(b_agg, left_on="token_id", right_on="act_token", how="left").drop(columns=["act_token"])
        else:
            for c, v in (
                ("act_buy_usdc", 0.0),
                ("act_buy_shares", 0.0),
                ("buy_count", 0),
                ("first_buy_ts", np.nan),
                ("last_buy_ts", np.nan),
                ("buy_ts_w", 0.0),
                ("buy_ts_denom", 0.0),
            ):
                df[c] = v

        if not sells.empty:
            s_agg = sells.groupby("act_token", as_index=False).agg(
                act_sell_usdc=("act_usdc", "sum"),
                sell_count=("act_usdc", "count"),
                last_sell_ts=("act_ts", "max"),
            )
            df = df.merge(s_agg, left_on="token_id", right_on="act_token", how="left").drop(columns=["act_token"])
        else:
            df["act_sell_usdc"] = 0.0
            df["sell_count"] = 0
            df["last_sell_ts"] = np.nan

        if not redeems.empty:
            r_agg = redeems.groupby("act_token", as_index=False).agg(
                redeem_count=("act_usdc", "count"),
                last_redeem_ts=("act_ts", "max"),
            )
            df = df.merge(r_agg, left_on="token_id", right_on="act_token", how="left").drop(columns=["act_token"])
        else:
            df["redeem_count"] = 0
            df["last_redeem_ts"] = np.nan

        if not redeems_cid.empty:
            rc_agg = redeems_cid.groupby("act_cid", as_index=False).agg(
                _rc_cnt=("act_usdc", "count"),
                _rc_ts=("act_ts", "max"),
            )
            df = df.merge(rc_agg, left_on="condition_id", right_on="act_cid", how="left").drop(columns=["act_cid"])
            df["redeem_count"] = df["redeem_count"].fillna(0) + df["_rc_cnt"].fillna(0)
            df["last_redeem_ts"] = df["last_redeem_ts"].combine_first(df["_rc_ts"])
            df = df.drop(columns=["_rc_cnt", "_rc_ts"])

        splits = adf[(adf["act_type"] == "SPLIT") & (adf["act_cid"] != "")]
        if not splits.empty:
            sp_agg = splits.groupby("act_cid", as_index=False).agg(
                split_usdc=("act_usdc", "sum"),
                split_shares=("act_size", "sum"),
                split_count=("act_usdc", "count"),
                first_split_ts=("act_ts", "min"),
            )
            df = df.merge(sp_agg, left_on="condition_id", right_on="act_cid", how="left").drop(columns=["act_cid"])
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
            df = df.merge(mg_agg, left_on="condition_id", right_on="act_cid", how="left").drop(columns=["act_cid"])
        else:
            df["merge_usdc"] = 0.0
            df["merge_count"] = 0
            df["last_merge_ts"] = np.nan
    else:
        for c in (
            "act_buy_usdc",
            "act_buy_shares",
            "act_sell_usdc",
            "split_usdc",
            "split_shares",
            "merge_usdc",
            "buy_ts_w",
            "buy_ts_denom",
        ):
            df[c] = 0.0
        for c in ("buy_count", "sell_count", "redeem_count", "split_count", "merge_count"):
            df[c] = 0
        for c in ("first_buy_ts", "last_buy_ts", "last_sell_ts", "last_redeem_ts", "first_split_ts", "last_merge_ts"):
            df[c] = np.nan

    for c in ("buy_count", "sell_count", "redeem_count", "split_count", "merge_count"):
        df[c] = df[c].fillna(0).astype(int)
    for c in (
        "act_buy_usdc",
        "act_buy_shares",
        "act_sell_usdc",
        "split_usdc",
        "split_shares",
        "merge_usdc",
        "buy_ts_w",
        "buy_ts_denom",
    ):
        df[c] = df[c].fillna(0.0)

    # Canonical cost waterfall (recovers CLOSED cost via total_size * avg_price!)
    pos_entry_cost = np.maximum(df["entry_cost_usdc"], df["total_cost_usdc"])
    act_buy = df["act_buy_usdc"]
    has_act_buy = act_buy > 0.05
    has_pos_entry = pos_entry_cost > 0.05

    valid_total_size_cost = (
        (~has_act_buy)
        & (~has_pos_entry)
        & (df["split_count"] == 0)
        & (df["total_size"] > 0)
        & (df["avg_price"] > 0.001)
        & (df["avg_price"] <= 1.0)
    )
    total_size_cost = np.where(valid_total_size_cost, df["total_size"] * df["avg_price"], 0.0)

    split_side_cost = np.where(df["split_usdc"] > 0, df["split_usdc"] * 0.5, df["split_shares"] * 0.5)
    no_direct_cost = (~has_act_buy) & (~has_pos_entry) & (total_size_cost <= 0.05) & (split_side_cost <= 0.0)

    can_imply_win = (
        no_direct_cost
        & (df["avg_price"] > 0.001)
        & (df["avg_price"] < 0.999)
        & (df["realized_pnl"] > 0)
        & (df["merge_count"] == 0)
    )
    can_imply_loss = no_direct_cost & (df["realized_pnl"] < 0) & (df["merge_count"] == 0)
    implied_cost = np.where(
        can_imply_win,
        df["realized_pnl"] * df["avg_price"] / (1.0 - df["avg_price"]),
        np.where(can_imply_loss, df["realized_pnl"].abs(), 0.0),
    )

    df["true_cost"] = np.where(
        has_act_buy & has_pos_entry,
        np.maximum(act_buy, pos_entry_cost),
        np.where(
            has_act_buy,
            act_buy,
            np.where(
                has_pos_entry,
                pos_entry_cost,
                np.where(
                    total_size_cost > 0.05,
                    total_size_cost,
                    np.where(
                        split_side_cost > 0.0,
                        split_side_cost,
                        np.where(implied_cost > 0.05, implied_cost, np.maximum(act_buy, pos_entry_cost)),
                    ),
                ),
            ),
        ),
    )

    df["cost_source"] = np.where(
        has_act_buy & (act_buy >= pos_entry_cost),
        "ACTIVITY_TRADE",
        np.where(
            has_pos_entry,
            "POSITIONS_ENTRY",
            np.where(
                total_size_cost > 0.05,
                "POSITIONS_TOTAL_SIZE",
                np.where(
                    split_side_cost > 0.0,
                    "ACTIVITY_SPLIT",
                    np.where(implied_cost > 0.05, "IMPLIED_FROM_PNL", "UNAVAILABLE"),
                ),
            ),
        ),
    )

    implied_p = np.where(
        df["act_buy_shares"] > 0,
        df["act_buy_usdc"] / df["act_buy_shares"].replace(0, np.nan),
        np.where(df["split_count"] > 0, 0.5, 0.0),
    )
    df["avg_price"] = np.where(df["avg_price"] > 0, df["avg_price"], implied_p)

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
    if df.empty:
        return pd.DataFrame(columns=LEDGER_COLUMNS)

    # Canonical timestamps & hold hours (VWAP activity -> positions timestamps -> missing)
    df["first_ts"] = (
        df["first_buy_ts"]
        .fillna(df["first_split_ts"])
        .fillna(df["pos_first_ts"])
        .fillna(df["pos_last_ts"])
    )
    act_exit_ts = pd.concat([df["last_sell_ts"], df["last_redeem_ts"], df["last_merge_ts"]], axis=1).max(axis=1)
    df["last_ts"] = (
        df["pos_last_ts"]
        .fillna(act_exit_ts)
        .fillna(df["last_buy_ts"])
        .fillna(df["first_ts"])
    )

    vwap_buy_ts = np.where(df["buy_ts_denom"] > 0, df["buy_ts_w"] / df["buy_ts_denom"], np.nan)
    vwap_exit_ts = act_exit_ts.fillna(df["pos_last_ts"])
    has_vwap_hold = np.isfinite(vwap_buy_ts) & vwap_exit_ts.notna() & (vwap_exit_ts >= vwap_buy_ts)
    has_pos_hold = df["pos_first_ts"].notna() & df["pos_last_ts"].notna() & (df["pos_last_ts"] >= df["pos_first_ts"])

    df["hold_hours"] = np.where(
        has_vwap_hold,
        (vwap_exit_ts - vwap_buy_ts) / 3600.0,
        np.where(has_pos_hold, (df["pos_last_ts"] - df["pos_first_ts"]) / 3600.0, np.nan),
    )
    df["hold_hours"] = pd.Series(df["hold_hours"], index=df.index).round(2)
    df["hold_source"] = np.where(
        has_vwap_hold,
        "ACTIVITY_VWAP",
        np.where(has_pos_hold, "POSITIONS_TIMESTAMPS", "MISSING"),
    )
    df["accum_hours"] = ((df["last_buy_ts"].fillna(df["first_ts"]) - df["first_ts"]) / 3600.0).clip(lower=0.0).round(2)

    # Optional rolling time-window filter (keeps OPEN for baghold audit, unbiased on settled)
    if window_days and window_days > 0:
        ref_now = time.time() if now_ts is None else now_ts
        cutoff_ts = ref_now - float(window_days) * 86400.0
        in_win = (
            (df["status"] == "OPEN")
            | (df["last_ts"].notna() & (df["last_ts"] >= cutoff_ts))
            | (df["first_ts"].notna() & (df["first_ts"] >= cutoff_ts))
        )
        df = df[in_win].reset_index(drop=True)
        if df.empty:
            return pd.DataFrame(columns=LEDGER_COLUMNS)

    dt_first = pd.to_datetime(df["first_ts"], unit="s", utc=True, errors="coerce").dt.tz_convert(VN_TZ)
    dt_last = pd.to_datetime(df["last_ts"], unit="s", utc=True, errors="coerce").dt.tz_convert(VN_TZ)
    df["entry_time_vn"] = dt_first.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    df["last_time_vn"] = dt_last.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    df["month"] = dt_first.dt.strftime("%Y-%m").fillna("Unknown")

    is_open = df["status"] == "OPEN"
    has_split_merge = (
        (df["split_count"] > 0)
        | (df["merge_count"] > 0)
        | (df["cost_source"] == "ACTIVITY_SPLIT")
        | (df["status"] == "MERGEABLE")
    )
    is_valid_clob = (
        (~is_open)
        & (~has_split_merge)
        & (df["cost_source"].isin(["ACTIVITY_TRADE", "POSITIONS_ENTRY", "POSITIONS_TOTAL_SIZE"]))
        & (df["true_cost"] > 0.05)
        & (df["avg_price"] > 0.0)
        & (df["avg_price"] <= 1.0)
    )
    df["record_type"] = np.where(
        is_open,
        "OPEN",
        np.where(has_split_merge, "SETTLED_SPLIT_MERGE", np.where(is_valid_clob, "SETTLED_CLOB", "SETTLED_ESTIMATED")),
    )

    # Anti-hollow-twin: redeem alone does NOT count as has_act_match when sells history is incomplete
    df["has_act_match"] = (df["buy_count"] + df["sell_count"]) > 0

    if sells_complete:
        df["exit_style"] = np.where(
            is_open,
            "OPEN",
            np.where(
                df["merge_count"] > 0,
                "MERGED_2_SIDES",
                np.where(
                    df["split_count"] > 0,
                    np.where(df["sell_count"] > 0, "SPLIT_SOLD_SIDE", "SPLIT_HOLD"),
                    np.where(
                        df["sell_count"] == 0,
                        "HOLD_TO_EXPIRY",
                        np.where(df["act_sell_usdc"] >= df["true_cost"] * 0.8, "SOLD_EARLY", "PARTIAL_SELL"),
                    ),
                ),
            ),
        )
    else:
        df["exit_style"] = np.where(
            is_open,
            "OPEN",
            np.where(
                df["merge_count"] > 0,
                "MERGED_2_SIDES",
                np.where(
                    df["split_count"] > 0,
                    np.where(df["sell_count"] > 0, "SPLIT_SOLD_SIDE", "SPLIT_HOLD"),
                    np.where(
                        ~df["has_act_match"],
                        "UNKNOWN",
                        np.where(
                            df["sell_count"] == 0,
                            "HOLD_TO_EXPIRY",
                            np.where(
                                (df["redeem_count"] > 0) | (df["act_sell_usdc"] < df["true_cost"] * 0.8),
                                "PARTIAL_SELL",
                                "SOLD_EARLY",
                            ),
                        ),
                    ),
                ),
            ),
        )

    df["is_win"] = np.where(
        df["status"] == "REDEEMABLE",
        True,
        np.where(df["status"] == "REDEEMABLE_LOST", False, df["total_pnl"] > 0),
    )
    # Expiry win requires both positive PnL and non-early-scalp hold-to-expiry (or substantial payoff)
    df["is_expiry_win"] = df["is_win"] & (df["exit_style"] == "HOLD_TO_EXPIRY")

    df["roi_pct"] = np.where(
        (df["true_cost"] > 0.05) & (df["cost_source"] != "UNAVAILABLE"),
        (df["total_pnl"] / df["true_cost"]) * 100.0,
        np.nan,
    ).round(2)
    df["avg_clip_usdc"] = np.where(df["buy_count"] > 0, df["true_cost"] / df["buy_count"], df["true_cost"]).round(2)

    # Canonical event cluster id (event_id -> event_slug -> condition_id)
    df["event_cluster_id"] = np.where(
        df["event_id"] != "",
        "ev:" + df["event_id"],
        np.where(df["event_slug"] != "", "slug:" + df["event_slug"], "cid:" + df["condition_id"]),
    )

    # Canonical is_hedged: requires >= $10 on >= 2 distinct outcomes of same condition_id
    sig_pos = df[(df["condition_id"] != "") & (df["true_cost"] >= 10.0)]
    cid_out_cnt = sig_pos.groupby("condition_id")["outcome"].nunique()
    hedged_cids = set(cid_out_cnt[cid_out_cnt >= 2].index)
    df["is_hedged"] = df["condition_id"].isin(hedged_cids)

    df["market_type"] = [parse_market_type(t, s) for t, s in zip(df["title"], df["event_slug"])]
    df["group_label"] = [
        parse_group_label(t, et, s) for t, et, s in zip(df["title"], df["event_title"], df["event_slug"])
    ]
    df["tournament"] = df["group_label"]

    df["avg_price"] = df["avg_price"].round(4)
    df["true_cost"] = df["true_cost"].round(2)
    df["realized_pnl"] = df["realized_pnl"].round(2)
    df["unrealized_pnl"] = df["unrealized_pnl"].round(2)
    df["total_pnl"] = df["total_pnl"].round(2)
    df["entry_fees_usdc"] = df["entry_fees_usdc"].round(4)

    # Vectorized SPLIT/MERGE 2-leg collapse
    sm_mask = (df["record_type"] == "SETTLED_SPLIT_MERGE") & (df["condition_id"] != "")
    if sm_mask.any():
        sm_collapsed = _collapse_split_merge_vectorized(df[sm_mask])
        other_df = df[~sm_mask].copy()
        df = pd.concat([other_df, sm_collapsed], ignore_index=True, sort=False)

    df["is_backtest_clean"] = ~df["record_type"].isin(["OPEN", "SETTLED_ESTIMATED"])
    df["is_clob_only"] = df["record_type"] == "SETTLED_CLOB"
    df = df.sort_values("first_ts", ascending=True, na_position="last").reset_index(drop=True)

    return df[[c for c in LEDGER_COLUMNS if c in df.columns]].copy()
