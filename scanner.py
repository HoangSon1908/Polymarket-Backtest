"""Tab 2: Polymarket Backtest & Agent Underwriting Extractor v9.0 — Thin Streamlit UI over poly_core."""

from __future__ import annotations

import asyncio
import os
import re

import pandas as pd
import streamlit as st

from poly_core import (
    CORE_VERSION,
    HAS_HTTP2,
    AsyncRunner,
    IntelStore,
    PolymarketClient,
    build_agent_dossier,
    build_agent_markdown,
    build_ai_slim_df,
    compare_wallets,
    json_dumps,
    run_wallet_audit,
    sanitize_filename_part,
)

st.set_page_config(
    page_title=f"Polymarket Backtest Extractor (v{CORE_VERSION})",
    page_icon="🧬",
    layout="wide",
)

DEFAULT_WALLET = "0x474D6503CD4867D611b012ED6c8a6fAAaf5e6b5f"
_FRAGMENT = getattr(st, "fragment", lambda fn: fn)


def _get_secret(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key)
        if val:
            return str(val).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


def _qp_get(key: str, default: str = "") -> str:
    try:
        val = st.query_params.get(key, default)
        if isinstance(val, list):
            return str(val[0]).strip() if val else default
        return str(val).strip() if val is not None else default
    except Exception:
        return default


@st.cache_resource(show_spinner=False)
def get_runtime() -> tuple[AsyncRunner, PolymarketClient, IntelStore]:
    runner = AsyncRunner()
    client = PolymarketClient(max_concurrency=24)
    store = IntelStore(
        db_path=_get_secret("POLY_CACHE_DB") or None,
        turso_url=_get_secret("TURSO_DATABASE_URL") or None,
        turso_token=_get_secret("TURSO_AUTH_TOKEN") or None,
    )
    return runner, client, store


runner, client, store = get_runtime()

qp_wallet = _qp_get("wallet")
qp_wallets = _qp_get("wallets")
qp_name = _qp_get("name")
qp_autorun = _qp_get("autorun") in ("1", "true", "yes")

with st.sidebar:
    st.header(f"🧬 Backtest Engine v{CORE_VERSION}")
    st_stats = store.stats()
    proto_lbl = "HTTP/2" if HAS_HTTP2 else "HTTP/1.1"
    st.caption(
        f"💾 **{store.backend_label}** ({proto_lbl})\n\n"
        f"Ví đã sync: **{st_stats['wallets_synced']:,}** • "
        f"Kèo: **{st_stats['positions']:,}** • "
        f"Activities: **{st_stats['activities']:,}**"
    )
    if st.button("🧹 Xóa Cache cục bộ", use_container_width=True):
        store.clear_cache()
        st.toast("Đã dọn sạch Cache!")
        st.rerun()

st.title(f"🧬 Polymarket Backtest & Underwriting v{CORE_VERSION}")
st.caption(
    "Lõi toán học đồng nhất với Finder • Tự tính 4 trục kiểm định độc lập (Time-Split 70/30 OOS, LOGO, Block Bootstrap 2,000×, Ma sát Slippage) • Đóng gói Agent Dossier chống Prompt Injection."
)

tab_single, tab_compare = st.tabs(["🔬 Kiểm toán 1 Ví (Deep Audit)", "⚖️ So sánh Nhiều Ví (Chống Trùng Kèo)"])

# ======================== TAB A: SINGLE WALLET DEEP AUDIT ========================
with tab_single:
    col_w, col_n, col_win, col_ref = st.columns([2.2, 1.2, 1.0, 0.8])
    wallet_input = col_w.text_input(
        "Địa chỉ ví (0x...) hoặc @username",
        value=qp_wallet or DEFAULT_WALLET,
        key="single_wallet_in",
    )
    custom_name_input = col_n.text_input(
        "Tên file gợi nhớ (tùy chọn)",
        value=qp_name,
        placeholder="Bỏ trống = tự lấy profile",
        key="single_name_in",
    )
    window_days_in = col_win.selectbox(
        "Cửa sổ dữ liệu",
        options=[0, 180, 90, 30],
        format_func=lambda d: "Toàn bộ lịch sử" if d == 0 else f"{d} ngày gần nhất",
        index=0,
        key="single_win_in",
    )
    force_refresh = col_ref.checkbox("Tải mới", value=False, help="Bỏ qua cache 1h để kéo delta mới nhất")

    run_clicked = st.button("⚡ TRÍCH XUẤT & KIỂM TOÁN 4 TRỤC", type="primary", use_container_width=True)

    # Auto-run when opened via 1-click link from Finder (?wallet=0x...&autorun=1)
    autorun_sig = f"single:{qp_wallet}:{window_days_in}"
    should_autorun = bool(qp_wallet and qp_autorun and st.session_state.get("last_autorun_sig") != autorun_sig)

    if run_clicked or should_autorun:
        if should_autorun:
            st.session_state["last_autorun_sig"] = autorun_sig
        with st.spinner("Đang đồng bộ Async HTTP/2 & chạy 4 trục kiểm định NumPy..."):
            try:
                res = runner.run(
                    run_wallet_audit(
                        client=client,
                        store=store,
                        raw_input=wallet_input,
                        window_days=int(window_days_in),
                        bootstrap_iters=2000,
                        slippage_bps_grid=(0, 50, 100, 200),
                        force_refresh=bool(force_refresh),
                        resolve_name=True,
                    )
                )
                if "error" in res:
                    st.error(res["error"])
                else:
                    st.session_state["backtest_pack_v9"] = res
            except Exception as exc:
                st.error(f"Lỗi gọi API: {exc}")

    pack = st.session_state.get("backtest_pack_v9")
    if pack:
        ledger_df: pd.DataFrame = pack["ledger_df"]
        metrics: dict = pack["metrics"]
        receipt: dict = pack["data_receipt"]
        wallet_addr: str = pack["wallet"]
        auto_name: str = pack["profile_name"]

        if ledger_df.empty:
            st.warning(f"Không có dữ liệu giao dịch cho ví `{wallet_addr}`.")
        else:
            s = metrics["summary"]
            src_lbl = "⚡ Cache Hit (0 HTTP calls)" if receipt.get("cache_hit") else (
                "🔄 Delta Sync" if receipt.get("delta_synced") else "🌐 Full Async Sync"
            )
            warn_parts = []
            if receipt.get("positions_truncated"):
                warn_parts.append("⚠️ Positions bị cắt trần")
            if receipt.get("activity_truncated"):
                warn_parts.append("⚠️ Activity bị cắt trần")
            if not receipt.get("sells_complete"):
                warn_parts.append("⚠️ Lịch sử SELL chưa đầy đủ")

            st.caption(
                f"Ví: `{wallet_addr}` • Profile: **{auto_name}** • {src_lbl} (**{pack['elapsed_sec']}s**) • "
                f"Sells 100%: `{receipt.get('sells_complete')}` • Sync: `{receipt.get('synced_at_utc')}`"
            )
            if warn_parts:
                st.warning(" | ".join(warn_parts))

            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Clean Volume", f"${s['clean_volume_usd']:,.0f}")
            k2.metric("Clean PnL", f"${s['clean_pnl_usd']:+,.2f}", f"ROI {s['clean_roi_pct']:+.2f}%")
            k3.metric("Markets / Events", f"{s['clean_markets']:,} / {s['clean_events']:,}", f"WR {s['clean_winrate_pct']:.1f}%")
            k4.metric("Event-Clustered Z", f"{s['event_z']:.2f}", f"CondZ {s['cond_z']:.2f}")
            k5.metric("PnL exTop5", f"${s['pnl_ex_top5_usd']:+,.0f}", f"Hedge {s['hedge_vol_pct']:.1f}%")
            k6.metric("Breakeven Slippage", f"{metrics['breakeven_slippage_bps']:.0f} bps", f"Hold {s['med_hold_hours']}h")

            st.subheader("🔬 Kiểm Định Độc Lập 4 Trục (Tính Chính Xác Bằng NumPy)")
            ax1, ax2 = st.columns(2)

            with ax1:
                st.markdown("**1. Phân tách Thời gian 70/30 (IS vs OOS — đã loại hàng thiếu timestamp)**")
                oos = metrics.get("oos_time_split")
                if oos:
                    is_d, oos_d = oos["in_sample"], oos["out_of_sample"]
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"Giai đoạn": "In-Sample (70% đầu)", "N": is_d["n"], "Events": is_d["events"], "WR%": is_d["wr_pct"], "Vol ($)": is_d["volume_usd"], "PnL ($)": is_d["pnl_usd"], "ROI%": is_d["roi_pct"], "EventZ": is_d["event_z"]},
                                {"Giai đoạn": "Out-of-Sample (30% cuối)", "N": oos_d["n"], "Events": oos_d["events"], "WR%": oos_d["wr_pct"], "Vol ($)": oos_d["volume_usd"], "PnL ($)": oos_d["pnl_usd"], "ROI%": oos_d["roi_pct"], "EventZ": oos_d["event_z"]},
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                    if oos["missing_ts_rows_excluded"] > 0:
                        st.caption(f"Đã loại {oos['missing_ts_rows_excluded']} lệnh thiếu timestamp khỏi phép chia OOS.")
                else:
                    st.info("Không đủ ≥10 lệnh có timestamp để chia IS/OOS.")

                st.markdown("**3. Block Bootstrap theo Event (2,000× tái lấy mẫu)**")
                bs = metrics.get("bootstrap")
                if bs:
                    ci = bs["roi_ci95"]
                    b1, b2, b3 = st.columns(3)
                    b1.metric("ROI 95% CI", f"[{ci[0]:+.1f}%, {ci[1]:+.1f}%]")
                    b2.metric("P(ROI > 0%)", f"{bs['p_roi_positive']*100:.1f}%")
                    b3.metric("P(ROI > 3%)", f"{bs['p_roi_gt_3pct']*100:.1f}%")
                else:
                    st.info("Cần ≥3 events độc lập để chạy Block Bootstrap.")

            with ax2:
                st.markdown("**2. LOGO (Loại bỏ Event & Nhóm lãi lớn nhất)**")
                logo_rows = []
                if metrics.get("logo_event"):
                    le = metrics["logo_event"]
                    logo_rows.append(
                        {
                            "Trục LOGO": "Bỏ Top 1 Event",
                            "Bị loại": le["dropped_event_title"][:45],
                            "PnL bỏ ($)": le["dropped_pnl_usd"],
                            "PnL còn lại ($)": le["remaining_pnl_usd"],
                            "ROI còn lại (%)": le["remaining_roi_pct"],
                            "EventZ còn lại": le["remaining_event_z"],
                        }
                    )
                if metrics.get("logo_group"):
                    lg = metrics["logo_group"]
                    logo_rows.append(
                        {
                            "Trục LOGO": "Bỏ Top 1 Nhóm/Giải",
                            "Bị loại": lg["dropped_group"],
                            "PnL bỏ ($)": lg["dropped_pnl_usd"],
                            "PnL còn lại ($)": lg["remaining_pnl_usd"],
                            "ROI còn lại (%)": lg["remaining_roi_pct"],
                            "EventZ còn lại": lg["remaining_event_z"],
                        }
                    )
                if logo_rows:
                    st.dataframe(pd.DataFrame(logo_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("Không đủ ≥2 events/nhóm để chạy LOGO.")

                st.markdown("**4. Ma sát phí & Trượt giá Taker / Copy-Lag**")
                sg = metrics.get("slippage_grid") or []
                if sg:
                    st.dataframe(
                        pd.DataFrame(sg).rename(
                            columns={"slippage_bps": "Trượt giá (+bps)", "pnl_usd": "PnL sau trượt ($)", "roi_pct": "ROI sau trượt (%)"}
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

            @_FRAGMENT
            def _render_export_and_agent_pack() -> None:
                st.divider()
                st.subheader("🤖 Gói Agent Dossier & Xuất Dữ Liệu (Cập nhật tức thì)")
                final_label = sanitize_filename_part(custom_name_input) or sanitize_filename_part(auto_name) or wallet_addr[:10]
                dossier = build_agent_dossier(pack)
                dossier_json = json_dumps(dossier)
                dossier_md = build_agent_markdown(dossier)

                with st.expander(
                    f"📋 Copy Agent Dossier (~{int(len(dossier_json) / 3.5):,} tokens — Đã tính sẵn 4 trục & chống Prompt Injection)",
                    expanded=True,
                ):
                    t_md, t_json = st.tabs(["📋 Markdown Brief (Dán thẳng Gemini/Claude)", "🤖 Typed JSON Dossier (Agent/API)"])
                    t_md.code(dossier_md, language="markdown")
                    t_json.code(dossier_json, language="json")

                oc1, oc2, oc3 = st.columns([1.2, 1.0, 1.0])
                ai_clean_only = oc1.checkbox("CSV AI: Chỉ kèo Clean", value=True, key="frag_clean")
                ai_months_opt = oc2.selectbox(
                    "Phạm vi tháng (CSV AI)",
                    options=[2, 1, 3, 0],
                    format_func=lambda m: "Toàn bộ lịch sử" if m == 0 else f"{m} tháng gần nhất",
                    key="frag_months",
                )
                ai_min_cost = oc3.number_input("Min vốn ví gốc ($)", min_value=0, value=0, step=100, key="frag_mincost")

                ai_df = build_ai_slim_df(
                    ledger_df,
                    clean_only=ai_clean_only,
                    recent_months=int(ai_months_opt),
                    min_whale_cost=float(ai_min_cost),
                )
                raw_bytes = ledger_df.to_csv(index=False).encode("utf-8-sig")
                ai_bytes = ai_df.to_csv(index=False).encode("utf-8-sig")
                saved_pct = (1.0 - len(ai_bytes) / max(len(raw_bytes), 1)) * 100.0
                st.caption(
                    f"CSV AI gọn hơn **{saved_pct:.0f}%** ({len(ai_df):,}/{len(ledger_df):,} dòng • "
                    f"~**{int(len(ai_bytes) / 3.2):,} tokens**) • Nguồn vốn: `{metrics.get('cost_source_breakdown')}`"
                )

                d1, d2, d3 = st.columns(3)
                d1.download_button(
                    label=f"🤖 TẢI AGENT DOSSIER ({final_label}_dossier.json)",
                    data=dossier_json.encode("utf-8"),
                    file_name=f"{final_label}_dossier.json",
                    mime="application/json",
                    type="primary",
                    use_container_width=True,
                )
                d2.download_button(
                    label=f"⚡ TẢI CSV SIÊU GỌN ({final_label}_ai.csv)",
                    data=ai_bytes,
                    file_name=f"{final_label}_ai.csv",
                    mime="text/csv",
                    use_container_width=True,
                    disabled=ai_df.empty,
                )
                d3.download_button(
                    label=f"📦 TẢI CSV GỐC ĐẦY ĐỦ ({final_label}.csv)",
                    data=raw_bytes,
                    file_name=f"{final_label}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            _render_export_and_agent_pack()

# ======================== TAB B: MULTI-WALLET BATCH COMPARE ========================
with tab_compare:
    default_batch = "\n".join(w.strip() for w in qp_wallets.split(",") if w.strip()) if qp_wallets else ""
    batch_txt = st.text_area(
        "Dán danh sách nhiều ví (mỗi dòng 1 địa chỉ 0x... hoặc @username)",
        value=default_batch,
        height=130,
        placeholder="0x1111...\n0x2222...\n0x3333...",
    )
    cmp_win = st.selectbox(
        "Cửa sổ so sánh",
        options=[180, 90, 365, 0],
        format_func=lambda d: "Toàn bộ lịch sử" if d == 0 else f"{d} ngày gần nhất",
        index=0,
        key="cmp_win_in",
    )
    cmp_btn = st.button("⚖️ SO SÁNH CHÉO & PHÁT HIỆN VÍ TRÙNG KÈO", type="primary", use_container_width=True)

    cmp_sig = f"cmp:{qp_wallets}:{cmp_win}"
    should_auto_cmp = bool(qp_wallets and qp_autorun and st.session_state.get("last_cmp_sig") != cmp_sig)

    if cmp_btn or should_auto_cmp:
        if should_auto_cmp:
            st.session_state["last_cmp_sig"] = cmp_sig
        raw_list = [x.strip() for x in re.split(r"[\s,;]+", batch_txt) if x.strip()]
        uniq_list = list(dict.fromkeys(raw_list))[:12]
        if len(uniq_list) < 2:
            st.warning("Cần ít nhất 2 ví để so sánh chéo.")
        else:
            with st.spinner(f"Đang kiểm toán song song {len(uniq_list)} ví..."):
                async def _run_batch():
                    return await asyncio.gather(
                        *(
                            run_wallet_audit(
                                client=client,
                                store=store,
                                raw_input=w,
                                window_days=int(cmp_win),
                                bootstrap_iters=1000,
                                resolve_name=True,
                            )
                            for w in uniq_list
                        )
                    )

                batch_res = runner.run(_run_batch())
                ledgers = {}
                summary_rows = []
                for r in batch_res:
                    if "error" in r:
                        st.warning(r["error"])
                        continue
                    w = r["wallet"]
                    ledgers[w] = r["ledger_df"]
                    sm = r["metrics"]["summary"]
                    summary_rows.append(
                        {
                            "profile": r["profile_name"],
                            "wallet": w,
                            "clean_trades": sm["clean_trades"],
                            "clean_events": sm["clean_events"],
                            "clean_vol_usd": sm["clean_volume_usd"],
                            "clean_pnl_usd": sm["clean_pnl_usd"],
                            "clean_roi_pct": sm["clean_roi_pct"],
                            "event_z": sm["event_z"],
                            "breakeven_bps": r["metrics"]["breakeven_slippage_bps"],
                        }
                    )
                if len(ledgers) >= 2:
                    st.session_state["compare_pack_v9"] = {
                        "summaries": summary_rows,
                        "comparison": compare_wallets(ledgers),
                    }

    cpack = st.session_state.get("compare_pack_v9")
    if cpack:
        st.subheader("📊 Bảng So Sánh Hiệu Suất")
        st.dataframe(pd.DataFrame(cpack["summaries"]), use_container_width=True, hide_index=True)

        st.subheader("🔗 Ma Trận Trùng Kèo & Tương Quan PnL (Phát Hiện Clone / Syndicate)")
        st.dataframe(pd.DataFrame(cpack["comparison"]["pairs"]), use_container_width=True, hide_index=True)

        with st.expander("🤖 Copy JSON So Sánh cho Agent Phân Bổ Vốn", expanded=False):
            st.code(json_dumps({"schema_version": "1.0", **cpack}), language="json")
