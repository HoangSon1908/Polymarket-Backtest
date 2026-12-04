# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "marimo>=0.20",
#     "httpx[http2]>=0.27,<1.0",
#     "orjson>=3.10",
#     "numpy>=1.26",
#     "pandas>=2.2",
#     "pytest>=8.0",
# ]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full", app_title="Polymarket Backtest & Underwriting v9.0")

with app.setup:
    import asyncio
    import os
    from pathlib import Path
    import re
    import sys

    import marimo as mo
    import pandas as pd

    APP_DIR = Path(__file__).resolve().parent
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))

    from poly_core import (
        CORE_VERSION,
        HAS_HTTP2,
        IntelStore,
        PolymarketClient,
        build_agent_dossier,
        build_agent_markdown,
        build_ai_slim_df,
        compare_wallets,
        json_dumps,
        run_wallet_audit,
        sanitize_filename_part,
        sanitize_untrusted_text,
    )

    DEFAULT_WALLET = "0x474D6503CD4867D611b012ED6c8a6fAAaf5e6b5f"


@app.function
def extract_query_params(qp) -> dict:
    if qp is None:
        return {}
    if hasattr(qp, "to_dict"):
        return qp.to_dict()
    return dict(qp)


@app.function
def read_query_param(qp: dict, key: str, default: str = "") -> str:
    val = qp.get(key, default)
    if isinstance(val, list):
        return str(val[0]).strip() if val else default
    return str(val).strip() if val is not None else default


@app.function
def parse_wallet_list(raw_text: str, max_items: int = 12) -> list[str]:
    tokens = [x.strip() for x in re.split(r"[\s,;]+", raw_text or "") if x.strip()]
    return list(dict.fromkeys(tokens))[:max_items]


@app.cell
def _():
    is_script_mode = mo.app_meta().mode == "script"
    get_store_rev, set_store_rev = mo.state(0)
    raw_qp = extract_query_params(mo.query_params()) if mo.running_in_notebook() else {}
    qp_wallet = read_query_param(raw_qp, "wallet")
    qp_wallets = read_query_param(raw_qp, "wallets")
    qp_name = read_query_param(raw_qp, "name")
    qp_autorun = read_query_param(raw_qp, "autorun").lower() in ("1", "true", "yes")

    client = PolymarketClient(max_concurrency=24)
    store = IntelStore(
        db_path=os.getenv("POLY_CACHE_DB") or None,
        turso_url=os.getenv("TURSO_DATABASE_URL") or None,
        turso_token=os.getenv("TURSO_AUTH_TOKEN") or None,
    )
    return (
        client,
        get_store_rev,
        is_script_mode,
        qp_autorun,
        qp_name,
        qp_wallet,
        qp_wallets,
        set_store_rev,
        store,
    )


@app.cell
def _():
    clear_cache_btn = mo.ui.run_button(label="🧹 Xóa Cache cục bộ", kind="warn", full_width=True)
    return (clear_cache_btn,)


@app.cell
def _(clear_cache_btn, get_store_rev, store):
    _ = get_store_rev()
    st_stats = store.stats()
    proto_lbl = "HTTP/2" if HAS_HTTP2 else "HTTP/1.1"
    mo.sidebar(
        [
            mo.md(f"## 🧬 Backtest v{CORE_VERSION}"),
            mo.md(
                f"💾 **{store.backend_label}** ({proto_lbl})\n\n"
                f"- Ví đã sync: **{st_stats['wallets_synced']:,}**\n"
                f"- Kèo: **{st_stats['positions']:,}**\n"
                f"- Activities: **{st_stats['activities']:,}**\n"
                f"- Snapshots: **{st_stats['snapshots']:,}**"
            ),
            clear_cache_btn,
        ]
    )
    return


@app.cell
def _(clear_cache_btn, set_store_rev, store):
    mo.stop(not clear_cache_btn.value)
    store.clear_cache()
    set_store_rev(lambda n: n + 1)
    mo.callout(mo.md("✅ Đã dọn sạch Cache cục bộ."), kind="success")
    return


@app.cell
def _(is_script_mode, qp_name, qp_wallet, qp_wallets):
    single_form = (
        mo.md(
            """
{wallet}

{custom_name}

{window_days} {force_refresh}
"""
        )
        .batch(
            wallet=mo.ui.text(
                value=qp_wallet or DEFAULT_WALLET,
                label="Địa chỉ ví (0x...) hoặc @username",
                full_width=True,
            ),
            custom_name=mo.ui.text(
                value=qp_name,
                placeholder="Bỏ trống = tự lấy profile",
                label="Tên file gợi nhớ (tùy chọn)",
                full_width=True,
            ),
            window_days=mo.ui.dropdown(
                options={
                    "Toàn bộ lịch sử": 0,
                    "180 ngày gần nhất": 180,
                    "90 ngày gần nhất": 90,
                    "30 ngày gần nhất": 30,
                },
                value="90 ngày gần nhất" if is_script_mode else "Toàn bộ lịch sử",
                label="Cửa sổ dữ liệu",
            ),
            force_refresh=mo.ui.checkbox(value=False, label="Tải mới (bỏ cache 1h)"),
        )
        .form(
            submit_button_label="⚡ TRÍCH XUẤT & KIỂM TOÁN 4 TRỤC",
            clear_on_submit=False,
        )
    )

    default_batch = "\n".join(parse_wallet_list(qp_wallets)) if qp_wallets else ""
    compare_form = (
        mo.md(
            """
{wallets_text}

{cmp_window_days}
"""
        )
        .batch(
            wallets_text=mo.ui.text_area(
                value=default_batch,
                rows=4,
                placeholder="0x1111...\n0x2222...\n0x3333...",
                label="Dán danh sách nhiều ví (mỗi dòng 1 địa chỉ 0x... hoặc @username)",
                full_width=True,
            ),
            cmp_window_days=mo.ui.dropdown(
                options={
                    "180 ngày gần nhất": 180,
                    "90 ngày gần nhất": 90,
                    "365 ngày gần nhất": 365,
                    "Toàn bộ lịch sử": 0,
                },
                value="180 ngày gần nhất",
                label="Cửa sổ so sánh",
            ),
        )
        .form(
            submit_button_label="⚖️ SO SÁNH CHÉO & PHÁT HIỆN VÍ TRÙNG KÈO",
            clear_on_submit=False,
        )
    )

    default_tab = "⚖️ So sánh Nhiều Ví (Batch Compare)" if qp_wallets else "🔬 Kiểm toán 1 Ví (Deep Audit)"
    control_tabs = mo.ui.tabs(
        {
            "🔬 Kiểm toán 1 Ví (Deep Audit)": single_form,
            "⚖️ So sánh Nhiều Ví (Batch Compare)": compare_form,
        },
        value=default_tab,
    )

    top_view = mo.vstack(
        [
            mo.md(f"# 🧬 Polymarket Backtest & Underwriting v{CORE_VERSION} (Marimo Native)"),
            mo.md(
                "Lõi toán học đồng nhất với Finder • Tự tính **4 trục kiểm định độc lập** "
                "(Time-Split 70/30 OOS, LOGO, Block Bootstrap 2,000×, Ma sát Slippage) • "
                "Đóng gói **Agent Dossier** chống Prompt Injection."
            ),
            control_tabs,
        ]
    )
    top_view
    return compare_form, default_batch, single_form


@app.cell
async def _(
    client,
    is_script_mode,
    qp_autorun,
    qp_wallet,
    set_store_rev,
    single_form,
    store,
):
    submitted = single_form.value
    should_run_single = is_script_mode or (submitted is not None) or bool(qp_wallet and qp_autorun)
    mo.stop(
        not should_run_single,
        mo.callout(
            mo.md("Nhập địa chỉ `0x...` (hoặc mở từ link `Audit ↗` bên Tab Finder) rồi bấm **⚡ TRÍCH XUẤT & KIỂM TOÁN 4 TRỤC**."),
            kind="info",
        ),
    )

    if submitted is not None:
        target_wallet = str(submitted["wallet"])
        target_window = int(submitted["window_days"])
        target_force = bool(submitted["force_refresh"])
    else:
        target_wallet = qp_wallet or DEFAULT_WALLET
        target_window = 90 if is_script_mode else 0
        target_force = False

    with mo.status.spinner(
        title="Đang đồng bộ Async HTTP/2 & chạy 4 trục kiểm định NumPy...",
        remove_on_exit=True,
    ):
        audit_pack = await run_wallet_audit(
            client=client,
            store=store,
            raw_input=target_wallet,
            window_days=target_window,
            bootstrap_iters=2000,
            slippage_bps_grid=(0, 50, 100, 200),
            force_refresh=target_force,
            resolve_name=True,
        )

    set_store_rev(lambda n: n + 1)
    audit_err_view = (
        mo.callout(mo.md(f"❌ {audit_pack['error']}"), kind="danger")
        if "error" in audit_pack
        else mo.md("")
    )
    audit_err_view
    return (audit_pack,)


@app.cell
def _(audit_pack):
    mo.stop("error" in audit_pack)
    ledger_df = audit_pack["ledger_df"]
    metrics = audit_pack["metrics"]
    receipt = audit_pack["data_receipt"]
    wallet_addr = audit_pack["wallet"]
    auto_name = audit_pack["profile_name"]

    if ledger_df.empty:
        summary_view = mo.callout(mo.md(f"Không có dữ liệu giao dịch cho ví `{wallet_addr}`."), kind="warn")
    else:
        s = metrics["summary"]
        src_lbl = (
            "⚡ Cache Hit (0 HTTP calls)"
            if receipt.get("cache_hit")
            else ("🔄 Delta Sync" if receipt.get("delta_synced") else "🌐 Full Async Sync")
        )
        warns = []
        if receipt.get("positions_truncated"):
            warns.append("⚠️ Positions bị cắt trần")
        if receipt.get("activity_truncated"):
            warns.append("⚠️ Activity bị cắt trần")
        if not receipt.get("sells_complete"):
            warns.append("⚠️ Lịch sử SELL chưa đầy đủ")

        warn_banner = mo.callout(mo.md(" | ".join(warns)), kind="warn") if warns else mo.md("")

        kpi_row = mo.hstack(
            [
                mo.stat(label="Clean Volume", value=f"${s['clean_volume_usd']:,.0f}", bordered=True),
                mo.stat(
                    label="Clean PnL",
                    value=f"${s['clean_pnl_usd']:+,.2f}",
                    caption=f"ROI {s['clean_roi_pct']:+.2f}%",
                    bordered=True,
                ),
                mo.stat(
                    label="Markets / Events",
                    value=f"{s['clean_markets']:,} / {s['clean_events']:,}",
                    caption=f"WR {s['clean_winrate_pct']:.1f}%",
                    bordered=True,
                ),
                mo.stat(
                    label="Event-Clustered Z",
                    value=f"{s['event_z']:.2f}",
                    caption=f"CondZ {s['cond_z']:.2f}",
                    bordered=True,
                ),
                mo.stat(
                    label="PnL exTop5",
                    value=f"${s['pnl_ex_top5_usd']:+,.0f}",
                    caption=f"Hedge {s['hedge_vol_pct']:.1f}%",
                    bordered=True,
                ),
                mo.stat(
                    label="Breakeven Slippage",
                    value=f"{metrics['breakeven_slippage_bps']:.0f} bps",
                    caption=f"Hold {s['med_hold_hours']}h",
                    bordered=True,
                ),
            ],
            widths="equal",
        )

        # Axis 1: Chronological 70/30 IS/OOS
        oos = metrics.get("oos_time_split")
        if oos:
            is_d, oos_d = oos["in_sample"], oos["out_of_sample"]
            oos_df = pd.DataFrame(
                [
                    {
                        "Giai đoạn": "In-Sample (70% đầu)",
                        "N": is_d["n"],
                        "Events": is_d["events"],
                        "WR%": is_d["wr_pct"],
                        "Vol ($)": is_d["volume_usd"],
                        "PnL ($)": is_d["pnl_usd"],
                        "ROI%": is_d["roi_pct"],
                        "EventZ": is_d["event_z"],
                    },
                    {
                        "Giai đoạn": "Out-of-Sample (30% cuối)",
                        "N": oos_d["n"],
                        "Events": oos_d["events"],
                        "WR%": oos_d["wr_pct"],
                        "Vol ($)": oos_d["volume_usd"],
                        "PnL ($)": oos_d["pnl_usd"],
                        "ROI%": oos_d["roi_pct"],
                        "EventZ": oos_d["event_z"],
                    },
                ]
            )
            oos_note = (
                f"*Đã loại {oos['missing_ts_rows_excluded']} lệnh thiếu timestamp khỏi phép chia OOS.*"
                if oos["missing_ts_rows_excluded"] > 0
                else ""
            )
            axis1_view = mo.vstack(
                [
                    mo.md("**1. Phân tách Thời gian 70/30 (IS vs OOS)**"),
                    mo.ui.table(oos_df, selection=None, pagination=False, show_search=False),
                    mo.md(oos_note),
                ]
            )
        else:
            axis1_view = mo.vstack(
                [
                    mo.md("**1. Phân tách Thời gian 70/30 (IS vs OOS)**"),
                    mo.callout(mo.md("Không đủ ≥10 lệnh có timestamp để chia IS/OOS."), kind="info"),
                ]
            )

        # Axis 2: LOGO
        logo_rows = []
        if metrics.get("logo_event"):
            le = metrics["logo_event"]
            logo_rows.append(
                {
                    "Trục LOGO": "Bỏ Top 1 Event",
                    "Bị loại": le["dropped_event_title"][:45],
                    "PnL bỏ ($)": le["dropped_pnl_usd"],
                    "PnL còn ($)": le["remaining_pnl_usd"],
                    "ROI còn (%)": le["remaining_roi_pct"],
                    "EventZ còn": le["remaining_event_z"],
                }
            )
        if metrics.get("logo_group"):
            lg = metrics["logo_group"]
            logo_rows.append(
                {
                    "Trục LOGO": "Bỏ Top 1 Nhóm/Giải",
                    "Bị loại": lg["dropped_group"],
                    "PnL bỏ ($)": lg["dropped_pnl_usd"],
                    "PnL còn ($)": lg["remaining_pnl_usd"],
                    "ROI còn (%)": lg["remaining_roi_pct"],
                    "EventZ còn": lg["remaining_event_z"],
                }
            )
        axis2_view = mo.vstack(
            [
                mo.md("**2. LOGO (Loại bỏ Event & Nhóm lãi lớn nhất)**"),
                mo.ui.table(pd.DataFrame(logo_rows), selection=None, pagination=False, show_search=False)
                if logo_rows
                else mo.callout(mo.md("Cần ≥2 events/nhóm để chạy LOGO."), kind="info"),
            ]
        )

        # Axis 3: Block Bootstrap
        bs = metrics.get("bootstrap")
        if bs:
            ci = bs["roi_ci95"]
            axis3_view = mo.vstack(
                [
                    mo.md(f"**3. Block Bootstrap theo Event ({bs['iters']:,}× trên {bs['n_event_blocks']} events)**"),
                    mo.hstack(
                        [
                            mo.stat(label="ROI 95% CI", value=f"[{ci[0]:+.1f}%, {ci[1]:+.1f}%]", bordered=True),
                            mo.stat(label="P(ROI > 0%)", value=f"{bs['p_roi_positive']*100:.1f}%", bordered=True),
                            mo.stat(label="P(ROI > 3%)", value=f"{bs['p_roi_gt_3pct']*100:.1f}%", bordered=True),
                        ],
                        widths="equal",
                    ),
                ]
            )
        else:
            axis3_view = mo.vstack(
                [
                    mo.md("**3. Block Bootstrap theo Event**"),
                    mo.callout(mo.md("Cần ≥3 events độc lập để chạy Block Bootstrap."), kind="info"),
                ]
            )

        # Axis 4: Slippage Grid
        sg = metrics.get("slippage_grid") or []
        sg_df = (
            pd.DataFrame(sg).rename(
                columns={
                    "slippage_bps": "Trượt giá (+bps)",
                    "pnl_usd": "PnL sau trượt ($)",
                    "roi_pct": "ROI sau trượt (%)",
                }
            )
            if sg
            else pd.DataFrame()
        )
        axis4_view = mo.vstack(
            [
                mo.md("**4. Ma sát phí & Trượt giá Taker / Copy-Lag**"),
                mo.ui.table(sg_df, selection=None, pagination=False, show_search=False)
                if not sg_df.empty
                else mo.md("N/A"),
            ]
        )

        safe_auto_name = sanitize_untrusted_text(auto_name, max_len=64)
        summary_view = mo.vstack(
            [
                mo.md(
                    f"Ví: `{wallet_addr}` • Profile: `{safe_auto_name}` • {src_lbl} (**{audit_pack['elapsed_sec']}s**) • "
                    f"Sells 100%: `{receipt.get('sells_complete')}` • Sync: `{receipt.get('synced_at_utc')}`"
                ),
                warn_banner,
                kpi_row,
                mo.md("### 🔬 Kiểm Định Độc Lập 4 Trục (Tính Chính Xác Bằng NumPy)"),
                mo.hstack([axis1_view, axis2_view], widths="equal"),
                mo.hstack([axis3_view, axis4_view], widths="equal"),
            ]
        )

    summary_view
    return


@app.cell
def _():
    ai_clean_cb = mo.ui.checkbox(value=True, label="CSV AI: Chỉ kèo Clean")
    ai_months_dd = mo.ui.dropdown(
        options={
            "2 tháng gần nhất": 2,
            "1 tháng gần nhất": 1,
            "3 tháng gần nhất": 3,
            "Toàn bộ lịch sử": 0,
        },
        value="2 tháng gần nhất",
        label="Phạm vi tháng (CSV AI)",
    )
    ai_min_cost_num = mo.ui.number(
        start=0,
        stop=1_000_000,
        step=100,
        value=0,
        label="Min vốn ví gốc ($)",
    )
    return ai_clean_cb, ai_min_cost_num, ai_months_dd


@app.cell
def _(
    ai_clean_cb,
    ai_min_cost_num,
    ai_months_dd,
    audit_pack,
    qp_name,
    single_form,
):
    mo.stop("error" in audit_pack or audit_pack["ledger_df"].empty)
    export_df = audit_pack["ledger_df"]
    export_metrics = audit_pack["metrics"]
    export_wallet = audit_pack["wallet"]
    export_profile = audit_pack["profile_name"]
    custom_name_val = (single_form.value or {}).get("custom_name", qp_name)

    final_label = (
        sanitize_filename_part(custom_name_val)
        or sanitize_filename_part(export_profile)
        or export_wallet[:10]
    )
    dossier = build_agent_dossier(audit_pack)
    dossier_json = json_dumps(dossier)
    dossier_md = build_agent_markdown(dossier)

    ai_df = build_ai_slim_df(
        export_df,
        clean_only=bool(ai_clean_cb.value),
        recent_months=int(ai_months_dd.value),
        min_whale_cost=float(ai_min_cost_num.value),
    )
    raw_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
    ai_bytes = ai_df.to_csv(index=False).encode("utf-8-sig")
    saved_pct = (1.0 - len(ai_bytes) / max(len(raw_bytes), 1)) * 100.0

    dossier_tabs = mo.ui.tabs(
        {
            "📋 Markdown Brief (Dán thẳng Gemini/Claude)": mo.md(f"````markdown\n{dossier_md}\n````"),
            "🤖 Typed JSON Dossier": mo.json(dossier),
            f"📊 Bảng Kèo Clean ({len(ai_df):,})": mo.ui.table(
                ai_df, selection=None, pagination=True, page_size=25, show_search=True
            )
            if not ai_df.empty
            else mo.md("Không có dòng nào sau bộ lọc."),
        }
    )

    dl_bar = mo.hstack(
        [
            mo.download(
                data=dossier_json.encode("utf-8"),
                filename=f"{final_label}_dossier.json",
                mimetype="application/json",
                label=f"🤖 TẢI AGENT DOSSIER ({final_label}_dossier.json)",
            ),
            mo.download(
                data=ai_bytes,
                filename=f"{final_label}_ai.csv",
                mimetype="text/csv",
                label=f"⚡ TẢI CSV SIÊU GỌN ({final_label}_ai.csv)",
                disabled=ai_df.empty,
            ),
            mo.download(
                data=raw_bytes,
                filename=f"{final_label}.csv",
                mimetype="text/csv",
                label=f"📦 TẢI CSV GỐC ĐẦY ĐỦ ({final_label}.csv)",
            ),
        ],
        widths="equal",
    )

    export_view = mo.vstack(
        [
            mo.md(
                f"### 🤖 Gói Agent Dossier & Xuất Dữ Liệu (~{int(len(dossier_json) / 3.5):,} tokens • "
                f"CSV AI gọn hơn **{saved_pct:.0f}%** • Nguồn vốn: `{export_metrics.get('cost_source_breakdown')}`)"
            ),
            mo.hstack([ai_clean_cb, ai_months_dd, ai_min_cost_num], widths=[1.2, 1.0, 1.0], align="end"),
            dl_bar,
            dossier_tabs,
        ]
    )
    export_view
    return


@app.cell
async def _(
    client,
    compare_form,
    default_batch,
    qp_autorun,
    qp_wallets,
    set_store_rev,
    store,
):
    cmp_sub = compare_form.value
    should_run_cmp = (cmp_sub is not None) or bool(qp_wallets and qp_autorun)
    mo.stop(not should_run_cmp)

    raw_batch = str(cmp_sub["wallets_text"]) if cmp_sub is not None else default_batch
    cmp_win_days = int(cmp_sub["cmp_window_days"]) if cmp_sub is not None else 180
    uniq_wallets = parse_wallet_list(raw_batch)
    if len(uniq_wallets) < 2:
        cmp_view = mo.callout(mo.md("Cần ít nhất 2 ví để so sánh chéo."), kind="warn")
    else:
        with mo.status.spinner(
            title=f"Đang kiểm toán song song {len(uniq_wallets)} ví...",
            remove_on_exit=True,
        ):
            batch_res = await asyncio.gather(
                *(
                    run_wallet_audit(
                        client=client,
                        store=store,
                        raw_input=w,
                        window_days=cmp_win_days,
                        bootstrap_iters=1000,
                        resolve_name=True,
                    )
                    for w in uniq_wallets
                )
            )
        set_store_rev(lambda n: n + 1)

        ledgers = {}
        summary_rows = []
        errs = []
        for r in batch_res:
            if "error" in r:
                errs.append(r["error"])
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

        if len(ledgers) < 2:
            cmp_view = mo.callout(
                mo.md("Không đủ 2 ví hợp lệ để so sánh. " + " | ".join(errs)),
                kind="warn",
            )
        else:
            cmp_data = compare_wallets(ledgers)
            cmp_payload = {"schema_version": "1.0", "summaries": summary_rows, "comparison": cmp_data}
            cmp_view = mo.vstack(
                [
                    mo.md("### ⚖️ Bảng So Sánh Hiệu Suất & Ma Trận Trùng Kèo"),
                    mo.ui.table(pd.DataFrame(summary_rows), selection=None, pagination=False),
                    mo.ui.table(pd.DataFrame(cmp_data["pairs"]), selection=None, pagination=False),
                    mo.accordion(
                        {
                            "🤖 JSON So Sánh cho Agent Phân Bổ Vốn": mo.vstack(
                                [
                                    mo.download(
                                        data=json_dumps(cmp_payload).encode("utf-8"),
                                        filename="wallet_comparison.json",
                                        mimetype="application/json",
                                        label="📥 Tải wallet_comparison.json",
                                    ),
                                    mo.json(cmp_payload),
                                ]
                            )
                        }
                    ),
                ]
            )

    cmp_view
    return


@app.cell
def test_backtest_helpers():
    from marimo._runtime.params import QueryParams

    qp_dict = extract_query_params(QueryParams({"wallet": "0xabc", "autorun": "1"}))
    assert qp_dict == {"wallet": "0xabc", "autorun": "1"}
    assert read_query_param({"wallet": ["0x123", "0x456"]}, "wallet") == "0x123"
    assert read_query_param(qp_dict, "autorun") == "1"
    assert parse_wallet_list("0x1, 0x2\n0x1; 0x3") == ["0x1", "0x2", "0x3"]
    assert "streamlit" not in sys.modules
    return


if __name__ == "__main__":
    app.run()
