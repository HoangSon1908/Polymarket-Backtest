"""Headless agent-first CLI for Polymarket Finder & Backtest (`python -m poly_core ...`)."""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import os
from pathlib import Path
import sys
from typing import Any

from .api import PolymarketClient, json_dumps
from .dossier import build_agent_dossier, build_agent_markdown
from .metrics import compare_wallets
from .pipeline import (
    CATEGORY_OPTIONS,
    PRESET_BY_ID,
    RANGE_OPTIONS,
    run_finder_scan,
    run_receipts_check,
    run_wallet_audit,
)
from .store import IntelStore

EXIT_OK = 0
EXIT_BAD_INPUT = 2
EXIT_UPSTREAM_ERROR = 3
EXIT_PARTIAL_DATA = 4

CLI_SCHEMA: dict[str, Any] = {
    "schema_version": "1.0",
    "package": "poly_core",
    "exit_codes": {
        "0": "success",
        "2": "invalid_input_or_wallet_not_found",
        "3": "upstream_api_or_network_error",
        "4": "success_with_truncated_or_partial_data",
    },
    "commands": {
        "scan": {
            "description": "Streaming 3-tier fail-fast leaderboard scanner with Event-Clustered Z & 4-pillar scoring.",
            "flags": [
                "--category",
                "--range",
                "--order-by",
                "--top",
                "--preset (strict|gem)",
                "--window-days",
                "--workers",
                "--merge-vol",
                "--format (json|ndjson)",
                "--quiet",
            ],
            "output_fields": ["meta", "candidates", "skipped_count"],
        },
        "audit": {
            "description": "Deep 4-axis underwriting audit (Time-Split 70/30 OOS, LOGO, Block Bootstrap, Taker Slippage).",
            "flags": [
                "wallets (1+ 0x addresses or @handles)",
                "--window-days",
                "--bootstrap",
                "--slippage-bps",
                "--parquet-dir",
                "--force-refresh",
                "--allow-partial",
                "--format (json|markdown)",
                "--quiet",
            ],
            "output_fields": [
                "schema_version",
                "wallet",
                "data_receipt",
                "core_stats",
                "stress_tests",
                "breakdowns",
                "untrusted_external_data",
            ],
        },
        "compare": {
            "description": "Pairwise event overlap (Jaccard), same-side agreement %, and event PnL correlation matrix.",
            "flags": ["wallets (2+ addresses)", "--window-days", "--format (json)", "--quiet"],
            "output_fields": ["wallets", "pairs", "summaries"],
        },
        "query": {
            "description": "Kernel-enforced read-only SELECT/WITH SQL over local SQLite WAL store.",
            "flags": ["sql", "--limit", "--format (json|csv)"],
        },
        "receipts": {
            "description": "Horizon Receipts: forward out-of-sample PnL check for previously saved 3/4+ snapshots.",
            "flags": ["--since-days", "--min-gates", "--min-age-hours", "--format (json)"],
        },
        "schema": {"description": "Emit this machine-readable CLI & output schema JSON."},
    },
    "env_vars": {
        "POLY_CACHE_DB": "Path to SQLite WAL cache file (default: poly_intel_cache.sqlite)",
        "TURSO_DATABASE_URL": "Optional Turso libsql:// or https:// URL for cross-container cloud cache",
        "TURSO_AUTH_TOKEN": "Optional Turso auth token",
    },
}


def _log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def _write_json(obj: Any) -> None:
    print(json_dumps(obj), flush=True)


async def _cmd_scan(args: argparse.Namespace) -> int:
    preset_cfg = dict(PRESET_BY_ID.get(args.preset, PRESET_BY_ID["gem"]))
    if args.window_days is not None:
        preset_cfg["window_days"] = int(args.window_days)

    cat_code = args.category.upper()
    valid_cats = set(CATEGORY_OPTIONS.values())
    if cat_code not in valid_cats:
        _log(f"Invalid category '{args.category}'. Valid: {sorted(valid_cats)}", quiet=False)
        return EXIT_BAD_INPUT

    rng_code = args.range
    valid_ranges = set(RANGE_OPTIONS.values())
    if rng_code not in valid_ranges:
        _log(f"Invalid range '{args.range}'. Valid: {sorted(valid_ranges)}", quiet=False)
        return EXIT_BAD_INPUT

    store = IntelStore(db_path=args.db)
    client = PolymarketClient(max_concurrency=args.workers)
    try:
        def _progress(pct: float, msg: str) -> None:
            _log(f"[{int(pct * 100):3d}%] {msg}", quiet=args.quiet)

        def _on_cand(rec: dict[str, Any]) -> None:
            if args.format == "ndjson":
                _write_json({"type": "candidate", "data": rec})

        res = await run_finder_scan(
            client=client,
            store=store,
            cat_code=cat_code,
            rng_code=rng_code,
            order_by=args.order_by.upper(),
            top_n=int(args.top),
            include_vol_merge=bool(args.merge_vol),
            cfg=preset_cfg,
            workers=int(args.workers),
            progress_cb=_progress,
            on_candidate=_on_cand if args.format == "ndjson" else None,
        )
        if "error" in res:
            _log(res["error"], quiet=False)
            return EXIT_UPSTREAM_ERROR

        summary_obj = {
            "schema_version": "1.0",
            "meta": res["meta"],
            "candidates_count": len(res["candidates"]),
            "skipped_count": len(res["skipped"]),
        }
        if args.format == "ndjson":
            _write_json({"type": "summary", "data": summary_obj})
        else:
            _write_json({**summary_obj, "candidates": res["candidates"]})
        return EXIT_OK
    finally:
        await client.aclose()
        store.close()


async def _cmd_audit(args: argparse.Namespace) -> int:
    try:
        slippage_grid = tuple(int(x.strip()) for x in args.slippage_bps.split(",") if x.strip())
    except ValueError:
        _log(f"Invalid --slippage-bps '{args.slippage_bps}': expected comma-separated integers.", quiet=False)
        return EXIT_BAD_INPUT
    if not slippage_grid:
        slippage_grid = (0, 50, 100, 200)

    store = IntelStore(db_path=args.db)
    client = PolymarketClient(max_concurrency=args.workers)
    try:
        _log(f"Auditing {len(args.wallets)} wallet(s)...", quiet=args.quiet)
        tasks = [
            run_wallet_audit(
                client=client,
                store=store,
                raw_input=w,
                window_days=int(args.window_days),
                bootstrap_iters=int(args.bootstrap),
                slippage_bps_grid=slippage_grid,
                force_refresh=bool(args.force_refresh),
                resolve_name=not bool(args.no_resolve_name),
            )
            for w in args.wallets
        ]
        results = await asyncio.gather(*tasks)

        dossiers: list[dict[str, Any]] = []
        any_truncated = False
        for w_in, res in zip(args.wallets, results):
            if "error" in res:
                _log(f"[{w_in}] {res['error']}", quiet=False)
                return int(res.get("exit_code", EXIT_BAD_INPUT))
            d = build_agent_dossier(res)
            rec = d.get("data_receipt") or {}
            if rec.get("positions_truncated") or rec.get("activity_truncated"):
                any_truncated = True

            if args.parquet_dir:
                out_dir = Path(args.parquet_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                ledger_df = res["ledger_df"]
                p_path = out_dir / f"{res['wallet']}_ledger.csv"
                try:
                    pq_path = out_dir / f"{res['wallet']}_ledger.parquet"
                    ledger_df.to_parquet(pq_path, index=False)
                    d["artifacts"] = {"ledger_parquet": str(pq_path)}
                except Exception:
                    ledger_df.to_csv(p_path, index=False)
                    d["artifacts"] = {"ledger_csv": str(p_path)}

            dossiers.append(d)

        if args.format == "markdown":
            print("\n\n---\n\n".join(build_agent_markdown(d) for d in dossiers), flush=True)
        else:
            _write_json(dossiers[0] if len(dossiers) == 1 else {"schema_version": "1.0", "audits": dossiers})

        if any_truncated and not args.allow_partial:
            return EXIT_PARTIAL_DATA
        return EXIT_OK
    finally:
        await client.aclose()
        store.close()


async def _cmd_compare(args: argparse.Namespace) -> int:
    if len(args.wallets) < 2:
        _log("compare requires at least 2 wallets.", quiet=False)
        return EXIT_BAD_INPUT
    store = IntelStore(db_path=args.db)
    client = PolymarketClient(max_concurrency=args.workers)
    try:
        tasks = [
            run_wallet_audit(
                client=client,
                store=store,
                raw_input=w,
                window_days=int(args.window_days),
                bootstrap_iters=500,
                resolve_name=True,
            )
            for w in args.wallets
        ]
        results = await asyncio.gather(*tasks)
        ledgers = {}
        summaries = {}
        for w_in, res in zip(args.wallets, results):
            if "error" in res:
                _log(f"[{w_in}] {res['error']}", quiet=False)
                return int(res.get("exit_code", EXIT_BAD_INPUT))
            w = res["wallet"]
            ledgers[w] = res["ledger_df"]
            summaries[w] = {
                "profile_name": res["profile_name"],
                **res["metrics"]["summary"],
                "breakeven_slippage_bps": res["metrics"]["breakeven_slippage_bps"],
            }
        cmp_res = compare_wallets(ledgers)
        _write_json({"schema_version": "1.0", **cmp_res, "summaries": summaries})
        return EXIT_OK
    finally:
        await client.aclose()
        store.close()


def _cmd_query(args: argparse.Namespace) -> int:
    store = IntelStore(db_path=args.db)
    try:
        rows = store.read_only_query(args.sql, limit=int(args.limit))
        if args.format == "csv":
            if rows:
                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
                print(buf.getvalue(), end="", flush=True)
        else:
            _write_json({"schema_version": "1.0", "row_count": len(rows), "rows": rows})
        return EXIT_OK
    except ValueError as exc:
        _log(f"SQL rejected: {exc}", quiet=False)
        return EXIT_BAD_INPUT
    except Exception as exc:
        _log(f"SQL error: {exc}", quiet=False)
        return EXIT_BAD_INPUT
    finally:
        store.close()


async def _cmd_receipts(args: argparse.Namespace) -> int:
    store = IntelStore(db_path=args.db)
    client = PolymarketClient(max_concurrency=args.workers)
    try:
        res = await run_receipts_check(
            client=client,
            store=store,
            since_days=int(args.since_days),
            min_gates=int(args.min_gates),
            min_age_hours=float(args.min_age_hours),
        )
        _write_json({"schema_version": "1.0", **res})
        return EXIT_OK
    finally:
        await client.aclose()
        store.close()


def build_parser() -> argparse.ArgumentParser:
    # Shared options accepted both BEFORE and AFTER any subcommand (agent-friendly!)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=argparse.SUPPRESS, help="Path to SQLite WAL cache DB.")
    common.add_argument("--workers", type=int, default=argparse.SUPPRESS, help="Max concurrent async requests.")
    common.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS, help="Suppress stderr progress logs.")

    p = argparse.ArgumentParser(
        prog="python -m poly_core",
        description="Polymarket Finder & Backtest Agent CLI (zero Streamlit dependency).",
    )
    p.add_argument("--db", default=os.getenv("POLY_CACHE_DB"), help="Path to SQLite WAL cache DB.")
    p.add_argument("--workers", type=int, default=24, help="Max concurrent async requests.")
    p.add_argument("--quiet", action="store_true", help="Suppress stderr progress logs.")

    sub = p.add_subparsers(dest="command", required=True)

    sp_scan = sub.add_parser("scan", parents=[common], help="Run 3-tier streaming wallet Finder.")
    sp_scan.add_argument("--category", default="WEATHER")
    sp_scan.add_argument("--range", default="CROSS_MA")
    sp_scan.add_argument("--order-by", default="PNL", choices=["PNL", "VOL", "pnl", "vol"])
    sp_scan.add_argument("--top", type=int, default=200)
    sp_scan.add_argument("--preset", default="gem", choices=["strict", "gem"])
    sp_scan.add_argument("--window-days", type=int, default=None)
    sp_scan.add_argument("--merge-vol", action="store_true")
    sp_scan.add_argument("--format", default="json", choices=["json", "ndjson"])

    sp_audit = sub.add_parser("audit", parents=[common], help="Run 4-axis quantitative underwriting audit on 1+ wallets.")
    sp_audit.add_argument("wallets", nargs="+", help="0x wallet address(es) or @handle(s).")
    sp_audit.add_argument("--window-days", type=int, default=0, help="0 = full history, >0 = rolling days.")
    sp_audit.add_argument("--bootstrap", type=int, default=2000)
    sp_audit.add_argument("--slippage-bps", default="0,50,100,200")
    sp_audit.add_argument("--parquet-dir", default=None)
    sp_audit.add_argument("--force-refresh", action="store_true")
    sp_audit.add_argument("--no-resolve-name", action="store_true")
    sp_audit.add_argument("--allow-partial", action="store_true")
    sp_audit.add_argument("--format", default="json", choices=["json", "markdown"])

    sp_cmp = sub.add_parser("compare", parents=[common], help="Compare 2+ wallets for event overlap & PnL correlation.")
    sp_cmp.add_argument("wallets", nargs="+")
    sp_cmp.add_argument("--window-days", type=int, default=180)
    sp_cmp.add_argument("--format", default="json", choices=["json"])

    sp_q = sub.add_parser("query", parents=[common], help="Run read-only SELECT SQL against local SQLite WAL store.")
    sp_q.add_argument("sql")
    sp_q.add_argument("--limit", type=int, default=500)
    sp_q.add_argument("--format", default="json", choices=["json", "csv"])

    sp_rec = sub.add_parser("receipts", parents=[common], help="Verify forward OOS performance of saved 3/4+ snapshots.")
    sp_rec.add_argument("--since-days", type=int, default=30)
    sp_rec.add_argument("--min-gates", type=int, default=3)
    sp_rec.add_argument("--min-age-hours", type=float, default=12.0)
    sp_rec.add_argument("--format", default="json", choices=["json"])

    sub.add_parser("schema", parents=[common], help="Output machine-readable JSON schema for agent discovery.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "schema":
        _write_json(CLI_SCHEMA)
        return EXIT_OK
    if args.command == "query":
        return _cmd_query(args)
    if args.command == "scan":
        return asyncio.run(_cmd_scan(args))
    if args.command == "audit":
        return asyncio.run(_cmd_audit(args))
    if args.command == "compare":
        return asyncio.run(_cmd_compare(args))
    if args.command == "receipts":
        return asyncio.run(_cmd_receipts(args))
    return EXIT_BAD_INPUT


if __name__ == "__main__":
    raise SystemExit(main())
