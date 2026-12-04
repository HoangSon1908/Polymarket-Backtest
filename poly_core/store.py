"""Persistent SQLite WAL store + optional pure-HTTP Turso Hrana v2 cloud mirror."""

from __future__ import annotations

import base64
import hashlib
import os
import re
import sqlite3
import threading
import time
from typing import Any
import zlib

import httpx

from .api import json_dumps, json_dumps_bytes, json_loads, sf, to_epoch

DEFAULT_DB_PATH = "poly_intel_cache.sqlite"
DEFAULT_TTL_SEC = 12 * 3600

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|PRAGMA|ATTACH|DETACH|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)


class TursoHttpMirror:
    """Optional pure-HTTP Turso Hrana v2 mirror for cross-tab Streamlit Cloud sharing."""

    def __init__(self, database_url: str, auth_token: str, timeout_sec: float = 4.0) -> None:
        url = database_url.strip()
        if url.startswith("libsql://"):
            url = "https://" + url[len("libsql://") :]
        self.pipeline_url = url.rstrip("/") + "/v2/pipeline"
        self.headers = {
            "Authorization": f"Bearer {auth_token.strip()}",
            "Content-Type": "application/json",
        }
        self.timeout_sec = timeout_sec
        self._ready = False
        self._init_remote()

    def _exec(self, statements: list[tuple[str, list[Any]]]) -> list[dict[str, Any]] | None:
        reqs: list[dict[str, Any]] = []
        for sql, args in statements:
            hrana_args = []
            for a in args:
                if a is None:
                    hrana_args.append({"type": "null"})
                elif isinstance(a, bool):
                    hrana_args.append({"type": "integer", "value": "1" if a else "0"})
                elif isinstance(a, int):
                    hrana_args.append({"type": "integer", "value": str(a)})
                elif isinstance(a, float):
                    hrana_args.append({"type": "float", "value": a})
                elif isinstance(a, (bytes, bytearray)):
                    hrana_args.append({"type": "blob", "base64": base64.b64encode(bytes(a)).decode("ascii")})
                else:
                    hrana_args.append({"type": "text", "value": str(a)})
            reqs.append({"type": "execute", "stmt": {"sql": sql, "args": hrana_args}})
        reqs.append({"type": "close"})

        try:
            with httpx.Client(timeout=self.timeout_sec) as c:
                r = c.post(self.pipeline_url, headers=self.headers, content=json_dumps_bytes({"requests": reqs}))
                if r.status_code != 200:
                    return None
                data = json_loads(r.content)
                return data.get("results") or []
        except Exception:
            return None

    def _init_remote(self) -> None:
        res = self._exec(
            [
                (
                    """
                    CREATE TABLE IF NOT EXISTS kv_cache (
                        cache_key TEXT PRIMARY KEY,
                        updated_at REAL NOT NULL,
                        payload_b64 TEXT NOT NULL
                    )
                    """,
                    [],
                ),
                (
                    """
                    CREATE TABLE IF NOT EXISTS underwriting_snapshots (
                        snapshot_id TEXT PRIMARY KEY,
                        wallet TEXT NOT NULL,
                        scanned_at REAL NOT NULL,
                        source TEXT NOT NULL,
                        preset TEXT NOT NULL,
                        gates_passed INTEGER NOT NULL,
                        net_pnl REAL NOT NULL,
                        roi_pct REAL NOT NULL,
                        event_z REAL NOT NULL,
                        deflated_z REAL NOT NULL,
                        verdict TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    [],
                ),
            ]
        )
        self._ready = res is not None

    @property
    def active(self) -> bool:
        return self._ready

    def get_kv_many(self, keys: list[str], ttl_sec: int) -> dict[str, Any]:
        if not self._ready or not keys:
            return {}
        now = time.time()
        out: dict[str, Any] = {}
        chunk_size = 80
        for i in range(0, len(keys), chunk_size):
            chunk = keys[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            res = self._exec(
                [
                    (
                        f"SELECT cache_key, updated_at, payload_b64 FROM kv_cache WHERE cache_key IN ({placeholders})",
                        chunk,
                    )
                ]
            )
            if not res:
                continue
            stmt_res = res[0].get("response", {}).get("result", {})
            for row in stmt_res.get("rows", []):
                try:
                    k = row[0]["value"]
                    upd = float(row[1]["value"])
                    b64 = row[2]["value"]
                    if now - upd <= ttl_sec:
                        out[k] = json_loads(zlib.decompress(base64.b64decode(b64)))
                except Exception:
                    continue
        return out

    def set_kv_many(self, items: list[tuple[str, bytes]], now: float) -> None:
        if not self._ready or not items:
            return
        stmts = [
            (
                "INSERT OR REPLACE INTO kv_cache (cache_key, updated_at, payload_b64) VALUES (?, ?, ?)",
                [k, now, base64.b64encode(blob).decode("ascii")],
            )
            for k, blob in items
        ]
        self._exec(stmts)

    def save_snapshot(self, snap: dict[str, Any]) -> None:
        if not self._ready:
            return
        self._exec(
            [
                (
                    """
                    INSERT OR REPLACE INTO underwriting_snapshots
                    (snapshot_id, wallet, scanned_at, source, preset, gates_passed,
                     net_pnl, roi_pct, event_z, deflated_z, verdict, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        snap["snapshot_id"],
                        snap["wallet"],
                        snap["scanned_at"],
                        snap["source"],
                        snap["preset"],
                        snap["gates_passed"],
                        snap["net_pnl"],
                        snap["roi_pct"],
                        snap["event_z"],
                        snap["deflated_z"],
                        snap["verdict"],
                        snap["payload_json"],
                    ],
                )
            ]
        )

    def get_snapshots(
        self, since_days: int = 30, min_gates: int = 3, source: str | None = None
    ) -> list[dict[str, Any]]:
        if not self._ready:
            return []
        cutoff = time.time() - max(1, since_days) * 86400.0
        sql = (
            "SELECT snapshot_id, wallet, scanned_at, source, preset, gates_passed, "
            "net_pnl, roi_pct, event_z, deflated_z, verdict, payload_json "
            "FROM underwriting_snapshots WHERE scanned_at >= ? AND gates_passed >= ?"
        )
        args: list[Any] = [cutoff, int(min_gates)]
        if source:
            sql += " AND source = ?"
            args.append(source)
        sql += " ORDER BY scanned_at DESC"
        res = self._exec([(sql, args)])
        if not res:
            return []
        cols = (
            "snapshot_id", "wallet", "scanned_at", "source", "preset", "gates_passed",
            "net_pnl", "roi_pct", "event_z", "deflated_z", "verdict", "payload_json",
        )
        out: list[dict[str, Any]] = []
        stmt_res = res[0].get("response", {}).get("result", {})
        for row in stmt_res.get("rows", []):
            try:
                rec = {c: row[i].get("value") for i, c in enumerate(cols)}
                rec["scanned_at"] = float(rec["scanned_at"])
                rec["gates_passed"] = int(rec["gates_passed"])
                for fk in ("net_pnl", "roi_pct", "event_z", "deflated_z"):
                    rec[fk] = float(rec[fk])
                out.append(rec)
            except Exception:
                continue
        return out


def _pos_dedup_key(row: dict[str, Any]) -> str:
    status = str(row.get("status") or row.get("_queried_status") or "CLOSED").upper()
    tid = str(row.get("token_id") or row.get("asset") or row.get("asset_id") or "").strip()
    if tid:
        return f"{tid}|{status}"
    cid = str(row.get("condition_id") or "").strip()
    out = str(row.get("outcome") or "").strip().lower()
    return f"{cid}|{out}|{status}"


def _act_dedup_key(row: dict[str, Any]) -> str:
    tx = str(row.get("transaction_hash") or row.get("tx_hash") or "").strip().lower()
    ts = str(row.get("timestamp") or row.get("created_at") or "")
    tid = str(row.get("token_id") or row.get("asset") or row.get("asset_id") or "").strip()
    cid = str(row.get("condition_id") or "").strip()
    at = str(row.get("type") or row.get("activity_type") or "").upper()
    sd = str(row.get("side") or "").upper()
    sz = str(row.get("size") or "")
    usdc = str(row.get("usdc_size") or row.get("amount") or "")
    raw_sig = f"{tx}|{ts}|{tid}|{cid}|{at}|{sd}|{sz}|{usdc}"
    return hashlib.sha1(raw_sig.encode("utf-8")).hexdigest()


class IntelStore:
    """Single-connection WAL SQLite store with watermark sync & optional Turso cloud mirror."""

    def __init__(
        self,
        db_path: str | None = None,
        ttl_sec: int = DEFAULT_TTL_SEC,
        turso_url: str | None = None,
        turso_token: str | None = None,
    ) -> None:
        self.db_path = db_path or os.getenv("POLY_CACHE_DB", DEFAULT_DB_PATH)
        self.ttl_sec = ttl_sec
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

        t_url = turso_url or os.getenv("TURSO_DATABASE_URL", "")
        t_tok = turso_token or os.getenv("TURSO_AUTH_TOKEN", "")
        self.turso: TursoHttpMirror | None = None
        if t_url and t_tok:
            mirror = TursoHttpMirror(t_url, t_tok)
            if mirror.active:
                self.turso = mirror

    @property
    def backend_label(self) -> str:
        return "Turso Cloud + SQLite WAL" if self.turso and self.turso.active else "SQLite WAL"

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=15000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kv_cache (
                    cache_key TEXT PRIMARY KEY,
                    updated_at REAL NOT NULL,
                    payload BLOB NOT NULL
                );

                CREATE TABLE IF NOT EXISTS positions (
                    wallet TEXT NOT NULL,
                    dedup_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    condition_id TEXT,
                    token_id TEXT,
                    event_id TEXT,
                    event_slug TEXT,
                    event_title TEXT,
                    title TEXT,
                    outcome TEXT,
                    avg_price REAL,
                    total_size REAL,
                    current_size REAL,
                    entry_cost_usdc REAL,
                    total_cost_usdc REAL,
                    entry_fees_usdc REAL,
                    current_value REAL,
                    realized_pnl REAL,
                    unrealized_pnl REAL,
                    total_pnl REAL,
                    first_entry_at REAL,
                    last_event_at REAL,
                    raw_json TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (wallet, dedup_key)
                );
                CREATE INDEX IF NOT EXISTS idx_pos_wallet_status ON positions(wallet, status);
                CREATE INDEX IF NOT EXISTS idx_pos_wallet_last ON positions(wallet, last_event_at);

                CREATE TABLE IF NOT EXISTS activities (
                    wallet TEXT NOT NULL,
                    act_key TEXT NOT NULL,
                    timestamp REAL,
                    act_type TEXT,
                    side TEXT,
                    condition_id TEXT,
                    token_id TEXT,
                    price REAL,
                    size REAL,
                    usdc_size REAL,
                    raw_json TEXT NOT NULL,
                    PRIMARY KEY (wallet, act_key)
                );
                CREATE INDEX IF NOT EXISTS idx_act_wallet_ts ON activities(wallet, timestamp);
                CREATE INDEX IF NOT EXISTS idx_act_wallet_type ON activities(wallet, act_type, side);

                CREATE TABLE IF NOT EXISTS sync_meta (
                    wallet TEXT PRIMARY KEY,
                    profile_name TEXT,
                    last_pos_sync_at REAL,
                    closed_watermark_ts REAL,
                    act_watermark_ts REAL,
                    sells_complete INTEGER DEFAULT 0,
                    positions_truncated INTEGER DEFAULT 0,
                    activity_truncated INTEGER DEFAULT 0,
                    window_days INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS underwriting_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    wallet TEXT NOT NULL,
                    scanned_at REAL NOT NULL,
                    source TEXT NOT NULL,
                    preset TEXT NOT NULL,
                    gates_passed INTEGER NOT NULL,
                    net_pnl REAL NOT NULL,
                    roi_pct REAL NOT NULL,
                    event_z REAL NOT NULL,
                    deflated_z REAL NOT NULL,
                    verdict TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_snap_wallet_ts ON underwriting_snapshots(wallet, scanned_at);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # -------- KV Cache (Batched Reads, Incremental Writes) --------
    def get_kv(self, key: str, ttl_sec: int | None = None) -> Any | None:
        res = self.get_kv_many([key], ttl_sec=ttl_sec)
        return res.get(key)

    def get_kv_many(self, keys: list[str], ttl_sec: int | None = None) -> dict[str, Any]:
        if not keys:
            return {}
        ttl = self.ttl_sec if ttl_sec is None else ttl_sec
        now = time.time()
        found: dict[str, Any] = {}
        uniq = list(dict.fromkeys(keys))

        with self._lock:
            chunk_size = 400
            for i in range(0, len(uniq), chunk_size):
                chunk = uniq[i : i + chunk_size]
                ph = ",".join("?" for _ in chunk)
                cur = self._conn.execute(
                    f"SELECT cache_key, updated_at, payload FROM kv_cache WHERE cache_key IN ({ph})",
                    chunk,
                )
                for row in cur.fetchall():
                    if now - float(row["updated_at"]) <= ttl:
                        try:
                            found[row["cache_key"]] = json_loads(zlib.decompress(row["payload"]))
                        except Exception:
                            continue

        missing = [k for k in uniq if k not in found]
        if missing and self.turso and self.turso.active:
            remote = self.turso.get_kv_many(missing, ttl)
            if remote:
                found.update(remote)
                self.set_kv_many(list(remote.items()), mirror_remote=False)

        return found

    def set_kv_many(self, items: list[tuple[str, Any]], mirror_remote: bool = True) -> None:
        if not items:
            return
        now = time.time()
        compressed: list[tuple[str, bytes]] = [
            (k, zlib.compress(json_dumps_bytes(v), level=4)) for k, v in items
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO kv_cache (cache_key, updated_at, payload) VALUES (?, ?, ?)",
                [(k, now, blob) for k, blob in compressed],
            )
            self._conn.commit()
        if mirror_remote and self.turso and self.turso.active:
            self.turso.set_kv_many(compressed, now)

    # -------- Normalized Positions & Activities Store --------
    def upsert_positions(self, wallet: str, raw_positions: list[dict[str, Any]], replace_open: bool = False) -> None:
        w = wallet.strip().lower()
        now = time.time()
        rows_to_write = []
        for p in raw_positions:
            status = str(p.get("status") or p.get("_queried_status") or "CLOSED").upper()
            dk = _pos_dedup_key(p)
            realized = sf(p.get("realized_pnl"))
            unrealized = sf(p.get("unrealized_pnl"))
            rows_to_write.append(
                (
                    w,
                    dk,
                    status,
                    str(p.get("condition_id") or "").strip(),
                    str(p.get("token_id") or p.get("asset") or p.get("asset_id") or "").strip(),
                    str(p.get("event_id") or "").strip(),
                    str(p.get("event_slug") or "").strip(),
                    str(p.get("event_title") or "").strip(),
                    str(p.get("title") or p.get("question") or "").strip(),
                    str(p.get("outcome") or "").strip(),
                    sf(p.get("avg_price")),
                    sf(p.get("total_size")),
                    sf(p.get("current_size")),
                    sf(p.get("entry_cost_usdc")),
                    sf(p.get("total_cost_usdc")),
                    sf(p.get("entry_fees_usdc")),
                    sf(p.get("current_value")),
                    realized,
                    unrealized,
                    realized + unrealized,
                    to_epoch(p.get("first_entry_at") or p.get("created_at")),
                    to_epoch(p.get("last_event_at") or p.get("updated_at") or p.get("timestamp")),
                    json_dumps(p),
                    now,
                )
            )

        with self._lock:
            if replace_open:
                self._conn.execute("DELETE FROM positions WHERE wallet = ? AND status = 'OPEN'", (w,))
            if rows_to_write:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO positions (
                        wallet, dedup_key, status, condition_id, token_id,
                        event_id, event_slug, event_title, title, outcome,
                        avg_price, total_size, current_size, entry_cost_usdc,
                        total_cost_usdc, entry_fees_usdc, current_value,
                        realized_pnl, unrealized_pnl, total_pnl,
                        first_entry_at, last_event_at, raw_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_write,
                )
            self._conn.commit()

    def get_positions(self, wallet: str) -> list[dict[str, Any]]:
        w = wallet.strip().lower()
        with self._lock:
            cur = self._conn.execute("SELECT raw_json FROM positions WHERE wallet = ?", (w,))
            out = []
            for r in cur.fetchall():
                try:
                    out.append(json_loads(r["raw_json"]))
                except Exception:
                    continue
            return out

    def upsert_activities(self, wallet: str, raw_activities: list[dict[str, Any]]) -> None:
        if not raw_activities:
            return
        w = wallet.strip().lower()
        rows_to_write = []
        for a in raw_activities:
            ak = _act_dedup_key(a)
            price = sf(a.get("price"))
            size = sf(a.get("size"))
            usdc = sf(a.get("usdc_size") or a.get("amount_usdc") or a.get("amount"))
            if usdc <= 0:
                usdc = price * size
            rows_to_write.append(
                (
                    w,
                    ak,
                    to_epoch(a.get("timestamp") or a.get("created_at")),
                    str(a.get("type") or a.get("activity_type") or "TRADE").upper(),
                    str(a.get("side") or "").upper(),
                    str(a.get("condition_id") or "").strip(),
                    str(a.get("token_id") or a.get("asset") or a.get("asset_id") or "").strip(),
                    price,
                    size,
                    usdc,
                    json_dumps(a),
                )
            )
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO activities (
                    wallet, act_key, timestamp, act_type, side,
                    condition_id, token_id, price, size, usdc_size, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_write,
            )
            self._conn.commit()

    def get_activities(self, wallet: str) -> list[dict[str, Any]]:
        w = wallet.strip().lower()
        with self._lock:
            cur = self._conn.execute("SELECT raw_json FROM activities WHERE wallet = ?", (w,))
            out = []
            for r in cur.fetchall():
                try:
                    out.append(json_loads(r["raw_json"]))
                except Exception:
                    continue
            return out

    def get_sync_meta(self, wallet: str) -> dict[str, Any] | None:
        w = wallet.strip().lower()
        with self._lock:
            row = self._conn.execute("SELECT * FROM sync_meta WHERE wallet = ?", (w,)).fetchone()
            return dict(row) if row else None

    def upsert_sync_meta(self, wallet: str, meta: dict[str, Any]) -> None:
        w = wallet.strip().lower()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO sync_meta (
                    wallet, profile_name, last_pos_sync_at, closed_watermark_ts,
                    act_watermark_ts, sells_complete, positions_truncated,
                    activity_truncated, window_days
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    w,
                    str(meta.get("profile_name") or ""),
                    float(meta.get("last_pos_sync_at") or time.time()),
                    meta.get("closed_watermark_ts"),
                    meta.get("act_watermark_ts"),
                    int(bool(meta.get("sells_complete", False))),
                    int(bool(meta.get("positions_truncated", False))),
                    int(bool(meta.get("activity_truncated", False))),
                    int(meta.get("window_days", 0)),
                ),
            )
            self._conn.commit()

    # -------- Underwriting Snapshots (Horizon Receipts) --------
    def save_snapshot(
        self,
        wallet: str,
        source: str,
        preset: str,
        gates_passed: int,
        net_pnl: float,
        roi_pct: float,
        event_z: float,
        deflated_z: float,
        verdict: str,
        payload: dict[str, Any],
    ) -> str:
        w = wallet.strip().lower()
        now = time.time()
        day_bucket = int(now // 86400)
        snap_id = f"{source}:{w}:{day_bucket}"
        snap = {
            "snapshot_id": snap_id,
            "wallet": w,
            "scanned_at": now,
            "source": source,
            "preset": preset,
            "gates_passed": int(gates_passed),
            "net_pnl": float(net_pnl),
            "roi_pct": float(roi_pct),
            "event_z": float(event_z),
            "deflated_z": float(deflated_z),
            "verdict": str(verdict),
            "payload_json": json_dumps(payload),
        }
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO underwriting_snapshots (
                    snapshot_id, wallet, scanned_at, source, preset, gates_passed,
                    net_pnl, roi_pct, event_z, deflated_z, verdict, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap["snapshot_id"],
                    snap["wallet"],
                    snap["scanned_at"],
                    snap["source"],
                    snap["preset"],
                    snap["gates_passed"],
                    snap["net_pnl"],
                    snap["roi_pct"],
                    snap["event_z"],
                    snap["deflated_z"],
                    snap["verdict"],
                    snap["payload_json"],
                ),
            )
            self._conn.commit()
        if self.turso and self.turso.active:
            self.turso.save_snapshot(snap)
        return snap_id

    def get_snapshots(
        self, since_days: int = 30, min_gates: int = 3, source: str | None = None
    ) -> list[dict[str, Any]]:
        cutoff = time.time() - max(1, since_days) * 86400.0
        sql = "SELECT * FROM underwriting_snapshots WHERE scanned_at >= ? AND gates_passed >= ?"
        params: list[Any] = [cutoff, int(min_gates)]
        if source:
            sql += " AND source = ?"
            params.append(source)
        sql += " ORDER BY scanned_at DESC"
        with self._lock:
            cur = self._conn.execute(sql, params)
            local_rows = [dict(r) for r in cur.fetchall()]
        if self.turso and self.turso.active:
            by_id = {r["snapshot_id"]: r for r in local_rows}
            for r in self.turso.get_snapshots(since_days=since_days, min_gates=min_gates, source=source):
                by_id.setdefault(r["snapshot_id"], r)
            return sorted(by_id.values(), key=lambda x: float(x["scanned_at"]), reverse=True)
        return local_rows

    # -------- Read-Only Agent SQL Query --------
    def read_only_query(self, sql: str, limit: int = 500) -> list[dict[str, Any]]:
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned:
            raise ValueError("Empty SQL query.")
        if ";" in cleaned:
            raise ValueError("Multiple SQL statements are not allowed.")
        upper = cleaned.upper()
        if not (upper.startswith("SELECT ") or upper.startswith("WITH ")):
            raise ValueError("Only read-only SELECT / WITH queries are permitted.")
        if _FORBIDDEN_SQL_RE.search(cleaned):
            raise ValueError("Mutating or administrative SQL keywords are forbidden.")

        # Kernel-level read-only SQLite connection
        ro_conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=10.0)
        ro_conn.row_factory = sqlite3.Row
        try:
            cur = ro_conn.execute(cleaned)
            rows = cur.fetchmany(max(1, min(int(limit), 5000)))
            return [dict(r) for r in rows]
        finally:
            ro_conn.close()

    def stats(self) -> dict[str, int]:
        with self._lock:
            kv_cnt = int(self._conn.execute("SELECT COUNT(*) FROM kv_cache").fetchone()[0])
            pos_cnt = int(self._conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0])
            act_cnt = int(self._conn.execute("SELECT COUNT(*) FROM activities").fetchone()[0])
            wallet_cnt = int(self._conn.execute("SELECT COUNT(*) FROM sync_meta").fetchone()[0])
            snap_cnt = int(self._conn.execute("SELECT COUNT(*) FROM underwriting_snapshots").fetchone()[0])
        return {
            "kv_entries": kv_cnt,
            "wallets_synced": wallet_cnt,
            "positions": pos_cnt,
            "activities": act_cnt,
            "snapshots": snap_cnt,
        }

    def clear_cache(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                DELETE FROM kv_cache;
                DELETE FROM positions;
                DELETE FROM activities;
                DELETE FROM sync_meta;
                """
            )
            self._conn.commit()
            self._conn.execute("VACUUM")
