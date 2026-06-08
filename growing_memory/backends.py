"""Storage backend. sqlite + JSON embeddings + in-process cosine search.

Deliberately zero-dependency (stdlib only) so the repo *just runs* when forked.
For large scale, swap `SqliteStore` for a vector DB (pgvector, sqlite-vec,
Qdrant…) — it only needs add() / all() / count(). Cosine over a few thousand
checkpoints in Python is fine; past ~50k, move to a real ANN index.
"""
from __future__ import annotations

import json
import sqlite3
import threading


class SqliteStore:
    def __init__(self, path: str = "memory.db"):
        self.path = path
        self._local = threading.local()
        with self._conn() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    namespace TEXT NOT NULL,
                    text TEXT NOT NULL,
                    raw TEXT,
                    embedding TEXT NOT NULL,   -- JSON float array
                    n INTEGER,
                    ts REAL,
                    meta TEXT
                )"""
            )
            c.execute("CREATE INDEX IF NOT EXISTS idx_ns ON checkpoints(namespace)")

    def _conn(self):
        # one connection per thread (FastAPI/threaded servers are safe)
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def add(self, namespace, text, raw, embedding, n, ts, meta) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO checkpoints(namespace,text,raw,embedding,n,ts,meta) "
                "VALUES (?,?,?,?,?,?,?)",
                (namespace, text, raw, json.dumps(embedding), n, ts, json.dumps(meta)),
            )
            return cur.lastrowid

    def all(self, namespace):
        with self._conn() as c:
            rows = c.execute(
                "SELECT id,text,raw,embedding,n,ts,meta FROM checkpoints WHERE namespace=?",
                (namespace,),
            ).fetchall()
        for r in rows:
            yield {
                "id": r["id"], "text": r["text"], "raw": r["raw"],
                "embedding": json.loads(r["embedding"]), "n": r["n"],
                "ts": r["ts"], "meta": json.loads(r["meta"] or "{}"),
            }

    def count(self, namespace) -> int:
        with self._conn() as c:
            return c.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE namespace=?", (namespace,)
            ).fetchone()[0]
