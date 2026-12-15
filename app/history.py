import json
import sqlite3
import threading
from datetime import datetime

import config

DB_PATH = config.PROJECT_ROOT / "data" / "history.db"
_lock = threading.Lock()


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init():
    with _lock, _connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            source TEXT NOT NULL,
            label TEXT,
            inputs TEXT NOT NULL,
            decision TEXT NOT NULL,
            lean TEXT NOT NULL,
            probability REAL NOT NULL,
            raw_score REAL NOT NULL,
            warnings INTEGER NOT NULL,
            limits_broken INTEGER NOT NULL,
            top_factor TEXT)""")


def add(inputs, result, limits_broken, source="form", label=None):
    top = result["factors"][0] if result.get("factors") else None
    row = (datetime.now().isoformat(timespec="seconds"), source, (label or "")[:80] or None, json.dumps(inputs),
           result["decision"], result["lean"], result["probability_potable"], result["raw_score"],
           len(result.get("warnings", [])), int(limits_broken),
           f"{top['label']} → {top['direction']}" if top else None)
    with _lock, _connect() as conn:
        cur = conn.execute("""INSERT INTO checks (created_at, source, label, inputs, decision, lean, probability,
                              raw_score, warnings, limits_broken, top_factor) VALUES (?,?,?,?,?,?,?,?,?,?,?)""", row)
        return cur.lastrowid


def _as_dict(r):
    d = dict(r)
    d["inputs"] = json.loads(d["inputs"])
    return d


def recent(limit=500):
    with _lock, _connect() as conn:
        rows = conn.execute("SELECT * FROM checks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [_as_dict(r) for r in rows]


def summary():
    with _lock, _connect() as conn:
        counts = {r["decision"]: r["n"] for r in conn.execute("SELECT decision, COUNT(*) AS n FROM checks GROUP BY decision")}
        total = conn.execute("SELECT COUNT(*), AVG(probability), MIN(created_at), MAX(created_at) FROM checks").fetchone()
        per_day = [dict(r) for r in conn.execute(
            "SELECT substr(created_at, 1, 10) AS day, decision, COUNT(*) AS n FROM checks GROUP BY day, decision ORDER BY day")]
    return {"total": total[0], "average_probability": total[1], "first": total[2], "last": total[3],
            "counts": {k: counts.get(k, 0) for k in ["Potable", "Non-Potable", "Uncertain"]}, "per_day": per_day}


def delete(check_id):
    with _lock, _connect() as conn:
        return conn.execute("DELETE FROM checks WHERE id = ?", (check_id,)).rowcount


def clear():
    with _lock, _connect() as conn:
        return conn.execute("DELETE FROM checks").rowcount
