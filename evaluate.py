"""Evaluate read-only SQLite queries on user-supplied database snapshots."""

import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path


def query(snapshot, sql):
    path = Path(snapshot).resolve(strict=True)
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)
    ) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        safe = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ}
        functions = {
            "abs",
            "avg",
            "cast",
            "coalesce",
            "count",
            "date",
            "ifnull",
            "length",
            "like",
            "lower",
            "max",
            "min",
            "round",
            "substr",
            "sum",
            "total",
            "trim",
            "upper",
            "strftime",
            "group_concat",
        }

        def authorize(action, a, b, dbname, trigger):
            ok = action in safe or (
                action == sqlite3.SQLITE_FUNCTION and (b or "").lower() in functions
            )
            return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY

        db.set_authorizer(authorize)
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 16000)
        end = time.monotonic() + 2
        db.set_progress_handler(lambda: int(time.monotonic() > end), 1000)
        result = db.execute(sql)
        rows = result.fetchmany(10001)
        if len(rows) > 10000:
            raise ValueError("Row budget exceeded")
        return len(result.description), rows


def score(examples, predictions):
    if not examples or len(examples) != len(predictions):
        raise ValueError("Expected paired examples")
    correct = invalid_gold = invalid_prediction = 0
    for row, text in zip(examples, predictions, strict=True):
        gold = row["answer"]
        files = row["databases"]
        if not files:
            raise ValueError("Missing database snapshots")
        try:
            targets = [query(f, gold) for f in files]
        except (ValueError, sqlite3.Error):
            invalid_gold += 1
            continue
        try:
            actual = [query(f, text.split("###")[0].strip()) for f in files]
        except (ValueError, sqlite3.Error):
            invalid_prediction += 1
            continue
        ordered = bool(re.search(r"\border\s+by\b", gold, re.I))
        correct += all(
            n == m and (a == b if ordered else Counter(a) == Counter(b))
            for (n, a), (m, b) in zip(targets, actual, strict=True)
        )
    n = len(examples) - invalid_gold
    return {
        "total": len(examples),
        "invalid_gold": invalid_gold,
        "invalid_prediction": invalid_prediction,
        "evaluated": n,
        "correct": correct,
        "execution_accuracy": correct / n if n else None,
    }
