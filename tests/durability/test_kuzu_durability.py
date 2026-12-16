"""Step 0b: Kùzu durability go/no-go (integration plan, IC2).

These are characterization tests of the storage engine, not of MnemeBrain code.
If any of them fails, the storage decision moves before step 2.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import kuzu
import pytest

SCHEMA = [
    "CREATE NODE TABLE IF NOT EXISTS Item(id STRING, v INT64, PRIMARY KEY(id))",
    "CREATE NODE TABLE IF NOT EXISTS Outbox(id STRING, item_id STRING, PRIMARY KEY(id))",
]


def _open(path: Path) -> tuple[kuzu.Database, kuzu.Connection]:
    db = kuzu.Database(str(path))
    conn = kuzu.Connection(db)
    for stmt in SCHEMA:
        conn.execute(stmt)
    return db, conn


def _count(conn: kuzu.Connection, table: str) -> int:
    res = conn.execute(f"MATCH (n:{table}) RETURN count(n)")
    assert isinstance(res, kuzu.QueryResult)
    return int(res.get_next()[0])  # type: ignore[index]


def _ids(conn: kuzu.Connection, table: str) -> set[str]:
    res = conn.execute(f"MATCH (n:{table}) RETURN n.id")
    assert isinstance(res, kuzu.QueryResult)
    out: set[str] = set()
    while res.has_next():
        out.add(res.get_next()[0])  # type: ignore[index]
    return out


CHILD = textwrap.dedent(
    """
    import sys, time, kuzu
    path, mode, ready = sys.argv[1], sys.argv[2], sys.argv[3]
    db = kuzu.Database(path)
    conn = kuzu.Connection(db)
    conn.execute("CREATE NODE TABLE IF NOT EXISTS Item(id STRING, v INT64, PRIMARY KEY(id))")
    conn.execute("CREATE NODE TABLE IF NOT EXISTS Outbox(id STRING, item_id STRING, PRIMARY KEY(id))")
    conn.execute("BEGIN TRANSACTION")
    for i in range(50):
        conn.execute("CREATE (:Item {id: $id, v: $v})", {"id": f"{mode}-{i}", "v": i})
        conn.execute("CREATE (:Outbox {id: $id, item_id: $iid})", {"id": f"ob-{mode}-{i}", "iid": f"{mode}-{i}"})
    if mode == "committed":
        conn.execute("COMMIT")
    open(ready, "w").write("ready")
    time.sleep(60)
    """
)


def _run_child_and_kill(tmp_path: Path, db_path: Path, mode: str) -> None:
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    ready = tmp_path / f"ready-{mode}"
    proc = subprocess.Popen(
        [sys.executable, str(script), str(db_path), mode, str(ready)]
    )
    try:
        deadline = time.time() + 60
        while not ready.exists():
            assert proc.poll() is None, "child exited early"
            assert time.time() < deadline, "child never became ready"
            time.sleep(0.05)
        os.kill(proc.pid, signal.SIGKILL)
    finally:
        proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGKILL


def test_multi_record_transaction_rolls_back_as_a_unit(tmp_path: Path) -> None:
    _, conn = _open(tmp_path / "db")
    conn.execute("BEGIN TRANSACTION")
    for i in range(3):
        conn.execute("CREATE (:Item {id: $id, v: $v})", {"id": f"a{i}", "v": i})
    conn.execute("ROLLBACK")
    assert _count(conn, "Item") == 0


def test_failed_statement_aborts_the_whole_transaction(tmp_path: Path) -> None:
    """A failing statement rolls back every earlier write of the transaction.

    Kùzu ends the transaction itself: a later ROLLBACK reports no active
    transaction. Callers must therefore treat any error as "nothing committed".
    """
    _, conn = _open(tmp_path / "db")
    conn.execute("BEGIN TRANSACTION")
    conn.execute("CREATE (:Item {id: 'x', v: 1})")
    with pytest.raises(RuntimeError):
        conn.execute("CREATE (:Item {id: 'x', v: 2})")  # primary-key violation
    with pytest.raises(RuntimeError, match="No active transaction"):
        conn.execute("ROLLBACK")
    assert _count(conn, "Item") == 0


def test_kill_minus_nine_before_commit_leaves_no_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "db"
    _open(db_path)  # create schema, then release
    _run_child_and_kill(tmp_path, db_path, "uncommitted")
    _, conn = _open(db_path)
    assert _count(conn, "Item") == 0
    assert _count(conn, "Outbox") == 0


def test_kill_minus_nine_after_commit_keeps_every_row(tmp_path: Path) -> None:
    db_path = tmp_path / "db"
    _open(db_path)
    _run_child_and_kill(tmp_path, db_path, "committed")
    _, conn = _open(db_path)
    assert _count(conn, "Item") == 50
    assert _count(conn, "Outbox") == 50
    items = _ids(conn, "Item")
    outbox_targets = {i.replace("ob-", "", 1) for i in _ids(conn, "Outbox")}
    assert items == outbox_targets


def test_database_stays_writable_after_crash_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "db"
    _open(db_path)
    _run_child_and_kill(tmp_path, db_path, "uncommitted")
    _, conn = _open(db_path)
    conn.execute("BEGIN TRANSACTION")
    conn.execute("CREATE (:Item {id: 'after', v: 1})")
    conn.execute("COMMIT")
    assert _ids(conn, "Item") == {"after"}


def test_concurrent_writers_lose_nothing(tmp_path: Path) -> None:
    db, conn = _open(tmp_path / "db")
    errors: list[BaseException] = []

    def writer(prefix: str) -> None:
        c = kuzu.Connection(db)
        for i in range(200):
            for attempt in range(200):
                try:
                    c.execute("BEGIN TRANSACTION")
                    c.execute(
                        "CREATE (:Item {id: $id, v: $v})",
                        {"id": f"{prefix}{i}", "v": i},
                    )
                    c.execute(
                        "CREATE (:Outbox {id: $id, item_id: $iid})",
                        {"id": f"ob{prefix}{i}", "iid": f"{prefix}{i}"},
                    )
                    c.execute("COMMIT")
                    break
                except RuntimeError as exc:  # write-write conflict: retry
                    try:
                        c.execute("ROLLBACK")
                    except RuntimeError:
                        pass  # Kùzu already ended the failed transaction (decision 0001)
                    if attempt == 199:
                        errors.append(exc)
                    time.sleep(0.001)

    threads = [threading.Thread(target=writer, args=(p,)) for p in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert _count(conn, "Item") == 400
    assert _count(conn, "Outbox") == 400


def test_outbox_row_commits_and_rolls_back_with_its_data_row(tmp_path: Path) -> None:
    _, conn = _open(tmp_path / "db")
    conn.execute("BEGIN TRANSACTION")
    conn.execute("CREATE (:Item {id: 'k', v: 1})")
    conn.execute("CREATE (:Outbox {id: 'ob-k', item_id: 'k'})")
    conn.execute("ROLLBACK")
    assert (_count(conn, "Item"), _count(conn, "Outbox")) == (0, 0)
    conn.execute("BEGIN TRANSACTION")
    conn.execute("CREATE (:Item {id: 'k', v: 1})")
    conn.execute("CREATE (:Outbox {id: 'ob-k', item_id: 'k'})")
    conn.execute("COMMIT")
    assert (_count(conn, "Item"), _count(conn, "Outbox")) == (1, 1)
