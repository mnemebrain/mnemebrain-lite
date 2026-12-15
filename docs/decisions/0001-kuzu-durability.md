# 0001 — Kùzu durability go/no-go (integration plan step 0b, IC2)

**Date:** 2026-12-15 · **Kùzu:** 0.11.3 (embedded, Python) · **Tests:** `tests/durability/test_kuzu_durability.py` (7 tests, passing on 4 consecutive runs)

## Decision

**Go for the vertical slice.** Keep Kùzu for steps 2–4.

## Evidence

| Requirement | Test | Result |
|---|---|---|
| Multi-record atomicity | `test_multi_record_transaction_rolls_back_as_a_unit` | pass |
| Error inside a transaction | `test_failed_statement_aborts_the_whole_transaction` | pass; see finding 1 |
| kill -9 mid-transaction | `test_kill_minus_nine_before_commit_leaves_no_rows` | pass: 100 uncommitted rows gone after reopen |
| Restart recovery | `test_kill_minus_nine_after_commit_keeps_every_row` | pass: 50 items and 50 matching outbox rows survive |
| Writable after recovery | `test_database_stays_writable_after_crash_recovery` | pass |
| Concurrent writers | `test_concurrent_writers_lose_nothing` | pass: 2 threads × 200 transactions, 400 rows, none lost |
| Outbox committed with data | `test_outbox_row_commits_and_rolls_back_with_its_data_row` | pass |

## Findings that shape the code

1. A failing statement ends the transaction and rolls it back; a later `ROLLBACK` raises "No active transaction". The provider's transaction helper therefore treats any error as "nothing committed" and swallows only that specific `ROLLBACK` error.
2. Only one process may open a database file for writing. The provider is single-process by design (embedded in the Veyract installation or behind one loopback service), which matches the slice's local-only disclosure rule.
3. The tests cover process kill, not power loss or disk-full. Those stay unverified.

## Storage isolation

Kùzu is archived upstream, so passing these tests does not make it a sound long-term dependency. The provider keeps every Kùzu call inside `mnemebrain_core.provider.store` behind one class with a transaction helper; the rest of the provider sees typed records only. A later migration (for example to SQLite, whose transactions would cover the same tests) replaces that one module. The later-phase task "Decide Kùzu replacement or fork" stays open.
