# Belief provider: integration plan steps 0b–6

**Spec:** Notion, "MnemeBrain — Integration plan", revision 5 (frozen), https://app.notion.com/p/42f1bb1b70ea81bdac2fff684ac20da4, and the verification report `docs/verification/mnemebrain-capabilities.md` in the core repo. The spec is binding; this plan is its argument.

**Goal:** Make `mnemebrain_core` a versioned, auditable belief provider. The epistemic model (Belnap values, contradiction kept as `both`) stays as it is. Every change is additive: `BeliefMemory` and the existing API keep working.

## Global constraints

- Additive only. Existing tests keep passing unchanged.
- New code lives in `mnemebrain_core.provider` (package). It shares the Kùzu database file with `BeliefMemory` but uses its own tables, prefixed `P`.
- Every multi-record write runs in one Kùzu transaction. Steps 2, 3 and 4 get crash-injection tests (real process kill, then reopen).
- Digests: canonical JSON per RFC 8785, SHA-256, hex, prefixed by digest type (`belief-version:`, `payload:`, `qualification-policy:`, `qualified-evaluation:`, `artifact:` is caller supplied).
- Values never change at read time. Decay happens only through an explicit `apply_decay(as_of)` revision.
- Similarity is discovery only for keyed beliefs; it never merges them.
- Test command for every task: `uv run pytest tests/ -q`.

## Tasks

### Task 1 — Step 0b: Kùzu durability go/no-go
Tests in `tests/durability/test_kuzu_durability.py`:
- multi-record atomicity: a transaction that writes 3 nodes then raises leaves none (ROLLBACK).
- kill -9 mid-transaction: a child process opens the DB, begins a transaction, writes rows, signals the parent, and is killed with SIGKILL before COMMIT. On reopen: none of its rows exist and the DB opens without error.
- restart recovery: a child commits rows, then is SIGKILLed after COMMIT. On reopen: all rows exist.
- concurrent writers: two threads with two connections write 200 rows each in transactions; all 400 exist, none lost, no corruption.
- outbox with data: a data row and an outbox row in one transaction commit together, and roll back together.
Record the go/no-go and the storage-isolation assessment in `docs/decisions/0001-kuzu-durability.md`.

### Task 2 — Step 1: stable belief key and scope partition
`mnemebrain_core.provider`: `BeliefProvider(db_path)`; `Claim(subject, predicate, object, negated=False)`; `ensure_belief(scope_id, belief_key, claim, belief_type)`; `get_belief(scope_id, belief_key)`; `search(scope_id, text)`. Primary key `scope_id + "\x1f" + belief_key` enforces uniqueness in the store. Tests: keyed claim and keyed negation stay two beliefs; same key in two scopes is two beliefs; 8 threads creating one key produce one belief; search and lookups never cross scopes.

### Task 3 — Step 2: versioned revisions with frozen values
`PBeliefVersion` immutable rows (value, confidence, lifecycle, evidence ids, `as_of`, calculation version and every parameter, digest). Evidence rows immutable; withdrawal is a new evidence revision. Every mutation that can change a value writes the next version + head update + outbox row in one transaction. `apply_decay(as_of)` writes a revision only when value or confidence changes. `get_version(scope, key, n)`. Migration `migrate_legacy(memory_db)`: each legacy belief becomes version 1 in scope `legacy`, its evidence marked unverified. Tests: same version read twice returns same value and digest even after the clock moves; a SIGKILL mid-write leaves old or new version, never a mix; digest reproducible from stored inputs.

### Task 4 — Step 3: atomic, idempotent intake
`add_evidence(scope, key, EvidenceIntake(external_id, ...))`: same external id + same payload digest returns the committed result; same id + different digest raises `IntakeConflict`. Structured fields `ledger_event_ref`, `artifact_digest`. Crash tests: SIGKILL inside intake, retry completes correctly, one record.

### Task 5 — Step 4: outbox delivery, replay and synchronization
Events `belief.revised` / `belief.retracted` carry identifiers only (event id, scope, key, version, snapshot digest, position). `read_events(after_position, limit)`, `head(scope, key)`, `sync_status()` (head position, watermark, heartbeat), `fetch_version`. Retention: `prune(keep_after)` never deletes pinned versions; `pin(run_id, scope, key, from_version)` / `unpin(run_id)`; reading a pruned version raises `VersionUnavailable` (consumer reports "not establishable"). Crash test: kill between version write and outbox insert is impossible because they share a transaction — proven by injection.

### Task 6 — Step 5: minimal qualified snapshot
`provenance_level` assigned from the caller's class (`CallerClass`), never from the payload. Only `veyract_kernel` callers may create `ledger_verified` evidence, and only with a `ledger_event_ref` that a supplied `LedgerVerifier` confirms (identity, scope, digest). `human_confirmed` only from `human_approval` callers. `producer_run_id` excludes a run's own support. `qualified_read(scope, key, version, policy, context)` returns value, lifecycle, included/excluded evidence ids and digest, computed from that version's immutable inputs at its `as_of`.

### Task 7 — Step 6: belief lifecycle
`retract_belief(scope, key, reason)` writes a new version with lifecycle `retracted` and emits `belief.retracted`. Reads distinguish retracted, missing (`None`/`BeliefNotFound`) and `neither`.

### Task 8 — Release prep
Export the provider in `__init__`, CHANGELOG entry, README section, ruff/mypy clean.

## Review focus
Transaction boundaries under crash; digest determinism across processes; scope leaks through search; caller-class spoofing.
