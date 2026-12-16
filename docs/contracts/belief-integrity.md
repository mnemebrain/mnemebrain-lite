# Belief integrity contracts

The provider's guarantees, each held by named regression tests. A change that weakens one of them needs a new decision record, not just a test edit.

## 1. Authority integrity: derived knowledge cannot override authoritative decisions

| Invariant | Tests |
|---|---|
| Provenance comes from the authenticated caller class, never from a payload | `test_qualified.py::test_provenance_comes_from_the_caller_class_not_the_payload` |
| Only the kernel creates or withdraws ledger-verified evidence; only the human-approval path creates or withdraws human-confirmed evidence | `test_qualified.py::test_only_kernel_callers_with_a_committed_ledger_event_get_ledger_verified`, `test_authority.py::test_an_agent_cannot_withdraw_human_confirmed_or_ledger_verified_evidence` |
| Ordinary evidence is withdrawn only by its producer or an operator | `test_authority.py::test_agents_withdraw_only_their_own_evidence_operators_any_untrusted` |
| Retraction and reinstatement: the creator or an authority class; every lifecycle version records actor and reason code | `test_authority.py::test_only_the_creator_or_an_authority_may_retract_or_reinstate`, `test_integrity_round2.py::test_lifecycle_versions_record_who_and_why` |
| Reserved namespaces (`semantic:`, `legacy:`): created and given evidence only by their owning class; readable by all | `test_authority.py::test_reserved_key_prefixes_need_the_owning_class`, `test_integrity_round2.py::test_only_the_owning_class_adds_evidence_to_reserved_beliefs` |
| An operation approval is never claim evidence; a run cannot qualify on its own support | `test_qualified.py::test_an_operation_approval_is_never_claim_evidence`, `test_review_fixes.py::test_the_producing_run_comes_from_the_authenticated_caller` |
| Pins belong to their owner; only the owner or an operator releases them | `test_integrity_round2.py::test_pins_belong_to_their_owner` |

## 2. Evidence integrity: evaluations enforce the snapshot's commitments

| Invariant | Tests |
|---|---|
| A version never changes after it is written; its digest commits to every evidence revision's full content | `test_versioning.py::test_a_version_read_on_two_days_returns_the_same_value_and_digest`, `test_authority.py::test_version_digest_commits_to_each_evidence_revision` |
| `verify_version` and `qualified_read` fail closed on tampered evidence | `test_authority.py::test_tampered_evidence_content_fails_verification`, `test_integrity_round2.py::test_qualified_read_refuses_a_tampered_snapshot` |
| Every multi-record write is one transaction; a crash leaves the old or the new state | `test_versioning.py::test_a_crash_mid_write_leaves_the_old_version_never_a_mix`, `test_intake.py::test_a_crash_anywhere_in_intake_is_completed_by_a_retry` |
| A retry is a duplicate only from the same producer, run and provenance; it returns the original result even after retention | `test_authority.py::test_the_same_payload_from_another_principal_is_not_a_duplicate`, `test_integrity_round2.py::test_a_retry_after_retention_returns_the_original_result` |

## 3. Operational integrity

Resource limits for embedding and consolidation are not enforced by `mnemebrain_core`; the service that embeds it is responsible for them.
