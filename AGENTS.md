# AGENTS.md (MnemeBrain)

Project context for every AI agent working in this repository: coding agents and reviewers (for example Codex/ChatGPT, Claude, or any future agent).

## Context

MnemeBrain is a belief layer for AI agents: belief graph, evidence, Belnap four-valued logic (true / false / both / neither), belief revision, confidence and decay. It integrates with Veyract, an execution and governance kernel.

Core rules:
- Beliefs affect execution *eligibility*, never *authority*.
- Belief read/write routes are authenticated and scoped.
- A belief never changes value without a recorded revision.
- Retraction is not `false`, and "not found" is not `neither`.

## Scope

Keep belief routes authenticated and scoped. Work that expands scope needs an agreed task first.

## Review guidelines

When reviewing a PR, read and follow [`REVIEW_GUIDELINES.md`](REVIEW_GUIDELINES.md); it is the full source. These rules apply even if you cannot open it:
- Cite file:line for every finding.
- Label each finding **blocker / should-fix / nit**.
- Comment only. Never approve, request changes, merge or push.
- **At most 5 reviews per PR per reviewing agent.** Count your own earlier reviews on this PR first. On your review 5, end with "Review limit reached (5/5): human reconcile needed." After that, do not review this PR again.
