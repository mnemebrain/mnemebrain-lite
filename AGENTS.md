# AGENTS.md (MnemeBrain)

Project context for every AI agent working in this repository: coding agents and reviewers (for example Codex/ChatGPT, Claude, or any future agent).

## Context

MnemeBrain is a belief layer for AI agents: belief graph, evidence, Belnap four-valued logic (true / false / both / neither), belief revision, confidence and decay. It integrates with Veyract, an execution and governance kernel.

Core rules:
- Beliefs affect execution *eligibility*, never *authority*.
- Belief read/write routes are authenticated and scoped.
- A belief never changes value without a recorded revision.
- Retraction is not `false`, and "not found" is not `neither`.

## Sources of truth (Notion)

- Architecture: "Belief-Driven Multi-Agent Orchestration Architecture, Draft 0.3", https://app.notion.com/p/42f1bb1b70ea81928cb3d817528ed6bc (frozen, do not propose redesigns)
- Pilot 0: "P0 Human-Mediated Belief-Driven Multi-Agent Orchestration Tests", https://app.notion.com/p/42f1bb1b70ea819aa7fce8872d59c8dd
- Backlog: "MnemeBrain — tasks", https://app.notion.com/p/42f1bb1b70ea8110b498dd09bf699abd (the only MnemeBrain backlog)

If you can read Notion, use these sources. Otherwise, rely on the summary in this file.

## Current priorities

1. Keep belief routes authenticated and scoped.
2. Pilot 0 tooling and preflight tests.

Work that expands scope beyond these needs a task in the backlog first.

## Reviewing pull requests

When reviewing a PR, follow [`REVIEW_GUIDELINES.md`](REVIEW_GUIDELINES.md).
