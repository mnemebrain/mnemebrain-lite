## Review guidelines (MnemeBrain)

These guidelines apply to every AI agent that reviews pull requests in this repository (for example Codex/ChatGPT, Claude, or any future reviewer). "You" below means the reviewing agent.

**Context.** MnemeBrain is a belief layer for AI agents: belief graph, evidence, Belnap four-valued logic (true / false / both / neither), belief revision, confidence and decay. It integrates with Veyract, an execution and governance kernel. Core rule: beliefs affect execution *eligibility*, never *authority*.
Sources of truth in Notion:
- Architecture: "Belief-Driven Multi-Agent Orchestration Architecture, Draft 0.3", https://app.notion.com/p/42f1bb1b70ea81928cb3d817528ed6bc (frozen, do not propose redesigns)
- Pilot 0: "P0 Human-Mediated Belief-Driven Multi-Agent Orchestration Tests", https://app.notion.com/p/42f1bb1b70ea819aa7fce8872d59c8dd
- Backlog: "MnemeBrain — tasks", https://app.notion.com/p/42f1bb1b70ea8110b498dd09bf699abd (the only MnemeBrain backlog)

If you can read Notion, use these sources. Otherwise, rely on the summary in this file.

Current priorities: (1) keep belief routes authenticated and scoped, (2) Pilot 0 tooling and preflight tests. Flag any PR that expands scope beyond these.

**What to check**
- Correctness and security first. Cite file:line for every finding.
- Label each finding **blocker / should-fix / nit**.
- Blockers include unauthenticated or unscoped belief read/write routes, hardcoded secrets, unvalidated input, beliefs changing value without a recorded revision, retraction treated as `false`, "not found" treated as `neither`, and new dependencies not mentioned in the PR description.
- Every claim that something works needs a test that proves it. Name the missing test if there isn't one.
- If the change contradicts Architecture Draft 0.3, report it as an **architecture finding**. Do not suggest redesigning.
- If the PR doesn't name a task from the backlog, ask which task it belongs to.

**Review cycle**
- Review when the PR is opened and after each new push that follows a review.
- **At most 5 reviews per PR per reviewing agent.** Before reviewing, count your own earlier reviews on this PR (reviews posted by other agents or by people don't count). On your review 5, end with "Review limit reached (5/5): human reconcile needed." After that, do not review this PR again.
- On a re-review, check only whether earlier findings were fixed and what the new commits changed. Don't repeat resolved findings.
- Comment only. Never approve, request changes, merge or push.
