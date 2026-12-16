# MnemeBrain Lite

[![GitHub Release](https://img.shields.io/github/v/release/mnemebrain/mnemebrain-lite)](https://github.com/mnemebrain/mnemebrain-lite/releases)
[![PyPI](https://img.shields.io/pypi/v/mnemebrain-lite)](https://pypi.org/project/mnemebrain-lite/)
[![codecov](https://codecov.io/gh/mnemebrain/mnemebrain-lite/graph/badge.svg)](https://codecov.io/gh/mnemebrain/mnemebrain-lite)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**MnemeBrain Lite is the open-source belief-state engine for AI agents.**
Instead of storing text memories, it maintains a **belief graph** with evidence, provenance, and confidence.
Beliefs use **Belnap four-valued truth states** (TRUE / FALSE / BOTH / NEITHER) and update via **evidence-driven revision**.
Evidence is tracked with **SUPPORTS / ATTACKS polarity** and scored using **log-odds confidence**.

Most agent memory systems cannot represent contradictions; MnemeBrain Lite treats contradiction as a first-class state.

MnemeBrain is to agent beliefs what a database is to application state.

> ⭐ **Building AI agents?** Run the [BMB benchmark](https://github.com/mnemebrain/mnemebrain-benchmark) on your memory stack.
> ```bash
> pip install mnemebrain-benchmark
> bmb run
> ```
> No API keys. No LLM calls. See how your system handles contradictions, belief revision, and temporal decay — in 60 seconds.

## Core Primitives

| Primitive | Class | Description |
|-----------|-------|-------------|
| **Belief** | `Belief` | A claim the agent currently holds, with truth state and confidence. |
| **Evidence** | `Evidence` | A piece of supporting or attacking evidence linked to a belief. |
| **Truth State** | `TruthState` | Belnap four-valued logic: `TRUE`, `FALSE`, `BOTH`, `NEITHER`. |
| **Polarity** | `Polarity` | Evidence relation: `SUPPORTS` or `ATTACKS`. |
| **Confidence** | `engine.py` | Log-odds fusion of evidence weights, mapped to [0, 1] via sigmoid. |
| **Revision** | `BeliefMemory.revise()` | Add new evidence and recompute truth state (AGM-style minimal change). |

## Project Structure

MnemeBrain has two layers:

- **mnemebrain-lite (this repo)** — Open-source core belief memory engine providing belief storage, evidence graphs, Belnap-style truth states, belief revision primitives, temporal decay, and semantic search.
- **MnemeBrain Core ([private research repo](https://github.com/mnemebrain/mnemebrain))** — Extended cognitive architecture used in the MnemeBrain research system, including consolidation daemons, advanced retrieval (HippoRAG-style), pattern separation, and long-term memory consolidation mechanisms.

```
         ┌─────────────────────────┐
         │    Agent / LLM Layer    │
         └────────────┬────────────┘
                      │
         ┌────────────▼────────────┐
         │        MnemeBrain       │
         │   (private research)    │
         │   consolidation engine  │
         │   advanced retrieval    │
         │   pattern separation    │
         └────────────┬────────────┘
                      │
         ┌────────────▼────────────┐
         │    mnemebrain-lite      │
         │   open-source belief    │
         │   memory engine         │
         │                         │
         │ evidence · truth ·      │
         │ revision · search       │
         └─────────────────────────┘
```

The lite engine is fully usable on its own and powers the public [MnemeBrain benchmark suite](https://github.com/mnemebrain/mnemebrain-benchmark).

---

## Why This Exists

Most AI agent memory systems store facts. But agents don't reason about facts — they reason about beliefs.

LLM memory systems retrieve information, but they rarely maintain beliefs.

```
User: "I'm vegetarian"
[later]
User: "I ate steak yesterday"
```

A RAG system either silently overwrites the first statement — or returns both without acknowledging the conflict. It cannot represent contradictions.

MnemeBrain is a belief memory engine that tracks contradiction, uncertainty, and revision instead of overwriting information. It borrows ideas from truth maintenance systems and belief revision research, but packages them into a developer-friendly memory engine for LLM agents.

---

## Quick Start

```bash
pip install mnemebrain-lite                # core only (no embeddings)
pip install mnemebrain-lite[embeddings]    # + local sentence-transformers
pip install mnemebrain-lite[openai]        # + OpenAI embeddings (set OPENAI_API_KEY)
pip install mnemebrain-lite[all]           # everything
```

```python
from mnemebrain_core.memory import BeliefMemory
from mnemebrain_core.providers.base import EvidenceInput

memory = BeliefMemory(db_path="./my_data")

# Store a belief
belief = memory.believe(
    claim="user is vegetarian",
    evidence=[EvidenceInput(
        source_ref="msg_12",
        content="They said no meat please",
        polarity="supports",
        weight=0.8,
        reliability=0.9,
    )]
)

# Introduce conflicting evidence — belief becomes BOTH (contradiction)
memory.revise(
    belief_id=belief.id,
    new_evidence=EvidenceInput(
        source_ref="msg_47",
        content="User ordered steak",
        polarity="attacks",
        weight=0.9,
        reliability=0.95,
    )
)

# Explain the contradiction
result = memory.explain(claim="user is vegetarian")
# → truth_state=BOTH, supporting_count=1, attacking_count=1
```

```bash
# Full install (Linux / Apple Silicon)
uv sync --extra dev --extra embeddings

# OpenAI embeddings (any platform, requires OPENAI_API_KEY)
uv sync --extra dev --extra openai

# Without embeddings (Intel Mac — torch 2.3+ has no x86_64 wheels)
uv sync --extra dev

# Run tests
uv run pytest tests/ -v

# Start API server
uv run python -m mnemebrain_core
# Default DB_PATH: ./mnemebrain_data
# Listens on 0.0.0.0:8000
```

> **Intel Mac note:** `sentence-transformers` requires PyTorch, which no longer ships x86_64 macOS wheels (torch 2.3+). Use `mnemebrain-lite[openai]` instead — it works on any platform. Without any embedding provider, `/believe` and `/explain` return **501 Not Implemented**. All other endpoints work.

### CPU vs GPU for local embeddings

With the `embeddings` extra, sentence-transformers runs on the GPU when PyTorch reports CUDA as available, and on the CPU otherwise. The default model (`all-MiniLM-L6-v2`) is small, so the CPU is fast enough for most local use.

```bash
# GPU (default when CUDA is available)
uv run python -m mnemebrain_core

# Force CPU: hide the GPUs from PyTorch
CUDA_VISIBLE_DEVICES="" uv run python -m mnemebrain_core
```

> **Older NVIDIA GPUs:** the locked PyTorch build (`torch` 2.13, CUDA 13.0) only ships kernels for compute capability 7.5 and newer. On an older card (e.g. Pascal, such as a Quadro P2000 with CC 6.1) the server starts with a `UserWarning` about the GPU, then every embedding call fails with `CUDA error: no kernel image is available for execution on the device`. Run with `CUDA_VISIBLE_DEVICES=""` to use the CPU instead. To check your card, run `nvidia-smi --query-gpu=name,compute_cap --format=csv`.

---

## Core Operations

| Operation | Description | Embeddings? |
|-----------|-------------|:-----------:|
| `believe()` | Store a belief with evidence. Merges duplicates via embedding similarity. | Yes |
| `retract()` | Invalidate evidence and recompute affected beliefs. | No |
| `explain()` | Return full justification chain — supporting, attacking, and expired evidence. | Yes |
| `revise()` | Add new evidence to an existing belief and recompute. | No |

---

## Belief provider (versioned, scoped, auditable)

`mnemebrain_core.provider.BeliefProvider` is the integration surface for an execution kernel such as Veyract. It keeps the same Belnap model and adds what a consumer needs to pin and audit a belief:

- **Stable identity:** `(scope_id, belief_key)` with a structured `Claim(subject, predicate, object, negated)`; similarity never merges keyed beliefs.
- **Versions:** every change writes an immutable `BeliefVersion` (value, confidence, lifecycle, evidence revisions, `as_of`, every calculation parameter, RFC 8785 digest). Values never change at read time; decay is an explicit `apply_decay(as_of)` revision.
- **Idempotent intake:** `external_id` + payload digest; a retry returns the committed result, another payload is a conflict.
- **Outbox:** `belief.revised` / `belief.retracted` events with identifiers only, `OutboxRelay` (at least once, ordered), `sync_status`, `versions_since`, retention with run pins.
- **Qualified reads:** provenance is assigned from the authenticated caller class; `qualified_read(version, policy, context)` returns value, included/excluded evidence and a digest.
- **Lifecycle:** `retract_belief` is a state, not `false`; missing is `None`, not `neither`.

```python
from mnemebrain_core.provider import BeliefProvider, Caller, CallerClass, Claim, EvidenceIntake

p = BeliefProvider("./beliefs.db")
me = Caller(caller_id="agent-1", caller_class=CallerClass.AGENT, scopes=frozenset({"acme/api"}))
p.ensure_belief(me, "acme/api", "build-42-unit", Claim(subject="build:42", predicate="passes", object="suite:unit"))
v = p.add_evidence(me, "acme/api", "build-42-unit", EvidenceIntake(external_id="ci-run-981", source_ref="ci", content="312 passed", polarity="supports"))
print(v.version, v.value, v.digest)
```

Storage durability: see `docs/decisions/0001-kuzu-durability.md`.

## Documentation

Detailed documentation is available in the `/docs` folder:

- [Architecture](docs/architecture.md)
- [REST API](docs/integration-api.md)
- [Benchmark](docs/benchmark.md)
- [Design notes](docs/design.md)

---

## Tech Stack

Python 3.12+, uv, FastAPI, Kuzu, Pydantic v2, pytest, sentence-transformers or OpenAI embeddings (optional)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines.

## License

MIT
