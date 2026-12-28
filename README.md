# Multi-Agent AI Orchestration

**Architecture patterns for building controlled, stateful and resilient LLM-powered multi-agent workflows.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Agents-1C3C3C)
![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-16803C)
![OpenAI](https://img.shields.io/badge/OpenAI-LLM-412991)
![uv](https://img.shields.io/badge/uv-Dependency%20Management-6E56CF)

## Overview

This repository explores multi-agent AI system design using **LangChain, LangGraph and asynchronous Python**. It focuses on the orchestration layer: how specialist agents are coordinated, how state is propagated, how execution decisions are made, and how workflows terminate predictably.

The implementations use a common fictional business-analysis scenario to demonstrate the architectural trade-offs between deterministic workflows, concurrent execution, model-driven routing and adaptive delegation. The hub-and-spoke implementation extends these concepts with production-oriented reliability controls.

The objective is not simply to connect multiple LLMs, but to explore how agentic workflows can be designed with explicit control flow, bounded autonomy, clear responsibilities and predictable failure handling.

## Architecture at a Glance

| Pattern | Coordination model | Key engineering concept | Status |
| :--- | :--- | :--- | :--- |
| [Sequential](src/multi_agent/sequence/sequence-lan.py) | Fixed execution order | State propagation and task dependencies | Graph visualization prototype |
| [Parallel](src/multi_agent/parallel/parallel-lan.py) | Concurrent specialists | Fan-out, fan-in and state reducers | Workflow implementation |
| [Conditional](src/multi_agent/conditional/condition.py) | Policy-driven routing | Deterministic decisions and bounded review loops | Workflow implementation |
| [Group Chat](src/multi_agent/groupchat/groupchat.py) | AI moderator | Dynamic speaker selection and shared discussion | Workflow implementation |
| [Hub-and-Spoke](src/multi_agent/hubspoke/hubs.py) | Central supervisor | Dynamic delegation, concurrency limits and failure isolation | Workflow implementation |
| [Magentic-style](src/multi_agent/megantic/megentic.py) | Ledger-based planning | Task planning and progress evaluation schemas | Work in progress |

## Orchestration Patterns

### 01. Sequential Orchestration

A predetermined execution chain in which each stage can consume findings from preceding stages. Suitable for workflows with clear dependencies and predictable execution order.

```mermaid
flowchart LR
    S([Start]) --> A[Research]
    A --> B[Risk]
    B --> C[Review]
    C --> D[Report]
    D --> E([End])
```

- Typed shared state and additive reducers for accumulated findings.
- Reusable agent-node factory and role-specific system prompts.
- Graph visualization through Grandalf.

The current script renders the graph; its execution loop is commented out. A financial agent is defined but is not connected in the current execution chain.

### 02. Parallel Orchestration

Independent specialist agents analyse the same input concurrently. A synchronization barrier ensures that the report node receives all specialist results before synthesis.

```mermaid
flowchart LR
    S([Start]) --> M[Market]
    S --> F[Financial]
    S --> R[Risk]
    S --> G[ESG]
    M --> A[Report]
    F --> A
    R --> A
    G --> A
    A --> E([End])
```

- Asynchronous agent execution with `ainvoke` and `astream`.
- Concurrent state aggregation using `Annotated` and `operator.add`.
- Explicit fan-in barrier using a multi-source LangGraph edge.
- Execution timing and streamed node updates.

Best suited to independent analytical tasks where concurrency can reduce overall latency.

### 03. Conditional Orchestration

Combines deterministic business rules with LLM-based quality evaluation. The graph selectively invokes risk analysis and revises the generated report when review criteria are not met.

```mermaid
flowchart TD
    S([Start]) --> A[Research]
    A --> B[Financial analysis]
    B --> C{Risk analysis required?}
    C -->|Yes| D[Risk specialist]
    C -->|No| R[Generate report]
    D --> R
    R --> V[Structured AI review]
    V --> Q{Review outcome}
    Q -->|Approved| E([End: approved])
    Q -->|Revision required| R
    Q -->|Attempt limit reached| H([End: needs manual review])
```

- Risk routing based on a 15% debt-growth threshold or incomplete emissions disclosure.
- Pydantic `ReviewDecision` schema for approval and feedback.
- Maximum of three report-generation attempts and a graph recursion limit.
- Explicit terminal status when automated approval fails; human review itself is not implemented.

### 04. Group Chat Orchestration

An intelligent moderator manages a shared discussion, selecting the next specialist according to the evolving conversation rather than following a fixed rotation.

```mermaid
flowchart TD
    S([Start]) --> M[AI moderator]
    M -->|Select specialist| A[Market / Financial / Risk / ESG]
    A -->|Append contribution| M
    M -->|Finish or turn limit| R[Report]
    R --> E([End])
```

- Structured moderator decisions containing the next speaker, instruction and reason.
- Dynamic state updates and routing with LangGraph `Command`.
- Shared discussion history supporting refinement and challenge of earlier contributions.
- Prevention of immediate termination before specialist participation.
- Maximum of eight specialist turns.

### 05. Hub-and-Spoke Orchestration

A centralized hub selects relevant specialists, dispatches focused assignments concurrently, evaluates returned findings and decides whether additional work is necessary. Unlike group chat, specialists receive task-specific inputs rather than participating in a shared conversation.

```mermaid
flowchart TD
    S([Request]) --> H[Hub supervisor]
    H --> D{Delegate or finish?}
    D -->|Delegate via Send| M[Market]
    D -->|Delegate via Send| F[Finance]
    D -->|Delegate via Send| R[Risk]
    D -->|Delegate via Send| G[ESG]
    M --> A[Findings reducer]
    F --> A
    R --> A
    G --> A
    A --> H
    D -->|Finish| P[Report synthesis]
    P --> E([OK / Partial / Failed])
```

The implementation demonstrates:

- **Dynamic fan-out:** LangGraph `Send` creates worker-specific inputs for selected specialists.
- **Bounded autonomy:** the supervisor can delegate for up to three rounds.
- **Concurrency control:** an asynchronous semaphore limits simultaneous model calls to three per orchestrator instance.
- **Timeout management:** separate semaphore-acquisition and model-invocation timeout scopes (both currently 30 seconds), plus a 180-second workflow deadline.
- **Failure isolation:** a failed specialist produces a structured error finding without discarding successful sibling results.
- **Graceful degradation:** synthesis failure returns available raw findings with a partial status.
- **Structured routing:** strict JSON-schema output for supervisor decisions.
- **Request isolation:** fresh graph state and a unique run identifier for each request.
- **Operational visibility:** correlated logging and explicit `ok`, `partial` and `failed` outcomes.
- **Input boundaries:** combined task/context length validation and prompt-level separation of data from instructions.

These controls are local to the orchestrator; they do not constitute a distributed rate limiter or a guarantee of production availability.

### 06. Magentic-style Orchestration

An exploratory implementation of ledger-based adaptive planning. The current module defines a planning node and structured task/progress ledgers, rather than a complete executable orchestration graph.

```mermaid
flowchart LR
    T[Task and facts] --> P[Planner]
    P --> L[Task ledger]
    L -. Intended .-> W[Specialist execution]
    W -. Intended .-> G[Progress ledger]
    G -. Replan .-> P
    G -. Complete .-> R[Report]
```

The task ledger separates known facts, missing information and planned actions. The progress ledger schema describes goal completion, progress, loop detection and the next specialist assignment. Execution, progress evaluation and replanning loops remain to be completed.

## Engineering Decisions

| Concern | Approach demonstrated | Architectural trade-off |
| :--- | :--- | :--- |
| State management | `TypedDict`, typed worker inputs and additive reducers | Explicit data contracts; accumulated context can grow |
| Routing | Static edges, conditional edges, `Command` and `Send` | Greater flexibility introduces routing overhead and uncertainty |
| Structured outputs | Pydantic schemas and model structured output | Constrains response shape, not factual correctness |
| Concurrency | Async graph execution and hub semaphore | Controls local resource use; does not enforce global provider quotas |
| Termination | Turn, round, attempt and recursion limits | Predictable execution bounds may leave unresolved work |
| Resilience | Timeouts, isolated worker errors and synthesis fallback in hub-and-spoke | Partial results remain useful but require explicit limitations |
| Observability | Streamed updates, elapsed time and run-correlated logs | Local visibility without distributed tracing |
| Grounding | Role prompts and supplied-fact constraints | Prompt-level guardrails are not a complete security boundary |

## Technology Stack

| Technology | Responsibility |
| :--- | :--- |
| Python 3.12 | Runtime, asynchronous execution and typed state |
| LangChain | Agent creation and model interaction |
| LangGraph | Graph construction, state transitions and orchestration |
| LangChain OpenAI | OpenAI chat model integration |
| Pydantic | Structured decision and ledger schemas |
| Grandalf | ASCII graph visualization |
| python-dotenv | Environment configuration |
| uv | Dependency resolution and reproducible environments |

## Repository Structure

```text
multi-agent/
├── pyproject.toml
├── uv.lock
├── .python-version
├── README.md
└── src/
    └── multi_agent/
        ├── sequence/
        │   ├── config.py
        │   └── sequence-lan.py
        ├── parallel/
        │   ├── config.py
        │   └── parallel-lan.py
        ├── conditional/
        │   ├── config.py
        │   └── condition.py
        ├── groupchat/
        │   ├── config.py
        │   └── groupchat.py
        ├── hubspoke/
        │   └── hubs.py
        └── megantic/
            └── megentic.py
```

## Getting Started

### Prerequisites

- Python 3.12 (the repository's pinned Python version; the hub uses `asyncio.timeout`, introduced in Python 3.11).
- [uv](https://docs.astral.sh/uv/) for environment and dependency management.
- An OpenAI API key with access to the configured models.

### Installation

```bash
git clone https://github.com/Asam8385/multi-agent.git
cd multi-agent
uv sync --locked
```

### Configuration

Set the API key in your shell before running a workflow. Never commit credentials.

**macOS / Linux**

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_MODEL="gpt-4.1-mini"
```

**Windows PowerShell**

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_MODEL = "gpt-4.1-mini"
```

`OPENAI_MODEL` is optional for the parallel, conditional, group-chat and hub-and-spoke examples. The first three default to `gpt-4.1-mini`; hub-and-spoke defaults to `gpt-4o-mini`. Choose a model supporting structured outputs for workflows that use schema-based routing. The hub entry point reads the shell environment directly.

### Running the Workflows

Execute from the repository root:

```bash
# Independent concurrent specialists
uv run python -m src.multi_agent.parallel.parallel-lan

# Policy-based routing and report review
uv run python -m src.multi_agent.conditional.condition

# Moderator-driven specialist collaboration
uv run python -m src.multi_agent.groupchat.groupchat

# Dynamic hub-and-spoke delegation
uv run python -m src.multi_agent.hubspoke.hubs
```

The sequential and Magentic-style modules are development examples and are not included in the live execution commands above. The sequential module currently contains a placeholder API key and a commented execution loop; the Magentic-style module has no completed graph or entry point.

## Reference Scenario: Nova Motors

All patterns use a fictional company to make orchestration behaviour comparable without relying on external data.

| Business indicator | Supplied fact |
| :--- | :--- |
| Revenue growth | +12% |
| Operating margin | 8% |
| Debt growth | +20% |
| Electric vehicle demand growth | +9% |
| Emissions disclosure | Incomplete |

Specialist agents analyse these facts from financial, market, risk and environmental perspectives. The final report consolidates findings, identifies uncertainty and distinguishes provided evidence from model-generated interpretations. Agent outputs are not independently verified financial research.

## Operational Considerations and Roadmap

This repository is an architecture reference and engineering exploration, not a deployed production service. Potential extensions include:

- Completing sequential execution and Magentic-style planning/progress loops.
- Hierarchical supervisor orchestration and nested subgraphs.
- Persistent checkpoints and session-aware memory.
- Automated tests for routing, failure handling, concurrency and termination.
- Distributed tracing, token/cost metrics and structured telemetry.
- Provider-aware retries, circuit breakers and distributed rate limiting.
- Human-in-the-loop approvals and systematic agent evaluation.

## References

- [LangChain documentation](https://docs.langchain.com/)
- [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [Python asyncio documentation](https://docs.python.org/3/library/asyncio.html)
- [Pydantic documentation](https://docs.pydantic.dev/)

---

**Author:** [ASAM](https://github.com/Asam8385)  
**Focus:** Agentic AI engineering · Multi-agent systems · AI orchestration architecture · Asynchronous system design
