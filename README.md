# Routing Copilot — a LangGraph human-in-the-loop dispatch agent

A dispatcher types a request in plain English:

> "4 trucks, 18 pallets each, skip S7, compare cheapest vs. balanced, keep shifts under 8 hours"

The copilot turns it into a structured spec, checks that it's possible, solves several
routing scenarios **in parallel** with Google OR-Tools, recommends one, and **pauses for a
human to approve** before anything is dispatched. Runs can pause and resume across
processes because every step is checkpointed to SQLite.

**Design principle:** the LLM handles language only (understanding the request, explaining
the result). Routes come from a real solver, constraints are checked by plain code, and a
human makes the final call.

## The graph

```mermaid
graph TD;
  START([start]) --> parse_request
  parse_request --> validate_spec
  validate_spec -. "schema error (retry ≤3)" .-> parse_request
  validate_spec -. infeasible .-> ask_clarification
  ask_clarification -. "⏸ human answers" .-> parse_request
  validate_spec -. "Send × N objectives" .-> solve_scenario
  solve_scenario --> compare
  compare -. no feasible plan .-> ask_clarification_nofeasible
  ask_clarification_nofeasible -. "⏸ human relaxes a constraint" .-> parse_request
  compare --> human_approval
  human_approval -. "⏸ approve" .-> explain --> dispatch --> END([end])
  human_approval -. "revise:…" .-> parse_request
  human_approval -. reject .-> END
```

## LangChain vs. LangGraph in this repo

| Layer | File | What it does here |
|---|---|---|
| **LangChain** | `routing_copilot/llm.py` | `init_chat_model(...)` + `with_structured_output(RouteSpec)` turns free text into a validated Pydantic object; a second call writes the plan explanation. Provider-agnostic: change one env var to switch models. |
| **LangGraph** | `routing_copilot/graph.py` | Typed shared state, conditional edges, a bounded repair loop, parallel fan-out with `Send`, a custom reducer to merge branch results, `interrupt()` + `Command(resume=...)` for human approval, `RetryPolicy` on LLM nodes, SQLite checkpointing. |
| **Plain Python** | `solver.py`, `validate_spec` | OR-Tools capacitated VRP with shift-length limits; deterministic feasibility checks. |

Why not just `create_agent`? A free-running tool loop lets the model decide when it's done.
For a dispatch plan you want fixed checkpoints: validate before solving, and never dispatch
without a human. An explicit `StateGraph` enforces that.

## LangGraph features shown

- **Typed state + custom reducer:** `CopilotState`, `merge_scenarios` (merges parallel results, resets on re-plan)
- **Conditional routing + bounded loop:** `route_after_validation` (repair loop capped at 3 attempts)
- **Map-style parallelism:** `Send("solve_scenario", ...)` per objective
- **Human-in-the-loop:** `interrupt()` in 3 places; resume with `Command(resume=...)`
- **Control flow from nodes:** `Command(goto=..., update=...)`
- **Durability:** `SqliteSaver`: `run` and `resume` are separate processes
- **Resilience:** `RetryPolicy` on LLM nodes; solver time limit
- **Graph introspection:** `python -m routing_copilot.cli diagram`

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: use your own key. Without one, it runs in offline mode.
cp .env.example .env   # then add ANTHROPIC_API_KEY

python -m routing_copilot.cli run "3 trucks, capacity 18, skip S7, compare distance vs balanced, 8 hours"
#  ⏸ Paused (clarify): demand is 63 pallets but the fleet holds 54
python -m routing_copilot.cli resume <thread_id> "use 5 trucks"
#  ⏸ Paused (approve): min_distance 243 mi / balanced 259 mi ...
python -m routing_copilot.cli resume <thread_id> approve
#  ✅ dispatched -> outputs/plan_<thread_id>.json
```

Other answers at the approval step: `approve:balanced`, `revise:skip S3 too`, `reject`.

### API keys
You bring your own key. It's read from your environment or a local `.env` (git-ignored).
With no key, an **offline mode** swaps the LLM for a deterministic rule-based parser so the
graph, tests and CI all run free. Set `ROUTING_COPILOT_MODEL` to use another provider
(for example `openai:gpt-4.1` after `pip install langchain-openai`).

## Tests

```bash
pytest -q
```
They run the real graph offline. They check parser cases, that every non-excluded stop is
served exactly once, that capacity and shift limits hold, the infeasible → clarify →
recover path, that revisions don't keep stale scenarios, and that a rejection never dispatches.

## Data

20 synthetic stops generated from a fixed seed (`data.py`). Travel time is straight-line
distance at 35 mph plus 15 min service per stop. A prototype, not a production router.

## Roadmap
- Real road distances (OSRM) and delivery time windows
- LLM eval set in LangSmith (request → expected spec)
- FastAPI + small web UI for the approval step; Postgres checkpointer
