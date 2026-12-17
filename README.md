# Routing Copilot — LangGraph human-in-the-loop demos for logistics

> **What this repo is (and isn't).** A very bare-bones starting point for putting an LLM in
> front of an optimization engine with **LangChain** (language → typed constraints) and
> **LangGraph** (clarify, approve, resume). Fork it, pick your own language model, plug in your
> own shipments, and take it from there. The optimizers here are **deliberately rudimentary, bare-bones
> stand-ins**, a greedy heuristic and a small OR-Tools model, so the demo runs anywhere.
> They are not the point and are not production optimization engines. In a real deployment,
> the solver node would call your existing engine's API instead.
> All shipments, customers and rates are fake. Carrier names are real public companies;
> their rates here are made up.

This repo has two demos:

1. **Scenario copilot (web app):** an analyst describes a what-if scenario in plain English.
   The copilot asks about anything ambiguous, shows the exact settings change, and the analyst
   applies it and runs the model.
2. **Routing copilot (CLI):** a dispatcher's request becomes truck routes, with a feasibility
   check and human approval before dispatch.

## 1. Scenario copilot

> "I want a model where I expand the shipment window by 2 days and allow intermodal."

That request is ambiguous in ways that change the answer: pickup or delivery window? Early,
late, or both? Contract or spot rail rates? The copilot asks, then proposes a diff:

```
Copilot: A few quick questions before I change anything:
  1. Which window should I widen by 2 days: pickup, delivery, or both?
  2. Should loads be allowed to move earlier, later, or both?
  3. For intermodal, should the model use contract rates, spot rates, or both?
     (We only hold contract rail rates on Chicago, Dallas.)
You:     both windows, later only, contract
Copilot: Here's the change I'd make:
           Pickup window: days late     0 → 2
           Delivery window: days late   0 → 2
           Intermodal                 Off → On          [Apply] [Cancel]
```

The analyst applies it, presses **Run scenario**, and sees the cost impact versus the current
policy. On the sample data that run goes from $40.6k to $29.2k.

### How it works

```mermaid
graph LR
  interpret["interpret<br/>(LLM → ScenarioDelta)"] --> check["check<br/>(plain code: what's missing?)"]
  check -- gaps --> clarify["clarify<br/>⏸ interrupt: ask"] --> check
  check -- complete --> propose["propose<br/>⏸ interrupt: show diff"]
  propose -- apply --> done([settings updated])
  propose -- correction --> interpret
```

| Layer | File | Role |
|---|---|---|
| **LangChain** | `scenario_copilot/llm.py` | `with_structured_output(ScenarioDelta)`: the model returns a typed *change* to the form, leaving anything the user didn't say as `null`. It's told never to guess. |
| **LangGraph** | `scenario_copilot/graph.py` | `interrupt()` to ask questions and to wait for approval; `Command(goto=...)` for the clarify loop and revisions; checkpointed state per conversation thread. |
| **Plain code** | `find_missing`, `apply_delta` | Decides **which questions to ask** (deterministic and unit-tested), applies the change, re-validates against the form's rules. |
| **Optimizer** | `scenario_copilot/optimizer.py` | ⚠️ A bare-bones greedy consolidation heuristic (~150 lines): LTL vs. truckload vs. intermodal, time windows, stop limits, carrier exclusions. A placeholder for a real engine. |

Key design choice: the LLM only reads language. **Code decides what is ambiguous**, so
"expand the window by 2 days" always triggers the pickup/delivery and early/late questions.
The copilot never runs the model; the user does.

### Run it

```bash
git clone https://github.com/<you>/routing-copilot && cd routing-copilot   # or your fork
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then edit .env (see below); optional
uvicorn scenario_copilot.app:app --port 8765
# open http://localhost:8765
```

With no key it uses an offline keyword parser, so it still demos end to end. The header
badge shows which model (or offline mode) is in use.

### Make it yours

This is meant as a starting point, not a product. The three things you'll most likely change:

**1. Your language model and key.** Everything goes in `.env`, which is git-ignored:

```bash
ROUTING_COPILOT_MODEL=anthropic:claude-sonnet-5-5   # any LangChain "provider:model"
ANTHROPIC_API_KEY=sk-ant-...                        # the key for that provider
```

| Provider | `ROUTING_COPILOT_MODEL` example | Key in `.env` | Extra install |
|---|---|---|---|
| Anthropic | `anthropic:claude-sonnet-5-5` | `ANTHROPIC_API_KEY` | (included) |
| OpenAI | `openai:gpt-4.1` | `OPENAI_API_KEY` | `pip install langchain-openai` |
| Google | `google_genai:gemini-2.5-pro` | `GOOGLE_API_KEY` | `pip install langchain-google-genai` |
| Ollama (local) | `ollama:llama3.1` | none | `pip install langchain-ollama` |

Anthropic is the only one tested live. The model must support structured output
(`with_structured_output(..., method="json_schema")`). Another provider not in the table?
Add its key's env var to `PROVIDER_KEYS` in `scenario_copilot/llm.py`.

**2. Your own data.** The app reads three CSV files. Copy `scenario_copilot/sample_data/`,
replace the rows, and point the app at your folder:

```bash
ROUTING_COPILOT_DATA_DIR=my_data
```

| File | Columns |
|---|---|
| `lanes.csv` | `origin, destination, miles, intermodal_contract` (yes/no) |
| `shipments.csv` | `id, customer, destination, pallets, weight_lbs, pickup_date, delivery_date` (YYYY-MM-DD) |
| `carriers.csv` | `mode` (LTL / TL / IM), `carrier`, `rate_multiplier` (1.00 = base price) |

Kept simple on purpose: one origin, and every shipment's destination must be a row in
`lanes.csv`. The loader says which row is wrong if not. Don't commit real customer data to a
public fork: put your folder in `.gitignore`.

**3. Your own optimizer.** `optimize(settings) -> result` in `scenario_copilot/optimizer.py` is
the only thing the app calls to run a scenario. Replace its body with a call to your real
engine (an API, a solver model, a queue) and keep the return shape the UI reads, or change
the UI to match. The LangChain and LangGraph layers don't need to change.

Adding a setting (say, "max transit days") means adding it to `ScenarioSettings` and
`ScenarioDelta` in `state.py`, to `apply_delta` / `find_missing` in `graph.py` if it can be
ambiguous, to the prompt in `llm.py`, and to the form in `static/index.html`.

### See what it's doing: tracing with LangSmith or Langfuse (optional)

Pick either service, or both. Each one turns on when its keys are in `.env`, with no code
changes. Every conversation then shows up as one session: each graph node (interpret →
check → clarify → propose), the exact prompt and structured output of every model call,
latency, token cost, and where an interrupt paused the run.

| | LangSmith | Langfuse |
|---|---|---|
| What it is | LangChain's own hosted service | Open-source; hosted cloud or self-host |
| Keys in `.env` | `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` (+ `LANGFUSE_BASE_URL`) |
| Where to get them | smith.langchain.com → Settings → API Keys | Langfuse project → Settings → API Keys |
| How it hooks in | LangChain reports to it automatically | We attach Langfuse's LangChain callback handler |
| Conversation grouping | `thread_id` metadata → Threads | `langfuse_session_id` → Sessions |

All of this lives in `scenario_copilot/tracing.py` (~60 lines), which the web app, CLI and
evals share. Runs are named `scenario-copilot` / `routing-copilot` and tagged with the model.
The header badge and the CLI banner say which service is on. Leave both off and nothing is
sent anywhere; tests and CI never trace. Traces include your prompts and data, so check what
you're allowed to send before tracing real shipments. Self-hosted Langfuse keeps everything on
your own servers.

### Test the language layer: evals on LangSmith or Langfuse (optional)

Unit tests check the code; evals check whether the **model** understands planners.
`evals/scenario.py` holds 15 requests and what the copilot should do with each: which
clarifying questions to ask, or exactly which settings to propose, or that the request is
out of scope. Scoring is plain code (no LLM judge): asked the right questions, proposed the
right change, flagged out-of-scope correctly.

```bash
python -m evals.run                       # every service with keys in .env; local table if none
python -m evals.run --backend local       # PASS/FAIL per request, nothing uploaded
python -m evals.run --backend langsmith   # LangSmith dataset + experiment
python -m evals.run --backend langfuse    # Langfuse dataset + experiment
pytest --llm                              # same cases as pytest tests (uses API credits)
```

Current results: the offline keyword parser passes 10/15 and `claude-sonnet-5-5` passes
15/15. The misses are the messy ones ("can drop-offs run a couple days behind?").

On either service, the cases are uploaded as the dataset `scenario-copilot-requests`, and each
run becomes an experiment named after the model. Run it with two models, or before and after
a prompt change, and compare them side by side. The same cases and scorers run on both
services, so you can switch without rewriting anything. When the copilot gets something wrong
in real use, find the request in your traces and add it to `CASES`; the next run uploads it.
A plain `pytest` never calls a model; the live tests only run with `--llm`.

### Live LLM notes
- Verified with `anthropic:claude-sonnet-5-5`. Current Claude models reject a non-default
  `temperature`, so the code no longer sets `temperature=0` (this was the first live-test fix).
- The chat input locks while the model is thinking. A slow reply could otherwise let an answer
  start a new conversation.

## 2. Routing copilot (CLI)

A dispatcher types a request in plain English:

> "4 trucks, 18 pallets each, skip S7, compare cheapest vs. balanced, keep shifts under 8 hours"

The copilot turns it into a structured spec, checks that it's possible, solves several
routing scenarios **in parallel** with Google OR-Tools, recommends one, and **pauses for a
human to approve** before anything is dispatched. Runs can pause and resume across
processes because every step is checkpointed to SQLite.

**Design principle:** the LLM handles language only (understanding the request, explaining
the result). Routes come from a real solver, constraints are checked by plain code, and a
human makes the final call.

### The graph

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

### LangChain vs. LangGraph in this repo

| Layer | File | What it does here |
|---|---|---|
| **LangChain** | `routing_copilot/llm.py` | `init_chat_model(...)` + `with_structured_output(RouteSpec)` turns free text into a validated Pydantic object; a second call writes the plan explanation. Provider-agnostic: change one env var to switch models. |
| **LangGraph** | `routing_copilot/graph.py` | Typed shared state, conditional edges, a bounded repair loop, parallel fan-out with `Send`, a custom reducer to merge branch results, `interrupt()` + `Command(resume=...)` for human approval, `RetryPolicy` on LLM nodes, SQLite checkpointing. |
| **Plain Python** | `solver.py`, `validate_spec` | OR-Tools capacitated VRP with shift-length limits; deterministic feasibility checks. |

Why not just `create_agent`? A free-running tool loop lets the model decide when it's done.
For a dispatch plan you want fixed checkpoints: validate before solving, and never dispatch
without a human. An explicit `StateGraph` enforces that.

### LangGraph features shown

- **Typed state + custom reducer:** `CopilotState`, `merge_scenarios` (merges parallel results, resets on re-plan)
- **Conditional routing + bounded loop:** `route_after_validation` (repair loop capped at 3 attempts)
- **Map-style parallelism:** `Send("solve_scenario", ...)` per objective
- **Human-in-the-loop:** `interrupt()` in 3 places; resume with `Command(resume=...)`
- **Control flow from nodes:** `Command(goto=..., update=...)`
- **Durability:** `SqliteSaver`: `run` and `resume` are separate processes
- **Resilience:** `RetryPolicy` on LLM nodes; solver time limit
- **Graph introspection:** `python -m routing_copilot.cli diagram`

### Quick start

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

#### API keys
Same as the web app: choose a model with `ROUTING_COPILOT_MODEL` and put that provider's key
in `.env` (see [Make it yours](#make-it-yours)). With no key, an **offline mode** swaps the LLM
for a deterministic rule-based parser so the graph, tests and CI all run free.

### Tests

```bash
pytest -q
```
They run the real graph offline. They check parser cases, that every non-excluded stop is
served exactly once, that capacity and shift limits hold, the infeasible → clarify →
recover path, that revisions don't keep stale scenarios, and that a rejection never dispatches.

### Data

20 synthetic stops generated from a fixed seed (`data.py`). Travel time is straight-line
distance at 35 mph plus 15 min service per stop. A prototype, not a production router.

### Roadmap
- Real road distances (OSRM) and delivery time windows
- LangSmith evals for the CLI copilot too (the scenario copilot has them)
- FastAPI + small web UI for the approval step; Postgres checkpointer
