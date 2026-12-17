# CLAUDE.md — handoff for Claude Code

> **Kickoff prompt to paste into Claude Code (run `claude` inside this folder):**
> Read CLAUDE.md, run the tests, then publish this to my GitHub as a public repo named
> routing-copilot. Make sure .env and *.sqlite aren't tracked. After that, walk me
> through the live LLM smoke test with my own key.

## What this project is
A public portfolio repo showing hands-on LangGraph + LangChain experience. It's a
"routing copilot": plain-English dispatch request → structured spec (LangChain structured
output) → validation → parallel OR-Tools VRP scenarios (LangGraph `Send`) → human approval
(`interrupt`) → explanation → dispatch JSON. State is checkpointed to SQLite so runs
pause and resume across processes. See README.md for the architecture.

**Audience:** hiring managers and engineers skimming GitHub. Code should stay small,
readable, and commented where a LangGraph concept is being shown.

## Current status (prototype, working)
- `pytest -q` → 8 passing, offline (no API key).
- CLI flow verified end to end offline: run → clarify interrupt → resume → approve interrupt → dispatch.
- **Not yet verified with a real LLM.** The online path builds (`ChatAnthropic`,
  `with_structured_output(RouteSpec, method="json_schema")`) but has never made a live call.

## Commands
```bash
pip install -r requirements.txt
pytest -q
python -m routing_copilot.cli run "<request>"
python -m routing_copilot.cli resume <thread_id> "<answer>"
python -m routing_copilot.cli show <thread_id>
python -m routing_copilot.cli diagram
```

## Layout
- `routing_copilot/state.py`: `RouteSpec` (LLM output schema), `CopilotState`, `merge_scenarios` reducer
- `routing_copilot/llm.py`: **all LangChain code**; offline fallback `_rule_based_parse`
- `routing_copilot/graph.py`: **all LangGraph code**: nodes, routing functions, `build_graph()`
- `routing_copilot/solver.py`: OR-Tools CVRP (3 objectives)
- `routing_copilot/data.py`: seeded synthetic network (DEPOT + S1..S20)
- `routing_copilot/cli.py`: SqliteSaver + serializer allow-list, run/resume/show/diagram
- `tests/test_graph.py`: offline evals using `InMemorySaver`
- `scenario_copilot/`: web demo (FastAPI + one HTML page). Same split: `llm.py` (LangChain),
  `graph.py` (LangGraph), `optimizer.py` (bare-bones heuristic, no LLM), `data.py` (loads lanes/shipments/carriers CSVs from `sample_data/` or `ROUTING_COPILOT_DATA_DIR`; sample orders are fake,
  real carrier names with fake rates), `app.py` (endpoints). Tests in `tests/test_scenario.py`.
  Run: `uvicorn scenario_copilot.app:app --port 8765`
- `evals/`: eval set for the scenario copilot's language layer (`scenario.py`: cases, target,
  scorers; `run.py`: LangSmith or Langfuse experiment, or a local table). `pytest --llm` runs the cases live;
  plain `pytest` never calls a model. Add a case for every real misunderstanding.
- `scenario_copilot/tracing.py`: optional LangSmith and/or Langfuse tracing, enabled by keys in `.env`.
  Web app, CLI and evals all build their run config through `tracing.run_config()`.

## Rules
- **Never commit secrets.** Keys come only from the user's env or `.env` (git-ignored).
  Don't hardcode keys, don't print them, don't add them to CI. CI runs with
  `ROUTING_COPILOT_OFFLINE=1`.
- Keep the split: LLM code only in `llm.py`, graph wiring only in `graph.py`; the solver never calls an LLM.
- Every new graph behavior gets an offline test.
- Custom types stored in state must be added to the `allowed_msgpack_modules` list in `cli.py`.
- Node `timeout=` only works on async nodes in this LangGraph version; don't add it to sync nodes.
- No proprietary or employer data. The dataset stays synthetic.

## First session: tasks in order
1. `pytest -q` to confirm a green baseline.
2. **Publish to GitHub:** `git init`, first commit, then
   `gh repo create routing-copilot --public --source=. --push`
   (ask the user to confirm the repo name and public visibility first). Check that
   `.env`, `*.sqlite` and `outputs/` are not tracked.
3. Confirm the GitHub Actions `tests` workflow passes on the first push.
4. **Live LLM smoke test** (the user's own key in `.env`): run the README example and a
   messy request like "we're short a truck today, skip S3 and S7, keep it fair".
   Fix prompt or schema issues; record what changed in the README.
5. Add a few online eval cases marked `@pytest.mark.llm`, skipped unless `ANTHROPIC_API_KEY` is set.

## Nice-to-have (only if asked)
- Record a 60-second terminal demo (asciinema or vhs) and embed it in the README
- FastAPI endpoint + minimal approval UI; Postgres checkpointer
- Real road distances (OSRM), delivery time windows
- LangSmith tracing (env vars only; document in README)
