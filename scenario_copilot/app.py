"""Web app: a scenario-settings screen with a copilot chat beside it.

    uvicorn scenario_copilot.app:app --port 8765

The chat never runs the optimizer. It proposes a settings change; the user applies it,
then presses Run scenario. The Run endpoint is plain code calling the optimizer.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from . import llm  # noqa: E402  (after load_dotenv so it sees the key)
from .data import CARRIERS, DATA_DIR, LANES, ORIGIN, SHIPMENTS  # noqa: E402
from .graph import build_graph  # noqa: E402
from .optimizer import optimize  # noqa: E402
from .state import ScenarioSettings  # noqa: E402

app = FastAPI(title="Scenario Copilot")
# In-memory checkpoints are fine for a demo; production would use a Postgres checkpointer.
graph = build_graph(InMemorySaver())
STATIC = Path(__file__).parent / "static"


class ChatIn(BaseModel):
    message: str
    settings: ScenarioSettings
    thread_id: str | None = None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/bootstrap")
def bootstrap():
    defaults = ScenarioSettings().model_dump()
    return {
        "mode": "offline keyword parser" if llm.offline() else llm.MODEL,
        "tracing": os.getenv("LANGSMITH_TRACING", "").lower() == "true",
        "origin": ORIGIN,
        "data_source": "sample data (fake)" if DATA_DIR.name == "sample_data" else DATA_DIR.name,
        "defaults": defaults,
        "lanes": [{"region": r, "miles": lane.miles, "im_contract": lane.im_contract}
                  for r, lane in LANES.items()],
        "shipments": [s.to_dict() for s in SHIPMENTS],
        "carriers": {mode: list(roster) for mode, roster in CARRIERS.items()},
        "baseline": optimize(defaults),
    }


@app.post("/api/run")
def run(settings: ScenarioSettings):
    return optimize(settings)


@app.post("/api/chat")
def chat(body: ChatIn):
    thread = body.thread_id or uuid.uuid4().hex[:8]
    # run_name / tags / metadata only matter if LangSmith tracing is on (see .env.example).
    # LangSmith groups traces with the same "thread_id" metadata into one conversation.
    config = {"configurable": {"thread_id": thread}, "run_name": "scenario-copilot",
              "tags": ["scenario-copilot", llm.MODEL if not llm.offline() else "offline"],
              "metadata": {"thread_id": thread}}
    paused = body.thread_id and graph.get_state(config).next
    try:
        if paused:   # we're mid-conversation: the message answers the pending interrupt
            result = graph.invoke(Command(resume=body.message), config)
        else:
            result = graph.invoke({"message": body.message, "settings": body.settings.model_dump()}, config)
    except Exception as e:  # e.g. model API down or key expired; keep the UI usable
        return {"thread_id": None, "type": "error",
                "text": f"The language model call failed ({type(e).__name__}). Nothing was changed."}

    if "__interrupt__" in result:
        return {"thread_id": thread, **result["__interrupt__"][0].value}
    return {"thread_id": None, "type": result["status"], "text": result.get("reply", ""),
            "settings": result.get("proposed"), "diff": result.get("diff")}
