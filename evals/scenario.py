"""Eval set for the scenario copilot: does the language layer understand requests?

Each case is a request a planner might type, and what the copilot should do with it:
  asks          which clarifying questions it must ask (kinds, not wording)
  changes       if nothing is ambiguous: the exact settings it should propose
  out_of_scope  whether it should flag part of the request as something it can't do

The target runs the real code path (LLM interpret -> find_missing -> apply_delta) but skips
the interrupts, so one case = one model call. Scorers are plain code, no LLM-as-judge.

Add a case whenever the copilot gets something wrong in real use (LangSmith traces are a
good source). Then every prompt or model change gets checked against all of them.
"""

from __future__ import annotations

import re

from langchain_core.runnables import RunnableLambda

from scenario_copilot import llm
from scenario_copilot.graph import apply_delta, diff, find_missing
from scenario_copilot.state import ScenarioSettings

DATASET = "scenario-copilot-requests"

CASES: list[dict] = [
    # vague: the whole point of the copilot is to ask instead of guess
    {"message": "I want a model where I expand the shipment window by 2 days and allow intermodal",
     "asks": ["intermodal_rates", "window.direction", "window.target"]},
    {"message": "expand the delivery window by 2 days",
     "asks": ["window.direction"]},
    {"message": "loosen the windows a bit",
     "asks": ["window.days", "window.direction", "window.target"]},
    {"message": "let's try rail",
     "asks": ["intermodal_rates"]},
    {"message": "drop Acme Trucking",
     "asks": ["carrier"]},
    # clear: should go straight to a proposal with exactly these changes
    {"message": "give me 2 extra days late on delivery",
     "changes": {"delivery_late": 2}},
    {"message": "let pickups happen up to 3 days early",
     "changes": {"pickup_early": 3}},
    {"message": "widen pickup and delivery by 1 day both ways",
     "changes": {"pickup_early": 1, "pickup_late": 1, "delivery_early": 1, "delivery_late": 1}},
    {"message": "allow intermodal on spot rates",
     "changes": {"intermodal": True, "intermodal_rates": "spot"}},
    {"message": "turn on rail with contract and spot rates",
     "changes": {"intermodal": True, "intermodal_rates": "both"}},
    {"message": "allow up to 5 stops per truck",
     "changes": {"max_stops": 5}},
    {"message": "stop using XPO and Knight-Swift",
     "changes": {"excluded_carriers": ["XPO", "Knight-Swift"]}},
    # messy phrasing a keyword parser struggles with
    {"message": "can drop-offs run a couple days behind? also let the train in, negotiated rates only",
     "changes": {"delivery_late": 2, "intermodal": True}},
    {"message": "we don't want JB Hunt on the road this time, trucks only",
     "changes": {"excluded_carriers": ["J.B. Hunt"]}},
    # outside what the settings can express
    {"message": "only ship to Boston on Tuesdays",
     "out_of_scope": True},
]


def examples() -> list[dict]:
    """CASES as LangSmith examples: inputs / outputs (the reference answer)."""
    return [{"inputs": {"message": c["message"]},
             "outputs": {"asks": c.get("asks", []), "changes": c.get("changes", {}),
                         "out_of_scope": c.get("out_of_scope", False)}} for c in CASES]


def run_copilot(inputs: dict, config: dict | None = None) -> dict:
    """The target: one request in, what the copilot would do out.

    Wrapped in a runnable so a tracing `config` (e.g. Langfuse callbacks) reaches the model call.
    """
    return RunnableLambda(_run_copilot, name="scenario-copilot-eval").invoke(inputs, config or {})


def _run_copilot(inputs: dict) -> dict:
    settings = inputs.get("settings") or ScenarioSettings().model_dump()
    delta = llm.interpret(inputs["message"], settings)
    missing = find_missing(delta, settings)
    changes = {}
    if not missing:
        new, _ = apply_delta(settings, delta)
        changes = {d["field"]: d["after"] for d in diff(settings, new)}
    return {
        # "window.0.target" -> "window.target", "carrier:Acme" -> "carrier"
        "asks": sorted({re.sub(r"^window\.\d+\.", "window.", m).split(":")[0] for m in missing}),
        "changes": changes,
        "out_of_scope": bool(delta.get("out_of_scope")),
    }


# ------------------------------------------------------------------ scorers
# Plain functions of (outputs, reference_outputs). LangSmith calls them as-is; the Langfuse
# runner adapts them (see evals/run.py). Same cases, same scores on either service.

def asks_right_questions(outputs: dict, reference_outputs: dict) -> dict:
    """Asked about exactly the ambiguous parts: not fewer (guessing), not more (nagging)."""
    return {"key": "asks_right_questions", "score": outputs["asks"] == reference_outputs["asks"]}


def correct_changes(outputs: dict, reference_outputs: dict) -> dict:
    """Proposed exactly the expected settings change (empty when it should be asking)."""
    return {"key": "correct_changes", "score": outputs["changes"] == reference_outputs["changes"]}


def flags_out_of_scope(outputs: dict, reference_outputs: dict) -> dict:
    """Said so when the request can't be expressed, and didn't when it can."""
    return {"key": "flags_out_of_scope",
            "score": outputs["out_of_scope"] == reference_outputs["out_of_scope"]}


SCORERS = [asks_right_questions, correct_changes, flags_out_of_scope]
