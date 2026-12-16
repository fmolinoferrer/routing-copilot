"""The LangGraph layer for the scenario copilot.

    interpret -> check --(gaps)--> clarify (interrupt: ask) --> check ...
                       --(complete)--> propose (interrupt: show diff)
    propose --apply-->  END (settings updated; the user still presses Run)
            --cancel--> END
            --anything else--> interpret (treated as a revision of the pending change)

The LLM only reads language. Which questions get asked is decided here, in code, from
the gaps in the delta, so "expand the window by 2 days" ALWAYS asks pickup-or-delivery
and early-or-late, no matter how the model feels that day.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt

from . import llm
from .data import ALL_CARRIERS, CARRIERS, LANES
from .state import MAX_WINDOW_DAYS, ScenarioSettings, ScenarioState

LABELS = {
    "pickup_early": "Pickup window: days early",
    "pickup_late": "Pickup window: days late",
    "delivery_early": "Delivery window: days early",
    "delivery_late": "Delivery window: days late",
    "intermodal": "Intermodal",
    "intermodal_rates": "Intermodal rates",
    "max_stops": "Max stops per truck",
    "excluded_carriers": "Excluded carriers",
}
IM_CONTRACT_LANES = [r.split(",")[0] for r, lane in LANES.items() if lane.im_contract]


# ------------------------------------------------------------------ plain-code helpers

def find_missing(delta: dict, settings: dict) -> list[str]:
    """Which parts of the request are too vague to apply. Deterministic on purpose."""
    missing = []
    for i, w in enumerate(delta["window_changes"]):
        missing += [f"window.{i}.{k}" for k in ("target", "direction", "days") if w[k] is None]
    if delta.get("intermodal") and not delta.get("intermodal_rates") and not settings["intermodal"]:
        missing.append("intermodal_rates")
    for key in ("exclude_carriers", "include_carriers"):
        missing += [f"carrier:{c}" for c in delta.get(key, []) if c not in ALL_CARRIERS]
    return missing


def question_for(slot: str, delta: dict) -> str:
    if slot.startswith("window."):
        _, i, key = slot.split(".")
        w = delta["window_changes"][int(i)]
        by = f" by {w['days']} days" if w["days"] else ""
        return {
            "target": f"Which window should I widen{by}: pickup, delivery, or both?",
            "direction": "Should loads be allowed to move earlier, later, or both?",
            "days": "By how many days?",
        }[key]
    if slot.startswith("carrier:"):
        name = slot.split(":", 1)[1]
        return f"I don't have a carrier called \"{name}\". Which one did you mean? ({', '.join(ALL_CARRIERS)})"
    return (f"For intermodal, should the model use contract rates, spot rates, or both? "
            + (f"(We only hold contract rail rates on {', '.join(IM_CONTRACT_LANES)}.)" if IM_CONTRACT_LANES
               else "(No lane has a contract rail rate, so contract-only means no rail.)"))


def apply_delta(settings: dict, delta: dict) -> tuple[dict, list[str]]:
    new, notes = dict(settings), []
    for w in delta["window_changes"]:
        targets = ["pickup", "delivery"] if w["target"] == "both" else [w["target"]]
        dirs = ["early", "late"] if w["direction"] == "both" else [w["direction"]]
        for t in targets:
            for d in dirs:
                key = f"{t}_{d}"
                value = new[key] + w["days"] if w["action"] == "expand" else w["days"]
                if value > MAX_WINDOW_DAYS:
                    notes.append(f"{LABELS[key]} capped at {MAX_WINDOW_DAYS} days.")
                new[key] = min(value, MAX_WINDOW_DAYS)
    for key in ("intermodal", "intermodal_rates", "max_stops"):
        if delta.get(key) is not None:
            new[key] = delta[key]
    excluded = [c for c in new["excluded_carriers"] if c not in delta.get("include_carriers", [])]
    excluded += [c for c in delta.get("exclude_carriers", []) if c in ALL_CARRIERS and c not in excluded]
    new["excluded_carriers"] = [c for c in ALL_CARRIERS if c in excluded]   # roster order, stable diffs
    for mode, roster in CARRIERS.items():
        if all(c in excluded for c in roster):
            notes.append(f"Every {mode} carrier is excluded, so the scenario can't use {mode}.")
    notes += [f"No setting covers: \"{x}\"" for x in delta.get("out_of_scope", [])]
    return ScenarioSettings(**new).model_dump(), notes   # re-validated against the form's rules


def diff(before: dict, after: dict) -> list[dict]:
    return [{"field": k, "label": LABELS[k], "before": before[k], "after": after[k]}
            for k in LABELS if before[k] != after[k]]


# ------------------------------------------------------------------ nodes

def interpret(state: ScenarioState) -> dict:
    prior = state.get("delta") if state.get("status") == "revising" else None
    return {"delta": llm.interpret(state["message"], state["settings"], prior), "status": "working"}


def check(state: ScenarioState) -> dict:
    return {"missing": find_missing(state["delta"], state["settings"])}


def route_after_check(state: ScenarioState) -> str:
    return "clarify" if state["missing"] else "propose"


def clarify(state: ScenarioState) -> Command:
    questions = [question_for(s, state["delta"]) for s in state["missing"]]
    answer = interrupt({"type": "question", "questions": questions})   # pauses; state is checkpointed
    delta = llm.fill_answers(state["delta"], questions, str(answer), state["settings"])
    return Command(goto="check", update={"delta": delta})


def propose(state: ScenarioState) -> Command:
    proposed, notes = apply_delta(state["settings"], state["delta"])
    changes = diff(state["settings"], proposed)
    if not changes:
        msg = "I couldn't match that to a scenario setting, so nothing changed."
        if notes:
            msg += " " + " ".join(notes)
        return Command(goto=END, update={"status": "no_change", "reply": msg})
    raw = str(interrupt({"type": "proposal", "diff": changes, "notes": notes})).strip()
    reply = raw.lower()
    if reply in ("apply", "approve", "yes", "y", "ok"):
        return Command(goto=END, update={"proposed": proposed, "diff": changes, "status": "applied",
                                         "reply": "Applied to the scenario. Press Run scenario to see the impact."})
    if reply in ("cancel", "no", "reject"):
        return Command(goto=END, update={"status": "cancelled", "reply": "Cancelled. Nothing changed."})
    return Command(goto="interpret", update={"message": raw, "status": "revising"})


# ------------------------------------------------------------------ wiring

def build_graph(checkpointer=None):
    g = StateGraph(ScenarioState)
    g.add_node("interpret", interpret, retry_policy=RetryPolicy(max_attempts=3))
    g.add_node("check", check)
    g.add_node("clarify", clarify, destinations=("check",))
    g.add_node("propose", propose, destinations=("interpret", END))
    g.add_edge(START, "interpret")
    g.add_edge("interpret", "check")
    g.add_conditional_edges("check", route_after_check, ["clarify", "propose"])
    return g.compile(checkpointer=checkpointer)
