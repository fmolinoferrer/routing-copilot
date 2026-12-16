"""The LangGraph layer: the workflow, its branching, and its memory.

    parse_request -> validate_spec --(schema problem, retries left)--> parse_request
                                   --(infeasible)--> ask_clarification (interrupt) -> parse_request
                                   --(ok)--> fan out with Send -> solve_scenario x N (parallel)
    solve_scenario x N -> compare -> human_approval (interrupt)
    human_approval --approve--> explain -> dispatch -> END
                   --revise---> parse_request (with the new instruction)
                   --reject---> END
"""

from __future__ import annotations

import json
from pathlib import Path

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, Send, interrupt

from . import llm
from .data import NETWORK, STOP_IDS
from .solver import solve
from .state import RESET, CopilotState

MAX_PARSE_ATTEMPTS = 3
OUTPUT_DIR = Path("outputs")


# ------------------------------------------------------------------ nodes

def parse_request(state: CopilotState) -> dict:
    spec = llm.parse_request(state["request"], state.get("validation_errors"))
    return {"spec": spec, "parse_attempts": state.get("parse_attempts", 0) + 1,
            "validation_errors": [], "scenarios": RESET}


def validate_spec(state: CopilotState) -> dict:
    spec = state["spec"]
    errors = []
    unknown = [s for s in spec.excluded_stops if s not in STOP_IDS or s == "DEPOT"]
    if unknown:
        errors.append(f"schema: unknown stop ids {unknown}")
    served = [s for s in NETWORK[1:] if s.id not in spec.excluded_stops]
    demand = sum(s.demand for s in served)
    fleet = spec.num_vehicles * spec.vehicle_capacity
    if demand > fleet:
        errors.append(f"infeasible: demand is {demand} pallets but the fleet holds {fleet} "
                      f"({spec.num_vehicles} trucks x {spec.vehicle_capacity})")
    biggest = max((s.demand for s in served), default=0)
    if biggest > spec.vehicle_capacity:
        errors.append(f"infeasible: a single stop needs {biggest} pallets, more than one truck holds")
    return {"validation_errors": errors}


def route_after_validation(state: CopilotState):
    errors = state["validation_errors"]
    if not errors:
        # Send API: one parallel solver branch per objective.
        return [Send("solve_scenario", {"spec": state["spec"], "objective": o})
                for o in state["spec"].objectives]
    if any(e.startswith("infeasible") for e in errors):
        return "ask_clarification"
    if state["parse_attempts"] < MAX_PARSE_ATTEMPTS:
        return "parse_request"          # LLM repair loop: errors are fed back into the prompt
    return "ask_clarification"


def ask_clarification(state: CopilotState) -> Command:
    answer = interrupt({"type": "clarify", "problems": state["validation_errors"],
                        "question": "The request can't be planned as stated. What should change?"})
    return Command(goto="parse_request",
                   update={"request": f"{state['request']}. Update: {answer}",
                           "parse_attempts": 0, "validation_errors": []})


def solve_scenario(payload: dict) -> dict:
    # Receives the Send payload, not the full state. Returns a list that the
    # `operator.add` reducer merges with the other parallel branches.
    return {"scenarios": [solve(payload["spec"], payload["objective"])]}


def compare(state: CopilotState) -> dict:
    feasible = [s for s in state["scenarios"] if s["feasible"]]
    if not feasible:
        return {"recommended": "", "status": "no_feasible_plan"}
    # Simple, explainable scoring: miles, plus a penalty per hour of the longest shift.
    best = min(feasible, key=lambda s: s["total_miles"] + 10 * s["longest_route_minutes"] / 60)
    return {"recommended": best["objective"]}


def route_after_compare(state: CopilotState) -> str:
    return "human_approval" if state.get("recommended") else "ask_clarification_nofeasible"


def ask_clarification_nofeasible(state: CopilotState) -> Command:
    answer = interrupt({"type": "clarify",
                        "problems": ["solver found no feasible plan (likely shift length too short)"],
                        "question": "Relax a constraint? e.g. 'allow 10 hours' or 'use 6 trucks'"})
    return Command(goto="parse_request",
                   update={"request": f"{state['request']}. Update: {answer}", "parse_attempts": 0})


def human_approval(state: CopilotState) -> Command:
    table = [{k: s[k] for k in ("objective", "vehicles_used", "total_miles", "longest_route_minutes")}
             for s in state["scenarios"] if s["feasible"]]
    reply = interrupt({"type": "approve", "recommended": state["recommended"], "scenarios": table,
                       "question": "approve | approve:<objective> | revise:<instruction> | reject"})
    reply = str(reply).strip()
    if reply.startswith("approve"):
        choice = reply.split(":", 1)[1].strip() if ":" in reply else state["recommended"]
        plan = next((s for s in state["scenarios"] if s["objective"] == choice and s["feasible"]), None)
        if plan is None:
            # Unknown choice: ask again rather than guess.
            return Command(goto="human_approval")
        return Command(goto="explain", update={"decision": "approve", "approved_plan": plan})
    if reply.startswith("revise:"):
        return Command(goto="parse_request",
                       update={"request": f"{state['request']}. Update: {reply[7:].strip()}",
                               "parse_attempts": 0})
    return Command(goto=END, update={"decision": "reject", "status": "rejected"})


def explain(state: CopilotState) -> dict:
    others = [s for s in state["scenarios"] if s["objective"] != state["approved_plan"]["objective"]]
    return {"explanation": llm.explain_plan(state["approved_plan"], others)}


def dispatch(state: CopilotState, config) -> dict:
    OUTPUT_DIR.mkdir(exist_ok=True)
    thread = config["configurable"]["thread_id"]
    path = OUTPUT_DIR / f"plan_{thread}.json"
    path.write_text(json.dumps({"request": state["request"], "plan": state["approved_plan"],
                                "explanation": state["explanation"]}, indent=2))
    return {"status": f"dispatched -> {path}"}


# ------------------------------------------------------------------ wiring

def build_graph(checkpointer=None):
    g = StateGraph(CopilotState)
    llm_retry = RetryPolicy(max_attempts=3)   # transient API errors on LLM nodes

    g.add_node("parse_request", parse_request, retry_policy=llm_retry)
    g.add_node("validate_spec", validate_spec)
    g.add_node("ask_clarification", ask_clarification, destinations=("parse_request",))
    # The solver enforces its own time limit (LangGraph node timeouts need async nodes).
    g.add_node("solve_scenario", solve_scenario)
    g.add_node("compare", compare)
    g.add_node("ask_clarification_nofeasible", ask_clarification_nofeasible,
               destinations=("parse_request",))
    g.add_node("human_approval", human_approval,
               destinations=("explain", "parse_request", "human_approval", END))
    g.add_node("explain", explain, retry_policy=llm_retry)
    g.add_node("dispatch", dispatch)

    g.add_edge(START, "parse_request")
    g.add_edge("parse_request", "validate_spec")
    g.add_conditional_edges("validate_spec", route_after_validation,
                            ["solve_scenario", "parse_request", "ask_clarification"])
    g.add_edge("solve_scenario", "compare")
    g.add_conditional_edges("compare", route_after_compare,
                            ["human_approval", "ask_clarification_nofeasible"])
    g.add_edge("explain", "dispatch")
    g.add_edge("dispatch", END)
    return g.compile(checkpointer=checkpointer)
