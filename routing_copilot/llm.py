"""The LangChain layer: everything that talks to a language model lives here.

Two jobs only:
  1. parse_request  - plain English -> RouteSpec (structured output)
  2. explain_plan   - chosen plan -> short dispatcher-friendly summary

If ANTHROPIC_API_KEY is not set (or ROUTING_COPILOT_OFFLINE=1), a deterministic
rule-based fallback is used so the graph, tests and CI run without a key.
"""

from __future__ import annotations

import os
import re

from .state import RouteSpec, Scenario

MODEL = os.getenv("ROUTING_COPILOT_MODEL", "anthropic:claude-sonnet-5-5")


def offline() -> bool:
    return os.getenv("ROUTING_COPILOT_OFFLINE") == "1" or not os.getenv("ANTHROPIC_API_KEY")


def _chat():
    # Imported lazily so offline mode never needs provider packages configured.
    from langchain.chat_models import init_chat_model

    return init_chat_model(MODEL, temperature=0)


# ---------------------------------------------------------------- parsing

PARSE_PROMPT = """You convert a dispatcher's routing request into a RouteSpec.
Stops are named DEPOT and S1..S20. Use defaults for anything not mentioned.
Only include objectives the user asked to compare; if they did not say, include all three.

Request: {request}
{feedback}"""


def parse_request(request: str, feedback: list[str] | None = None) -> RouteSpec:
    if offline():
        return _rule_based_parse(request)
    fb = ""
    if feedback:
        fb = "Your previous attempt had these problems, fix them:\n- " + "\n- ".join(feedback)
    structured = _chat().with_structured_output(RouteSpec, method="json_schema")
    return structured.invoke(PARSE_PROMPT.format(request=request, feedback=fb))


def _rule_based_parse(text: str) -> RouteSpec:
    t = text.lower()
    kw: dict = {}

    def last(pattern: str):
        # Later mentions win, so "3 trucks ... Update: use 5 trucks" -> 5.
        found = re.findall(pattern, t)
        return found[-1] if found else None

    if v := last(r"(\d+)\s*(?:trucks?|vehicles?|vans?)"):
        kw["num_vehicles"] = int(v)
    if v := last(r"(?:capacity|hold|holds|carry)\D{0,15}(\d+)"):
        kw["vehicle_capacity"] = int(v)
    if v := last(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)\b"):
        kw["max_route_hours"] = float(v)
    kw["excluded_stops"] = [s.upper() for s in re.findall(r"\bs\d+\b", t)
                            if re.search(rf"(skip|exclude|without|except|closed)[^.]*\b{s}\b", t)]
    objs = []
    if re.search(r"distance|miles|cheapest|shortest", t):
        objs.append("min_distance")
    if re.search(r"balanc|even|fair", t):
        objs.append("balanced")
    if re.search(r"fewest|fewer trucks|min(imi[sz]e)? (trucks|vehicles)", t):
        objs.append("min_vehicles")
    if objs:
        kw["objectives"] = objs
    return RouteSpec(**kw)


# ---------------------------------------------------------------- explaining

EXPLAIN_PROMPT = """You are a dispatch assistant. In 3-4 short sentences, explain this
approved routing plan to a dispatcher: how many trucks, total miles, the longest
shift, and one trade-off versus the other scenarios. No preamble.

Approved plan: {plan}
Other scenarios: {others}"""


def explain_plan(plan: Scenario, others: list[Scenario]) -> str:
    if offline():
        hrs = plan["longest_route_minutes"] / 60
        return (
            f"Approved the '{plan['objective']}' plan: {plan['vehicles_used']} trucks, "
            f"{plan['total_miles']} total miles, longest shift {hrs:.1f} h. "
            + "; ".join(
                f"'{o['objective']}' would use {o['vehicles_used']} trucks / {o['total_miles']} mi"
                for o in others if o["feasible"]
            )
            + "."
        )
    summary = lambda s: {k: s[k] for k in ("objective", "vehicles_used", "total_miles", "longest_route_minutes")}
    msg = _chat().invoke(EXPLAIN_PROMPT.format(plan=summary(plan), others=[summary(o) for o in others]))
    return msg.content if isinstance(msg.content, str) else str(msg.content)
