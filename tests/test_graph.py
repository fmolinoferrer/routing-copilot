"""Offline evals: run the real graph with the rule-based parser (no API key needed)."""

import os

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

os.environ["ROUTING_COPILOT_OFFLINE"] = "1"

from routing_copilot.data import NETWORK  # noqa: E402
from routing_copilot.graph import build_graph  # noqa: E402
from routing_copilot.llm import _rule_based_parse  # noqa: E402

DEMAND = {s.id: s.demand for s in NETWORK}


@pytest.fixture
def graph(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # outputs/ goes to a temp dir
    return build_graph(InMemorySaver())


def cfg(t):
    return {"configurable": {"thread_id": t}}


# --- parser evals: request -> spec
@pytest.mark.parametrize("text, expected", [
    ("4 trucks, capacity 20, 9 hours", {"num_vehicles": 4, "vehicle_capacity": 20, "max_route_hours": 9.0}),
    ("skip S7 and exclude S12", {"excluded_stops": ["S7", "S12"]}),
    ("balance the work evenly", {"objectives": ["balanced"]}),
    ("3 trucks. Update: use 5 trucks", {"num_vehicles": 5}),
])
def test_parser(text, expected):
    spec = _rule_based_parse(text).model_dump()
    for k, v in expected.items():
        assert spec[k] == v


def test_happy_path_respects_constraints(graph):
    out = graph.invoke({"request": "5 trucks, capacity 18, skip S7, 8 hours"}, cfg("a"))
    assert out["__interrupt__"][0].value["type"] == "approve"
    assert len(out["scenarios"]) == 3                       # parallel fan-out ran
    out = graph.invoke(Command(resume="approve"), cfg("a"))
    plan = out["approved_plan"]
    served = [s for r in plan["routes"] for s in r["stops"]]
    assert "S7" not in served
    assert sorted(served) == sorted(s.id for s in NETWORK[1:] if s.id != "S7")
    for r in plan["routes"]:
        assert r["load"] == sum(DEMAND[s] for s in r["stops"]) <= 18
        assert r["minutes"] <= 8 * 60
    assert out["status"].startswith("dispatched")


def test_infeasible_request_asks_human_then_recovers(graph):
    out = graph.invoke({"request": "2 trucks, capacity 10"}, cfg("b"))
    intr = out["__interrupt__"][0].value
    assert intr["type"] == "clarify" and "infeasible" in intr["problems"][0]
    out = graph.invoke(Command(resume="use 6 trucks, capacity 18"), cfg("b"))
    assert out["__interrupt__"][0].value["type"] == "approve"


def test_revise_replans_without_stale_scenarios(graph):
    graph.invoke({"request": "5 trucks, capacity 18"}, cfg("c"))
    out = graph.invoke(Command(resume="revise:balance the work"), cfg("c"))
    assert [s["objective"] for s in out["scenarios"]] == ["balanced"]


def test_reject_ends_without_dispatch(graph):
    graph.invoke({"request": "5 trucks, capacity 18"}, cfg("d"))
    out = graph.invoke(Command(resume="reject"), cfg("d"))
    assert out["status"] == "rejected" and "approved_plan" not in out
