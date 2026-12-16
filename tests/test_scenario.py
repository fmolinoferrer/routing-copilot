"""Offline evals for the scenario copilot (no API key): optimizer behaviour + the clarify/approve graph."""

import os

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

os.environ["ROUTING_COPILOT_OFFLINE"] = "1"

from scenario_copilot.graph import build_graph, find_missing  # noqa: E402
from scenario_copilot.optimizer import optimize  # noqa: E402
from scenario_copilot.state import ScenarioSettings  # noqa: E402

DEFAULTS = ScenarioSettings().model_dump()


# --- optimizer: settings must actually move the result
def test_every_order_shipped_exactly_once():
    for s in [{}, {"delivery_late": 2, "intermodal": True}, {"pickup_late": 3, "delivery_late": 3, "max_stops": 6}]:
        ids = [i for load in optimize(s)["plan"] for i in load["shipments"]]
        assert len(ids) == len(set(ids)) == 42


def test_flexibility_and_intermodal_reduce_cost():
    base = optimize({})["total_cost"]
    windows = optimize({"pickup_late": 2, "delivery_late": 2})["total_cost"]
    rail = optimize({"delivery_late": 2, "intermodal": True})["total_cost"]
    assert windows < base and rail < base


def test_contract_rail_beats_spot_where_contracts_exist():
    contract = optimize({"delivery_late": 2, "intermodal": True, "intermodal_rates": "contract"})
    spot = optimize({"delivery_late": 2, "intermodal": True, "intermodal_rates": "spot"})
    assert contract["total_cost"] < spot["total_cost"]


# --- deterministic ambiguity detection
def test_vague_window_and_intermodal_are_flagged():
    delta = {"window_changes": [{"target": None, "direction": None, "days": 2, "action": "expand"}],
             "intermodal": True, "intermodal_rates": None, "max_stops": None, "out_of_scope": []}
    assert find_missing(delta, DEFAULTS) == ["window.0.target", "window.0.direction", "intermodal_rates"]


# --- graph: ask -> answer -> diff -> apply
@pytest.fixture
def graph():
    return build_graph(InMemorySaver())


def cfg(t):
    return {"configurable": {"thread_id": t}}


def test_vague_request_asks_then_proposes_then_applies(graph):
    out = graph.invoke({"message": "Expand the shipment window by 2 days and allow intermodal",
                        "settings": DEFAULTS}, cfg("a"))
    q = out["__interrupt__"][0].value
    assert q["type"] == "question" and len(q["questions"]) == 3

    out = graph.invoke(Command(resume="delivery, late only, contract"), cfg("a"))
    p = out["__interrupt__"][0].value
    assert p["type"] == "proposal"
    assert {d["field"]: d["after"] for d in p["diff"]} == {"delivery_late": 2, "intermodal": True}

    out = graph.invoke(Command(resume="apply"), cfg("a"))
    assert out["status"] == "applied" and out["proposed"]["delivery_late"] == 2


def test_clear_request_skips_questions(graph):
    out = graph.invoke({"message": "Let deliveries arrive up to 2 days late and use rail on spot rates",
                        "settings": DEFAULTS}, cfg("b"))
    assert out["__interrupt__"][0].value["type"] == "proposal"


def test_cancel_changes_nothing(graph):
    graph.invoke({"message": "allow 5 stops per truck", "settings": DEFAULTS}, cfg("c"))
    out = graph.invoke(Command(resume="cancel"), cfg("c"))
    assert out["status"] == "cancelled" and "proposed" not in out


def test_revision_builds_on_pending_change(graph):
    graph.invoke({"message": "allow 5 stops per truck", "settings": DEFAULTS}, cfg("d"))
    out = graph.invoke(Command(resume="also allow intermodal on both rates"), cfg("d"))
    fields = {d["field"] for d in out["__interrupt__"][0].value["diff"]}
    assert fields == {"max_stops", "intermodal", "intermodal_rates"}


def test_windows_are_capped_by_form_rules(graph):
    out = graph.invoke({"message": "expand the delivery window by 5 days late", "settings":
                        {**DEFAULTS, "delivery_late": 3}}, cfg("e"))
    p = out["__interrupt__"][0].value
    assert p["diff"][0]["after"] == 5 and "capped" in p["notes"][0]


# --- carriers and capacity
def test_oversize_orders_never_go_ltl():
    from scenario_copilot.data import SHIPMENTS
    big = {s.id for s in SHIPMENTS if s.pallets > 10 or s.weight_lbs > 10_000}
    assert big
    for load in optimize({})["plan"]:
        if load["mode"] == "LTL":
            assert not big & set(load["shipments"])


def test_excluded_carriers_are_not_used_and_cost_more():
    excluded = ["XPO", "Knight-Swift"]
    r = optimize({"excluded_carriers": excluded})
    assert not {x["carrier"] for x in r["plan"]} & set(excluded)
    assert r["total_cost"] > optimize({})["total_cost"]


def test_unknown_carrier_triggers_a_question(graph):
    out = graph.invoke({"message": "stop using Acme Freight", "settings": DEFAULTS}, cfg("f"))
    q = out["__interrupt__"][0].value
    assert q["type"] == "question" and "Acme Freight" in q["questions"][0]
    out = graph.invoke(Command(resume="I meant Saia"), cfg("f"))
    assert out["__interrupt__"][0].value["diff"][0]["after"] == ["Saia"]


def test_known_carrier_alias_is_normalized(graph):
    out = graph.invoke({"message": "exclude jb hunt intermodal", "settings": DEFAULTS}, cfg("g"))
    assert out["__interrupt__"][0].value["diff"][0]["after"] == ["J.B. Hunt Intermodal"]


def test_offline_depends_on_the_chosen_providers_key(monkeypatch):
    from scenario_copilot import llm

    monkeypatch.delenv("ROUTING_COPILOT_OFFLINE", raising=False)
    monkeypatch.setattr(llm, "MODEL", "openai:gpt-4.1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")       # a key for a different provider doesn't count
    assert llm.offline()
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert not llm.offline()
    monkeypatch.setattr(llm, "MODEL", "ollama:llama3.1")  # local model, no key needed
    assert not llm.offline()


def test_loads_your_own_csv_data(tmp_path, monkeypatch):
    from scenario_copilot import data

    (tmp_path / "lanes.csv").write_text("origin,destination,miles,intermodal_contract\nMy DC,Reno,900,yes\n")
    (tmp_path / "shipments.csv").write_text(
        "id,customer,destination,pallets,weight_lbs,pickup_date,delivery_date\n"
        "A1,Acme,Reno,4,4000,2027-03-02,2027-03-05\nA2,Acme,Reno,6,6000,2027-03-01,2027-03-04\n")
    (tmp_path / "carriers.csv").write_text("mode,carrier,rate_multiplier\nTL,My Carrier,1.0\nLTL,My LTL,1.1\n")
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    origin, start, lanes, shipments, carriers = data._load()
    assert origin == "My DC" and lanes["Reno"].im_contract
    assert [s.pickup_day for s in shipments] == [1, 0]   # days counted from the earliest pickup
    assert carriers["TL"] == {"My Carrier": 1.0} and carriers["IM"] == {}

    (tmp_path / "shipments.csv").write_text(
        "id,customer,destination,pallets,weight_lbs,pickup_date,delivery_date\nB1,Acme,Nowhere,1,100,2027-03-01,2027-03-02\n")
    with pytest.raises(ValueError, match="not in lanes.csv"):
        data._load()
