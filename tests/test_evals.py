"""The eval set in evals/scenario.py, used two ways:

- offline (always): the scorers and the harness themselves are correct
- live (pytest --llm): every case must pass against the configured model
"""

import os

os.environ.setdefault("ROUTING_COPILOT_OFFLINE", "1")

import pytest  # noqa: E402

from evals.scenario import CASES, SCORERS, examples, run_copilot  # noqa: E402
from scenario_copilot import llm  # noqa: E402


def score(out, ref):
    return {s.__name__: s(out, ref)["score"] for s in SCORERS}


def test_scorers_catch_guessing_nagging_and_wrong_changes():
    ref = {"asks": ["window.direction"], "changes": {}, "out_of_scope": False}
    assert all(score({"asks": ["window.direction"], "changes": {}, "out_of_scope": False}, ref).values())
    guessed = score({"asks": [], "changes": {"delivery_late": 2}, "out_of_scope": False}, ref)
    assert not guessed["asks_right_questions"] and not guessed["correct_changes"]
    nagged = score({"asks": ["window.direction", "window.target"], "changes": {}, "out_of_scope": False}, ref)
    assert not nagged["asks_right_questions"]
    assert not score({"asks": [], "changes": {}, "out_of_scope": True}, {**ref, "asks": []})["flags_out_of_scope"]


def test_examples_have_langsmith_shape():
    exs = examples()
    assert len(exs) == len(CASES) and len({e["inputs"]["message"] for e in exs}) == len(CASES)
    for e in exs:
        assert set(e["outputs"]) == {"asks", "changes", "out_of_scope"}
        # a case either asks questions or proposes changes, never both
        assert not (e["outputs"]["asks"] and e["outputs"]["changes"])


def test_harness_runs_offline():
    vague = run_copilot({"message": CASES[0]["message"]})
    assert vague["asks"] == ["intermodal_rates", "window.direction", "window.target"]
    clear = run_copilot({"message": "allow up to 5 stops per truck"})
    assert clear == {"asks": [], "changes": {"max_stops": 5}, "out_of_scope": False}


@pytest.mark.llm
@pytest.mark.parametrize("example", examples(), ids=[c["message"][:40] for c in CASES])
def test_model_passes_eval_case(example, monkeypatch):
    from dotenv import load_dotenv

    load_dotenv(".env")  # your key stays in .env; it is only read, never logged
    monkeypatch.delenv("ROUTING_COPILOT_OFFLINE", raising=False)
    if llm.offline():
        pytest.skip("no API key for the configured model")
    out = run_copilot(example["inputs"])
    assert all(score(out, example["outputs"]).values()), out
