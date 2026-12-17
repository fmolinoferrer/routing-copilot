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


# ------------------------------------------------------------------ both tracing services

def _fake_langfuse_item(example):
    return type("Item", (), {"input": example["inputs"], "expected_output": example["outputs"]})()


def test_langfuse_adapters_give_the_same_scores_as_langsmith(monkeypatch):
    """The Langfuse runner wraps the same scorers; scores must match the LangSmith-style call."""
    pytest.importorskip("langfuse")
    from evals import run

    captured = {}

    class FakeDataset:
        items = []

        def run_experiment(self, *, task, evaluators, **kw):
            captured["rows"] = []
            for ex in examples()[:4]:
                out = task(item=_fake_langfuse_item(ex))
                lf = {e.name if hasattr(e, "name") else e["name"]: (e.value if hasattr(e, "value") else e["value"])
                      for e in (ev(input=ex["inputs"], output=out, expected_output=ex["outputs"], metadata=None)
                                for ev in evaluators)}
                captured["rows"].append((lf, score(out, ex["outputs"])))
            return type("R", (), {"format": lambda self: "ok"})()

    class FakeClient:
        def get_dataset(self, name):
            return FakeDataset()

        def create_dataset_item(self, **kw):
            captured.setdefault("uploaded", []).append(kw)

        def flush(self):
            pass

    monkeypatch.setattr("langfuse.get_client", lambda: FakeClient())
    run.run_langfuse()
    assert len(captured["uploaded"]) == len(CASES)            # new cases synced to the dataset
    assert captured["uploaded"][0]["expected_output"] == examples()[0]["outputs"]
    for lf_scores, ls_scores in captured["rows"]:
        assert lf_scores == ls_scores


def test_tracing_is_off_without_keys(monkeypatch):
    from scenario_copilot import tracing

    for k in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert tracing.backends() == []
    cfg = tracing.run_config("t1", "scenario-copilot", ["x"])
    assert "callbacks" not in cfg and cfg["configurable"] == {"thread_id": "t1"}


def test_langfuse_config_groups_a_conversation_into_one_session(monkeypatch):
    from scenario_copilot import tracing

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    handler = object()
    monkeypatch.setattr(tracing, "_langfuse_handler", lambda: handler)
    cfg = tracing.run_config("t1", "scenario-copilot", ["scenario-copilot"])
    assert cfg["callbacks"] == [handler]
    assert cfg["metadata"]["langfuse_session_id"] == "t1" and cfg["metadata"]["thread_id"] == "t1"
    assert "Langfuse" in tracing.backends()
