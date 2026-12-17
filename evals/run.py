"""Run the scenario-copilot eval set locally, on LangSmith, or on Langfuse.

    python -m evals.run                       # every service with keys in .env; local if none
    python -m evals.run --backend local       # PASS/FAIL table, nothing uploaded
    python -m evals.run --backend langsmith   # needs LANGSMITH_API_KEY
    python -m evals.run --backend langfuse    # needs LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY

On either service the cases are uploaded as the dataset "scenario-copilot-requests" (new cases
are added on later runs) and each run becomes an experiment named after the model, so you
can compare models and prompt changes side by side. Same cases, same scorers everywhere.
"""

from __future__ import annotations

import argparse
import os
import sys

try:
    from dotenv import load_dotenv

    load_dotenv(".env")
except ImportError:
    pass

from scenario_copilot import llm, tracing  # noqa: E402  (after load_dotenv)

from .scenario import CASES, DATASET, SCORERS, examples, run_copilot  # noqa: E402

EXPERIMENT = llm.MODEL.replace(":", "-")


def run_local() -> float:
    rows, passed = [], 0
    for ex in examples():
        out = run_copilot(ex["inputs"])
        scores = [s(out, ex["outputs"])["score"] for s in SCORERS]
        passed += all(scores)
        rows.append(("PASS" if all(scores) else "FAIL", ex["inputs"]["message"], out, ex["outputs"]))
    for status, msg, out, ref in rows:
        print(f"{status}  {msg}")
        if status == "FAIL":
            print(f"      got      asks={out['asks']} changes={out['changes']} out_of_scope={out['out_of_scope']}")
            print(f"      expected asks={ref['asks']} changes={ref['changes']} out_of_scope={ref['out_of_scope']}")
    print(f"\n{passed}/{len(rows)} cases passed")
    return passed / len(rows)


def run_langsmith() -> None:
    from langsmith import Client, evaluate

    client = Client()
    if not client.has_dataset(dataset_name=DATASET):
        client.create_dataset(DATASET, description="Planner requests -> expected copilot behaviour")
        print(f"LangSmith: created dataset {DATASET!r}")
    # Upload cases added to CASES since last time (matched on the request text).
    have = {e.inputs["message"] for e in client.list_examples(dataset_name=DATASET)}
    new = [e for e in examples() if e["inputs"]["message"] not in have]
    if new:
        client.create_examples(dataset_name=DATASET, examples=new)
        print(f"LangSmith: added {len(new)} example(s)")
    evaluate(run_copilot, data=DATASET, evaluators=SCORERS, experiment_prefix=EXPERIMENT,
             max_concurrency=4, metadata={"model": llm.MODEL})


def run_langfuse() -> None:
    from langfuse import get_client
    from langfuse.experiment import Evaluation

    lf = get_client()
    try:
        have = {item.input["message"] for item in lf.get_dataset(DATASET).items}
    except Exception:  # not found
        lf.create_dataset(name=DATASET, description="Planner requests -> expected copilot behaviour")
        print(f"Langfuse: created dataset {DATASET!r}")
        have = set()
    new = [e for e in examples() if e["inputs"]["message"] not in have]
    for e in new:
        lf.create_dataset_item(dataset_name=DATASET, input=e["inputs"], expected_output=e["outputs"])
    if new:
        print(f"Langfuse: added {len(new)} item(s)")

    # Langfuse calls tasks with item=... and evaluators with input/output/expected_output.
    def task(*, item, **_):
        return run_copilot(item.input, {"callbacks": tracing.callbacks()})  # nest model calls

    def adapt(scorer):
        def evaluator(*, output, expected_output, **_):
            r = scorer(output, expected_output)
            return Evaluation(name=r["key"], value=bool(r["score"]))
        return evaluator

    result = lf.get_dataset(DATASET).run_experiment(
        name=EXPERIMENT, task=task, evaluators=[adapt(s) for s in SCORERS],
        max_concurrency=4, metadata={"model": llm.MODEL})
    print(result.format())
    lf.flush()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--backend", choices=["auto", "local", "langsmith", "langfuse"], default="auto")
    p.add_argument("--local", action="store_true", help="same as --backend local")
    args = p.parse_args()
    backend = "local" if args.local else args.backend

    if backend == "auto":
        chosen = [b for b, on in (("langsmith", bool(os.getenv("LANGSMITH_API_KEY"))),
                                  ("langfuse", bool(os.getenv("LANGFUSE_PUBLIC_KEY")
                                                    and os.getenv("LANGFUSE_SECRET_KEY")))) if on]
        chosen = chosen or ["local"]
    else:
        chosen = [backend]

    print(f"[model: {'offline keyword parser' if llm.offline() else llm.MODEL} | evals on: {', '.join(chosen)}]")
    for b in chosen:
        {"local": run_local, "langsmith": run_langsmith, "langfuse": run_langfuse}[b]()


if __name__ == "__main__":
    main()
