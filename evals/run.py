"""Run the scenario-copilot eval set.

    python -m evals.run            # LangSmith experiment if LANGSMITH_API_KEY is set, else local table
    python -m evals.run --local    # always local, nothing uploaded

With LangSmith: the cases are uploaded once as the dataset "scenario-copilot-requests", and
each run becomes an experiment named after the model, so you can compare models and prompt
changes side by side in the LangSmith UI.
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

from scenario_copilot import llm  # noqa: E402  (after load_dotenv)

from .scenario import CASES, DATASET, SCORERS, examples, run_copilot  # noqa: E402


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
        print(f"Created LangSmith dataset {DATASET!r}")
    # Upload cases added to CASES since last time (matched on the request text).
    have = {e.inputs["message"] for e in client.list_examples(dataset_name=DATASET)}
    new = [e for e in examples() if e["inputs"]["message"] not in have]
    if new:
        client.create_examples(dataset_name=DATASET, examples=new)
        print(f"Added {len(new)} example(s); dataset has {len(have) + len(new)} of {len(CASES)} cases")
    evaluate(run_copilot, data=DATASET, evaluators=SCORERS,
             experiment_prefix=llm.MODEL.replace(":", "-"), max_concurrency=4,
             metadata={"model": llm.MODEL})


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--local", action="store_true", help="run locally, upload nothing")
    args = p.parse_args()
    print(f"[model: {'offline keyword parser' if llm.offline() else llm.MODEL}]")
    if args.local or not os.getenv("LANGSMITH_API_KEY"):
        run_local()
    else:
        run_langsmith()


if __name__ == "__main__":
    main()
