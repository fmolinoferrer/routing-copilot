"""Command-line entry point.

    python -m routing_copilot.cli run "4 trucks, 18 pallets each, skip S7, keep shifts under 8h"
    python -m routing_copilot.cli resume <thread_id> approve
    python -m routing_copilot.cli resume <thread_id> "revise:use 5 trucks"
    python -m routing_copilot.cli show <thread_id>
    python -m routing_copilot.cli diagram

State is saved to copilot.sqlite after every step, so `run` and `resume` can be
separate processes (or separate days).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import uuid
import sys

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

try:  # optional: lets users keep their own key in a local .env file (load before llm reads it)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from scenario_copilot import tracing  # noqa: E402  shared LangSmith / Langfuse setup

from . import llm  # noqa: E402
from .graph import build_graph  # noqa: E402

DB = "copilot.sqlite"


def _graph():
    conn = sqlite3.connect(DB, check_same_thread=False)
    # Explicitly allow our own Pydantic type to be restored from checkpoints
    # (LangGraph blocks unregistered types by default for safety).
    serde = JsonPlusSerializer(allowed_msgpack_modules=[("routing_copilot.state", "RouteSpec")])
    return build_graph(SqliteSaver(conn, serde=serde))


def _config(thread_id: str) -> dict:
    """Checkpoint thread + labels for LangSmith / Langfuse (ignored unless one is configured)."""
    return tracing.run_config(thread_id, "routing-copilot", ["routing-copilot"])


def _report(graph, config, result) -> None:
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"\n⏸  Paused for a human ({payload['type']}) on thread {config['configurable']['thread_id']}")
        print(json.dumps({k: v for k, v in payload.items() if k != "type"}, indent=2))
        print(f"\nResume with: python -m routing_copilot.cli resume "
              f"{config['configurable']['thread_id']} \"<answer>\"")
        return
    print("\n✅ Finished:", result.get("status"))
    if result.get("explanation"):
        print("\n" + result["explanation"])


def main() -> None:
    p = argparse.ArgumentParser(prog="routing_copilot")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("request")
    s = sub.add_parser("resume"); s.add_argument("thread_id"); s.add_argument("answer")
    sh = sub.add_parser("show"); sh.add_argument("thread_id")
    sub.add_parser("diagram")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles choke on ⏸ ✅

    if args.cmd == "diagram":
        print(build_graph().get_graph().draw_mermaid())
        return

    on = tracing.backends()
    print(f"[mode: {'offline rule-based parser' if llm.offline() else llm.MODEL}"
          f"{' | tracing: ' + ' + '.join(on) if on else ''}]")
    graph = _graph()

    if args.cmd == "run":
        config = _config(uuid.uuid4().hex[:8])
        _report(graph, config, graph.invoke({"request": args.request}, config))
    elif args.cmd == "resume":
        config = _config(args.thread_id)
        _report(graph, config, graph.invoke(Command(resume=args.answer), config))
    elif args.cmd == "show":
        config = {"configurable": {"thread_id": args.thread_id}}
        snap = graph.get_state(config)
        v = snap.values
        print(json.dumps({"next": list(snap.next), "status": v.get("status"),
                          "spec": v["spec"].model_dump() if v.get("spec") else None,
                          "recommended": v.get("recommended")}, indent=2))


if __name__ == "__main__":
    try:
        main()
    finally:
        tracing.flush()  # Langfuse sends in the background; flush before exit
