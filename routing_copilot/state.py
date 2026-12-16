"""Typed state shared by every node in the graph.

`RouteSpec` is what the LLM must produce (via structured output).
`CopilotState` is the graph's memory; the checkpointer saves it after every
step, which is what makes pause/resume possible.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

Objective = Literal["min_distance", "balanced", "min_vehicles"]


class RouteSpec(BaseModel):
    """Machine-readable version of the dispatcher's request."""

    num_vehicles: int = Field(4, ge=1, le=20, description="Trucks available")
    vehicle_capacity: int = Field(18, ge=1, description="Pallets per truck")
    max_route_hours: float = Field(8.0, gt=0, le=14, description="Max shift length per truck")
    excluded_stops: list[str] = Field(default_factory=list, description="Stop IDs to skip, e.g. ['S7']")
    objectives: list[Objective] = Field(
        default_factory=lambda: ["min_distance", "balanced", "min_vehicles"],
        description="Scenarios to compare",
    )


class Route(TypedDict):
    vehicle: int
    stops: list[str]
    load: int
    minutes: int
    miles: float


class Scenario(TypedDict):
    objective: str
    feasible: bool
    routes: list[Route]
    total_miles: float
    longest_route_minutes: int
    vehicles_used: int


RESET = "__reset__"


def merge_scenarios(current: list | None, update: list | str) -> list:
    if update == RESET:
        return []
    return operator.add(current or [], update)


class CopilotState(TypedDict, total=False):
    request: str                      # dispatcher's plain-English ask
    spec: RouteSpec                   # parsed version of the ask
    validation_errors: list[str]      # problems found by validate_spec
    parse_attempts: int               # guards the repair loop
    # Parallel solver branches each return one scenario; the reducer merges them.
    # Returning RESET clears the list (used when a request is re-parsed).
    scenarios: Annotated[list[Scenario], merge_scenarios]
    recommended: str                  # objective name of the suggested plan
    decision: str                     # approve / reject
    approved_plan: Scenario
    explanation: str
    status: str
