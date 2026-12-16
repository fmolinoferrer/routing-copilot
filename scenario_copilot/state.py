"""Schemas: the scenario settings form, the change the LLM extracts, and graph state.

The LLM never outputs full settings. It outputs a `ScenarioDelta`: a *change* to the
form the user is looking at, with `None` wherever the request didn't say. Plain code
then decides which of those gaps must be answered before anything is applied.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

Rates = Literal["contract", "spot", "both"]
MAX_WINDOW_DAYS = 5
MAX_STOPS = 6


class ScenarioSettings(BaseModel):
    """What the settings panel shows. Defaults = today's rigid, no-flex policy."""

    pickup_early: int = Field(0, ge=0, le=MAX_WINDOW_DAYS)
    pickup_late: int = Field(0, ge=0, le=MAX_WINDOW_DAYS)
    delivery_early: int = Field(0, ge=0, le=MAX_WINDOW_DAYS)
    delivery_late: int = Field(0, ge=0, le=MAX_WINDOW_DAYS)
    intermodal: bool = False
    intermodal_rates: Rates = "contract"
    max_stops: int = Field(3, ge=1, le=MAX_STOPS)
    excluded_carriers: list[str] = Field(default_factory=list)


class WindowChange(BaseModel):
    """One requested change to a time window. Unknowns stay None."""

    target: Literal["pickup", "delivery", "both"] | None = Field(
        None, description="Which window. None if the user did not say (e.g. 'shipment window')")
    direction: Literal["early", "late", "both"] | None = Field(
        None, description="Allow earlier, later, or both. None if the user did not say")
    days: int | None = Field(None, ge=0, le=MAX_WINDOW_DAYS, description="Number of days")
    action: Literal["expand", "set"] = Field(
        "expand", description="'expand' = add days to the current value, 'set' = make it exactly this")


class ScenarioDelta(BaseModel):
    """The LLM's structured reading of a request. Only fields the user mentioned are set."""

    window_changes: list[WindowChange] = Field(default_factory=list)
    intermodal: bool | None = Field(None, description="True to allow intermodal, False to disallow")
    intermodal_rates: Rates | None = Field(
        None, description="Which intermodal rates may be used. None if the user did not say")
    max_stops: int | None = Field(None, ge=1, le=MAX_STOPS, description="Max stops per truck")
    exclude_carriers: list[str] = Field(
        default_factory=list, description="Carriers to stop using, normalized to the roster's exact names "
                                          "when the user clearly means one; otherwise as the user wrote it")
    include_carriers: list[str] = Field(
        default_factory=list, description="Previously excluded carriers to allow again")
    out_of_scope: list[str] = Field(
        default_factory=list, description="Parts of the request that no setting covers")


class ScenarioState(TypedDict, total=False):
    message: str            # latest user instruction
    settings: dict          # the form as it is now (ScenarioSettings.model_dump())
    delta: dict             # accumulated ScenarioDelta.model_dump()
    missing: list[str]      # slots code says must be answered, e.g. "window_changes.0.target"
    proposed: dict          # settings after applying the delta
    diff: list[dict]        # [{"field", "label", "before", "after"}]
    status: str             # applied | cancelled | no_change
    reply: str              # final message for the user
