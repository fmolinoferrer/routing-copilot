"""Synthetic delivery network: one depot and 20 customer stops.

The data is generated from a fixed seed so every run (and every test) sees the
same problem. Coordinates are scattered around a generic metro area; travel
time is straight-line distance at an assumed average speed.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

AVG_SPEED_MPH = 35.0
SERVICE_MINUTES = 15  # time spent unloading at each stop


@dataclass(frozen=True)
class Stop:
    id: str
    name: str
    lat: float
    lon: float
    demand: int  # pallets


def build_network(seed: int = 7, n_stops: int = 20) -> list[Stop]:
    rng = random.Random(seed)
    depot = Stop("DEPOT", "Main DC", 39.95, -75.16, 0)
    stops = [depot]
    for i in range(1, n_stops + 1):
        stops.append(
            Stop(
                id=f"S{i}",
                name=f"Customer {i}",
                lat=depot.lat + rng.uniform(-0.35, 0.35),
                lon=depot.lon + rng.uniform(-0.45, 0.45),
                demand=rng.randint(1, 6),
            )
        )
    return stops


def haversine_miles(a: Stop, b: Stop) -> float:
    r = 3958.8
    p1, p2 = math.radians(a.lat), math.radians(b.lat)
    dp = p2 - p1
    dl = math.radians(b.lon - a.lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def travel_minutes(a: Stop, b: Stop) -> int:
    return round(haversine_miles(a, b) / AVG_SPEED_MPH * 60)


NETWORK = build_network()
STOP_IDS = {s.id for s in NETWORK}
