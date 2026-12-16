"""Shipments, lanes and carriers, loaded from three CSV files.

By default this reads `scenario_copilot/sample_data/`: fake orders for a fictional shipper
("Harbor Goods", one DC in NJ) with real carrier names and made-up rates.

To use your own data, copy that folder, replace the rows, and point the app at it:

    ROUTING_COPILOT_DATA_DIR=path/to/my_data

Files (headers must match):
  lanes.csv      origin, destination, miles, intermodal_contract (yes/no)
  shipments.csv  id, customer, destination, pallets, weight_lbs, pickup_date, delivery_date (YYYY-MM-DD)
  carriers.csv   mode (LTL / TL / IM), carrier, rate_multiplier (1.00 = base price)

Kept deliberately simple: one origin, every shipment's destination must be a lane.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

DATA_DIR = Path(os.getenv("ROUTING_COPILOT_DATA_DIR") or Path(__file__).parent / "sample_data")


@dataclass(frozen=True)
class Lane:
    region: str
    miles: int
    im_contract: bool  # do we hold a contracted intermodal rate on this lane?

    @property
    def tl_transit(self) -> int:  # days
        return max(1, math.ceil(self.miles / 550))

    @property
    def im_capable(self) -> bool:  # rail only makes sense on long hauls
        return self.miles >= 700


@dataclass(frozen=True)
class Shipment:
    id: str
    customer: str
    region: str
    pallets: int
    weight_lbs: int
    pickup_day: int     # requested pickup, days from START
    delivery_day: int   # requested delivery

    def to_dict(self) -> dict:
        return {
            "id": self.id, "customer": self.customer, "region": self.region,
            "pallets": self.pallets, "weight_lbs": self.weight_lbs,
            "pickup": day_label(self.pickup_day), "delivery": day_label(self.delivery_day),
        }


def _rows(name: str) -> list[dict]:
    with open(DATA_DIR / name, newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def _load():
    lane_rows = _rows("lanes.csv")
    origins = {r["origin"] for r in lane_rows}
    if len(origins) != 1:
        raise ValueError(f"lanes.csv: expected one origin, found {sorted(origins)}")
    lanes = {r["destination"]: Lane(r["destination"], int(r["miles"]),
                                    r["intermodal_contract"].lower() in ("yes", "y", "true", "1"))
             for r in lane_rows}

    ship_rows = _rows("shipments.csv")
    for r in ship_rows:
        if r["destination"] not in lanes:
            raise ValueError(f"shipments.csv: {r['id']} goes to {r['destination']!r}, which is not in lanes.csv")
    start = min(date.fromisoformat(r["pickup_date"]) for r in ship_rows)  # day 0 of the horizon
    shipments = [Shipment(
        id=r["id"], customer=r["customer"], region=r["destination"],
        pallets=int(r["pallets"]), weight_lbs=int(float(r["weight_lbs"])),
        pickup_day=(date.fromisoformat(r["pickup_date"]) - start).days,
        delivery_day=(date.fromisoformat(r["delivery_date"]) - start).days,
    ) for r in ship_rows]

    carriers: dict[str, dict[str, float]] = {"LTL": {}, "TL": {}, "IM": {}}
    for r in _rows("carriers.csv"):
        carriers[r["mode"].upper()][r["carrier"]] = float(r["rate_multiplier"])
    return origins.pop(), start, lanes, shipments, carriers


ORIGIN, START, LANES, SHIPMENTS, CARRIERS = _load()
ALL_CARRIERS = [c for mode in CARRIERS.values() for c in mode]


def day_label(d: int) -> str:
    return (START + timedelta(days=d)).strftime("%a %b %d")
