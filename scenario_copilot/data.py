"""Fake shipments for a fictional shipper, "Harbor Goods", out of one DC.

Two weeks of outbound orders to five regions. Each order has a requested
pickup date and a requested delivery date (pickup + truckload transit), so with
zero flexibility almost nothing can share a truck. Loosening the windows lets
orders on the same lane line up on the same day, which is where the savings
come from. Everything here is synthetic and generated from a fixed seed.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import date, timedelta

ORIGIN = "Harbor Goods DC (Edison, NJ)"
START = date(2027, 1, 4)  # a Monday; day 0 of the planning horizon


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


LANES = {
    lane.region: lane
    for lane in [
        Lane("Boston, MA", 220, False),
        Lane("Pittsburgh, PA", 370, False),
        Lane("Chicago, IL", 790, True),
        Lane("Atlanta, GA", 870, False),
        Lane("Dallas, TX", 1550, True),
    ]
}

CUSTOMERS = {
    "Boston, MA": ["Bayside Grocers", "Charles St Market", "North End Supply"],
    "Pittsburgh, PA": ["Three Rivers Foods", "Allegheny Retail", "Steel City Mart"],
    "Chicago, IL": ["Lakeshore Market", "Prairie Pantry", "Windy City Goods", "Loop Wholesale"],
    "Atlanta, GA": ["Peachtree Provisions", "Southern Table", "Midtown Fresh"],
    "Dallas, TX": ["Lone Star Grocers", "Trinity Supply", "Big D Foods", "Plano Pantry"],
}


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


def day_label(d: int) -> str:
    return (START + timedelta(days=d)).strftime("%a %b %d")


def build_shipments(seed: int = 11, n: int = 42) -> list[Shipment]:
    rng = random.Random(seed)
    regions = list(LANES)
    weights = [2, 2, 4, 3, 3]  # more volume on the long lanes
    workdays = [d for d in range(12) if (START + timedelta(days=d)).weekday() < 5]
    out = []
    for i in range(n):
        region = rng.choices(regions, weights)[0]
        # mostly LTL-sized orders, plus some too big for LTL (> 10 pallets or > 10,000 lbs)
        pallets = rng.choice([2, 3, 4, 5, 6, 7, 8, 12, 14, 16])
        pickup = rng.choice(workdays)
        out.append(Shipment(
            id=f"SH-{1001 + i}",
            customer=rng.choice(CUSTOMERS[region]),
            region=region,
            pallets=pallets,
            weight_lbs=pallets * rng.randint(700, 1300),
            pickup_day=pickup,
            delivery_day=pickup + LANES[region].tl_transit + rng.choice([0, 0, 1, 2]),  # some orders have slack
        ))
    return out


SHIPMENTS = build_shipments()

# Real carrier names, FAKE rates: each multiplier scales the base price for its mode.
CARRIERS = {
    "LTL": {"Old Dominion": 1.08, "XPO": 0.95, "Saia": 0.97, "Estes": 1.00, "R+L Carriers": 1.02, "ABF Freight": 1.04},
    "TL": {"J.B. Hunt": 1.00, "Schneider": 0.98, "Knight-Swift": 0.96, "Werner": 1.03, "Landstar": 1.05},
    "IM": {"J.B. Hunt Intermodal": 1.00, "Hub Group": 0.97},
}
ALL_CARRIERS = [c for mode in CARRIERS.values() for c in mode]
