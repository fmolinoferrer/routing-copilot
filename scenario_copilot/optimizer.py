"""A small, deterministic load-consolidation optimizer. No LLM in here.

It stands in for a real optimization engine: settings in, loads out. For each lane
it greedily builds loads, choosing for every load the dispatch day and mode (truckload
or intermodal) that saves the most versus shipping each order on its own.

Capacity:
  LTL         max 10 pallets / 10,000 lbs per order (bigger orders can't go LTL)
  TL and IM   max 26 pallets / 45,000 lbs per load

What the settings change:
  - pickup / delivery windows: which orders can share a dispatch day
  - intermodal + rate type: cheaper, slower rail on long lanes (contract rates only
    exist on some lanes; spot is everywhere but dearer)
  - max stops: how many orders one truck may deliver
  - excluded carriers: each load goes to the cheapest carrier still allowed
"""

from __future__ import annotations

from .data import CARRIERS, LANES, SHIPMENTS, Lane, Shipment, day_label
from .state import ScenarioSettings

LTL_MAX_PALLETS, LTL_MAX_LBS = 10, 10_000
TRUCK_PALLETS, TRUCK_LBS = 26, 45_000
IM_EXTRA_DAYS = 2        # rail is slower than a truck
STOP_CHARGE = 75.0


def ltl_ok(s: Shipment) -> bool:
    return s.pallets <= LTL_MAX_PALLETS and s.weight_lbs <= LTL_MAX_LBS


def _carrier(mode: str, st: ScenarioSettings) -> tuple[str, float] | None:
    """Cheapest carrier for a mode that the scenario hasn't excluded."""
    allowed = [(m, c) for c, m in CARRIERS[mode].items() if c not in st.excluded_carriers]
    if not allowed:
        return None
    m, c = min(allowed)
    return c, m


def _ltl(s: Shipment, lane: Lane, st: ScenarioSettings):
    pick = _carrier("LTL", st)
    if not ltl_ok(s) or pick is None:
        return None
    return pick[0], (85 + s.pallets * lane.miles * 0.16) * pick[1]


def _tl_base(lane: Lane) -> float:
    return 200 + lane.miles * 2.0


def _price(mode: str, lane: Lane, stops: int, st: ScenarioSettings):
    """(carrier, cost) for a load of `stops` orders by this mode, or None if not allowed."""
    pick = _carrier(mode, st)
    if pick is None:
        return None
    if mode == "TL":
        base = _tl_base(lane)
    else:
        if not (st.intermodal and lane.im_capable):
            return None
        rates = []
        if st.intermodal_rates in ("contract", "both") and lane.im_contract:
            rates.append(0.62 * _tl_base(lane))
        if st.intermodal_rates in ("spot", "both"):
            rates.append(0.80 * _tl_base(lane))
        if not rates:
            return None
        base = min(rates)
    return pick[0], base * pick[1] + STOP_CHARGE * (stops - 1)


def _alone(s: Shipment, lane: Lane, st: ScenarioSettings):
    """What this order costs shipped by itself: LTL if it fits, otherwise its own truck."""
    return _ltl(s, lane, st) or _price("TL", lane, 1, st)


def _fits(s: Shipment, day: int, transit: int, st: ScenarioSettings) -> bool:
    pickup_ok = s.pickup_day - st.pickup_early <= day <= s.pickup_day + st.pickup_late
    arrive = day + transit
    delivery_ok = s.delivery_day - st.delivery_early <= arrive <= s.delivery_day + st.delivery_late
    return pickup_ok and delivery_ok


def optimize(settings: ScenarioSettings | dict, shipments: list[Shipment] = SHIPMENTS) -> dict:
    st = settings if isinstance(settings, ScenarioSettings) else ScenarioSettings(**settings)
    loads, singles, unplanned = [], [], []
    modes = [("TL", 0), ("IM", IM_EXTRA_DAYS)]
    for region, lane in LANES.items():
        todo = sorted((s for s in shipments if s.region == region), key=lambda s: s.pickup_day)
        while todo:
            seed = todo[0]
            best = None
            for mode, extra in modes:
                if _price(mode, lane, 1, st) is None:
                    continue
                transit = lane.tl_transit + extra
                for day in range(seed.pickup_day - st.pickup_early, seed.pickup_day + st.pickup_late + 1):
                    if not _fits(seed, day, transit, st):
                        continue
                    group, pallets, lbs = [seed], seed.pallets, seed.weight_lbs
                    for s in sorted(todo[1:], key=lambda s: -s.pallets):
                        if (len(group) < st.max_stops and pallets + s.pallets <= TRUCK_PALLETS
                                and lbs + s.weight_lbs <= TRUCK_LBS and _fits(s, day, transit, st)):
                            group.append(s); pallets += s.pallets; lbs += s.weight_lbs
                    carrier, cost = _price(mode, lane, len(group), st)
                    alone = [_alone(s, lane, st) for s in group]
                    if None in alone:          # an order with no other way to ship: this load is a must
                        savings = float("inf")
                    else:
                        savings = sum(a[1] for a in alone) - cost
                    key = (savings, pallets)
                    if best is None or key > best[0]:
                        best = (key, mode, day, group, carrier, cost, transit, pallets, lbs)
            single = _alone(seed, lane, st)
            if best and (best[0][0] > 0 and (len(best[3]) > 1 or single is None or best[5] < single[1])):
                _, mode, day, group, carrier, cost, transit, pallets, lbs = best
                loads.append({
                    "mode": mode, "carrier": carrier, "region": region, "ship": day_label(day),
                    "arrive": day_label(day + transit), "stops": len(group), "pallets": pallets,
                    "lbs": lbs, "fill_pct": round(100 * max(pallets / TRUCK_PALLETS, lbs / TRUCK_LBS)),
                    "cost": round(cost), "shipments": [s.id for s in group],
                })
                todo = [s for s in todo if s not in group]
                continue
            if single is None:
                unplanned.append(seed.id)
            else:
                mode = "LTL" if ltl_ok(seed) and _ltl(seed, lane, st) else "TL"
                singles.append({
                    "mode": mode, "carrier": single[0], "region": region,
                    "ship": day_label(seed.pickup_day), "arrive": day_label(seed.delivery_day),
                    "stops": 1, "pallets": seed.pallets, "lbs": seed.weight_lbs,
                    "fill_pct": None if mode == "LTL" else round(100 * max(seed.pallets / TRUCK_PALLETS,
                                                                           seed.weight_lbs / TRUCK_LBS)),
                    "cost": round(single[1]), "shipments": [seed.id],
                })
            todo = todo[1:]

    plan = loads + singles
    trucks = [x for x in plan if x["mode"] != "LTL"]
    return {
        "total_cost": sum(x["cost"] for x in plan),
        "loads": len(trucks),
        "ltl_shipments": sum(1 for x in plan if x["mode"] == "LTL"),
        "by_mode": {m: sum(1 for x in plan if x["mode"] == m) for m in ("TL", "IM", "LTL")},
        "consolidated_shipments": sum(len(x["shipments"]) for x in trucks if len(x["shipments"]) > 1),
        "avg_fill_pct": round(sum(x["fill_pct"] for x in trucks) / len(trucks)) if trucks else 0,
        "orders": len(shipments),
        "unplanned": unplanned,
        "plan": sorted(plan, key=lambda x: (x["region"], x["mode"] == "LTL", x["ship"])),
    }
