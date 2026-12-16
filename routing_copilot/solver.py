"""Capacitated VRP with a route-duration limit, solved with Google OR-Tools.

This is deliberately plain, deterministic code: the LLM never decides routes.
Three objectives are supported, each a small change to the same model:

  min_distance  - minimise total miles
  balanced      - also penalise the longest route (spreads work across trucks)
  min_vehicles  - add a large fixed cost per truck used
"""

from __future__ import annotations

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from .data import NETWORK, SERVICE_MINUTES, haversine_miles, travel_minutes
from .state import RouteSpec, Scenario


def solve(spec: RouteSpec, objective: str, time_limit_s: int = 2) -> Scenario:
    stops = [s for s in NETWORK if s.id not in set(spec.excluded_stops)]
    n = len(stops)
    manager = pywrapcp.RoutingIndexManager(n, spec.num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    miles = [[haversine_miles(a, b) for b in stops] for a in stops]
    minutes = [
        [travel_minutes(a, b) + (SERVICE_MINUTES if j else 0) for j, b in enumerate(stops)]
        for a in stops
    ]

    def dist_cb(i, j):
        return int(miles[manager.IndexToNode(i)][manager.IndexToNode(j)] * 100)

    def time_cb(i, j):
        return minutes[manager.IndexToNode(i)][manager.IndexToNode(j)]

    def demand_cb(i):
        return stops[manager.IndexToNode(i)].demand

    dist_idx = routing.RegisterTransitCallback(dist_cb)
    time_idx = routing.RegisterTransitCallback(time_cb)
    demand_idx = routing.RegisterUnaryTransitCallback(demand_cb)

    routing.SetArcCostEvaluatorOfAllVehicles(dist_idx)
    routing.AddDimensionWithVehicleCapacity(
        demand_idx, 0, [spec.vehicle_capacity] * spec.num_vehicles, True, "Load"
    )
    max_minutes = int(spec.max_route_hours * 60)
    routing.AddDimension(time_idx, 0, max_minutes, True, "Time")

    if objective == "balanced":
        routing.GetDimensionOrDie("Time").SetGlobalSpanCostCoefficient(100)
    elif objective == "min_vehicles":
        routing.SetFixedCostOfAllVehicles(1_000_000)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = time_limit_s

    solution = routing.SolveWithParameters(params)
    if solution is None:
        return Scenario(objective=objective, feasible=False, routes=[], total_miles=0.0,
                        longest_route_minutes=0, vehicles_used=0)

    routes = []
    for v in range(spec.num_vehicles):
        idx = routing.Start(v)
        path, load, mi, mins = [], 0, 0.0, 0
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            nxt = solution.Value(routing.NextVar(idx))
            nnode = manager.IndexToNode(nxt)
            if node:
                path.append(stops[node].id)
                load += stops[node].demand
            mi += miles[node][nnode]
            mins += minutes[node][nnode]
            idx = nxt
        if path:
            routes.append({"vehicle": v + 1, "stops": path, "load": load,
                           "minutes": mins, "miles": round(mi, 1)})

    return Scenario(
        objective=objective,
        feasible=True,
        routes=routes,
        total_miles=round(sum(r["miles"] for r in routes), 1),
        longest_route_minutes=max((r["minutes"] for r in routes), default=0),
        vehicles_used=len(routes),
    )
