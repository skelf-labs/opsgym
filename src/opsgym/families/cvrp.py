"""Capacitated vehicle routing (minimise total distance).

Instance: a depot (node 0) and customers ``1..n`` on an integer grid, integer
demands, one vehicle capacity, and an unlimited number of identical vehicles.
Distances are Euclidean, rounded to the nearest integer (TSPLIB ``EUC_2D``), and
the full matrix is part of the instance.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Tuple

from ..core import Check, Family, Reference, register_family
from ._util import ANSWER_FOOTER, Violations, fmt_table, int_list

Instance = Dict[str, Any]


def euc2d(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return int(math.floor(math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) + 0.5))


def route_length(dist: List[List[int]], route: List[int]) -> int:
    if not route:
        return 0
    total = dist[0][route[0]] + dist[route[-1]][0]
    for a, b in zip(route, route[1:]):
        total += dist[a][b]
    return total


def check_routes(inst: Instance, answer: Any) -> Check:
    v = Violations()
    if not isinstance(answer, dict) or "routes" not in answer:
        return Check(['answer must be a JSON object with key "routes"'], None)
    routes = answer["routes"]
    n, cap, dem, dist = inst["n_customers"], inst["capacity"], inst["demands"], inst["distances"]
    if not isinstance(routes, list) or not all(int_list(r) for r in routes):
        return Check(['"routes" must be a list of lists of customer numbers'], None)
    seen: Dict[int, int] = {}
    for i, r in enumerate(routes):
        for c in r:
            if c < 1 or c > n:
                try:
                    label = str(c)
                except ValueError:  # A parsed dict can exceed Python's integer-to-string limit.
                    label = "an oversized integer"
                v.add(f"route {i}: {label} is not a customer (customers are 1..{n}; do not list the depot 0)")
            else:
                seen[c] = seen.get(c, 0) + 1
    for c in range(1, n + 1):
        if seen.get(c, 0) == 0:
            v.add(f"customer {c} is not visited")
        elif seen[c] > 1:
            v.add(f"customer {c} is visited {seen[c]} times")
    if v.total:
        return Check(v.finish(), None)
    for i, r in enumerate(routes):
        load = sum(dem[c] for c in r)
        if load > cap:
            v.add(f"route {i}: load {load} exceeds capacity {cap}")
    total = sum(route_length(dist, r) for r in routes)
    used = sum(1 for r in routes if r)
    return Check(v.finish(), total, {"vehicles": used})


def _submasks_with_bit(mask: int, low: int):
    sub = mask
    while sub:
        if sub & low:
            yield sub
        sub = (sub - 1) & mask


def solve_cvrp(inst: Instance) -> Reference:
    """Exact: Held-Karp DP for the best route over every capacity-feasible customer
    subset, then a set-partition DP over subsets. Pure Python; proven optimal."""
    t0 = time.perf_counter()
    n, cap, dem, dist = inst["n_customers"], inst["capacity"], inst["demands"], inst["distances"]
    full = (1 << n) - 1
    load = [0] * (full + 1)
    for mask in range(1, full + 1):
        low = mask & -mask
        i = low.bit_length() - 1
        load[mask] = load[mask ^ low] + dem[i + 1]
    INF = float("inf")
    # g[mask][i]: shortest path depot -> visits mask -> ends at customer i+1 (i in mask).
    g: List[List[float]] = [[INF] * n for _ in range(full + 1)]
    par: List[List[int]] = [[-1] * n for _ in range(full + 1)]
    for i in range(n):
        if dem[i + 1] <= cap:
            g[1 << i][i] = dist[0][i + 1]
    for mask in range(1, full + 1):
        if load[mask] > cap:
            continue
        gm = g[mask]
        for i in range(n):
            gi = gm[i]
            if gi == INF:
                continue
            for k in range(n):
                if mask >> k & 1:
                    continue
                nm = mask | (1 << k)
                if load[nm] > cap:
                    continue
                c = gi + dist[i + 1][k + 1]
                if c < g[nm][k]:
                    g[nm][k] = c
                    par[nm][k] = i
    cost = [INF] * (full + 1)
    last = [-1] * (full + 1)
    for mask in range(1, full + 1):
        if load[mask] > cap:
            continue
        for i in range(n):
            if g[mask][i] < INF:
                c = g[mask][i] + dist[i + 1][0]
                if c < cost[mask]:
                    cost[mask], last[mask] = c, i
    f = [INF] * (full + 1)
    choice = [0] * (full + 1)
    f[0] = 0
    for mask in range(1, full + 1):
        low = mask & -mask
        best, arg = INF, 0
        for sub in _submasks_with_bit(mask, low):
            c = cost[sub]
            if c < INF:
                t = c + f[mask ^ sub]
                if t < best:
                    best, arg = t, sub
        f[mask], choice[mask] = best, arg
    routes = []
    mask = full
    while mask:
        sub = choice[mask]
        # Reconstruct the route for `sub`.
        seq = []
        m, i = sub, last[sub]
        while i != -1:
            seq.append(i + 1)
            pi = par[m][i]
            m ^= 1 << i
            i = pi
        routes.append(list(reversed(seq)))
        mask ^= sub
    routes.sort()
    obj = int(f[full])
    return Reference(
        objective=obj,
        solution={"routes": routes},
        proven_optimal=True,
        solver="dp (Held-Karp + set partition)",
        bound=obj,
        seconds=round(time.perf_counter() - t0, 4),
    )


def nearest_neighbour(inst: Instance) -> Dict[str, Any]:
    """From the depot, repeatedly visit the nearest unvisited customer that still fits
    the remaining capacity (ties: lowest number); when none fits, return to the depot
    and start a new route."""
    n, cap, dem, dist = inst["n_customers"], inst["capacity"], inst["demands"], inst["distances"]
    left = set(range(1, n + 1))
    routes = []
    while left:
        route, pos, rem = [], 0, cap
        while True:
            fits = [c for c in left if dem[c] <= rem]
            if not fits:
                break
            c = min(fits, key=lambda x: (dist[pos][x], x))
            route.append(c)
            left.discard(c)
            rem -= dem[c]
            pos = c
        routes.append(route)
    return {"routes": routes}


def random_routes(inst: Instance, rng: random.Random) -> Dict[str, Any]:
    """A random customer order cut into consecutive routes whenever the next
    customer would exceed the capacity. Always feasible."""
    n, cap, dem = inst["n_customers"], inst["capacity"], inst["demands"]
    order = list(range(1, n + 1))
    rng.shuffle(order)
    routes: List[List[int]] = [[]]
    load = 0
    for c in order:
        if load + dem[c] > cap:
            routes.append([])
            load = 0
        routes[-1].append(c)
        load += dem[c]
    return {"routes": routes}


class CVRP(Family):
    name = "cvrp"
    title = "Capacitated vehicle routing"
    sense = "min"
    objective_name = "total distance"
    presets = {
        "easy": {"n_customers": 6, "grid": 100, "max_demand": 9, "target_routes": 2},
        "medium": {"n_customers": 9, "grid": 100, "max_demand": 9, "target_routes": 3},
        "hard": {"n_customers": 12, "grid": 100, "max_demand": 9, "target_routes": 4},
    }

    def generate_instance(self, rng: random.Random, p: Dict[str, Any]) -> Instance:
        n, grid = p["n_customers"], p["grid"]
        if not 1 <= n <= 16:
            raise ValueError("n_customers must be in 1..16 (the exact solver is exponential)")
        pts = [(rng.randint(0, grid), rng.randint(0, grid)) for _ in range(n + 1)]
        demands = [0] + [rng.randint(1, p["max_demand"]) for _ in range(n)]
        total = sum(demands)
        cap = max(max(demands), -(-total // max(1, p["target_routes"])) + rng.randint(0, 3))
        dist = [[euc2d(a, b) for b in pts] for a in pts]
        return {
            "n_customers": n,
            "capacity": cap,
            "coordinates": [list(x) for x in pts],
            "demands": demands,
            "distances": dist,
        }

    def render_prompt(self, inst: Instance) -> str:
        n = inst["n_customers"]
        rows = [[i, inst["coordinates"][i][0], inst["coordinates"][i][1], inst["demands"][i]] for i in range(n + 1)]
        table = fmt_table(["node", "x", "y", "demand"], rows)
        dist = fmt_table(["from\\to"] + [str(i) for i in range(n + 1)], [[i] + inst["distances"][i] for i in range(n + 1)])
        return "\n\n".join(
            [
                f"Capacitated vehicle routing. A depot (node 0) serves {n} customers (nodes 1..{n}). "
                f"Each vehicle has capacity {inst['capacity']}, starts and ends at the depot, and any "
                f"number of vehicles may be used.",
                "Nodes (node 0 is the depot):\n" + table,
                "Distance matrix (Euclidean distance rounded to the nearest integer):\n" + dist,
                "Rules: every customer is visited exactly once by exactly one vehicle; the total demand "
                "on a route must not exceed the capacity.",
                "Objective: minimise the total distance travelled by all vehicles (each route goes "
                "depot -> customers in the listed order -> depot).",
                'Answer format: {"routes": [[...], ...]}, one list of customer numbers per vehicle, in '
                'visiting order, without the depot, e.g. {"routes": [[3, 1], [2, 5, 4]]}.',
                ANSWER_FOOTER,
            ]
        )

    def answer_keys(self) -> Tuple[str, ...]:
        return ("routes",)

    def check(self, inst: Instance, answer: Any) -> Check:
        return check_routes(inst, answer)

    def solve(self, inst: Instance, time_limit: float) -> Reference:
        return solve_cvrp(inst)

    def heuristic(self, inst: Instance) -> Dict[str, Any]:
        return nearest_neighbour(inst)

    def random_solution(self, inst: Instance, rng: random.Random) -> Dict[str, Any]:
        return random_routes(inst, rng)


register_family(CVRP())
