"""Capacitated routing with service windows and a depot return deadline."""

from __future__ import annotations

import random
from typing import Any, Dict, Tuple

from ..core import Check, Family, register_family
from ._util import ANSWER_FOOTER, Violations, fmt_table
from .cvrp import CVRP, Instance, check_routes, random_routes


def generate_with_witness(rng: random.Random, p: Dict[str, Any]) -> Tuple[Instance, Dict[str, Any]]:
    """Place each window around a feasible service start on a capacity-safe route."""
    inst = CVRP().generate_instance(rng, p)
    witness = random_routes(inst, rng)
    dist = inst["distances"]
    service = [0] + [rng.randint(1, 10) for _ in range(inst["n_customers"])]
    windows = [[0, 0] for _ in service]
    horizon = 0
    for route in witness["routes"]:
        t, prev = 0, 0
        for c in route:
            arrival = t + dist[prev][c]
            ready = max(0, arrival + rng.randint(-20, 10))
            start = max(arrival, ready)
            windows[c] = [ready, start + rng.randint(5, 30)]
            t, prev = start + service[c], c
        horizon = max(horizon, t + dist[prev][0])
    windows[0] = [0, horizon]
    inst.update(service_times=service, time_windows=windows)
    return inst, witness


class VRPTW(Family):
    name = "vrptw"
    title = "Capacitated vehicle routing with time windows"
    sense = "min"
    objective_name = "total distance"
    presets = CVRP.presets

    def generate_instance(self, rng: random.Random, p: Dict[str, Any]) -> Instance:
        return generate_with_witness(rng, p)[0]

    def render_prompt(self, inst: Instance) -> str:
        n = inst["n_customers"]
        rows = [
            [i, *inst["coordinates"][i], inst["demands"][i], inst["service_times"][i], *inst["time_windows"][i]]
            for i in range(n + 1)
        ]
        table = fmt_table(["node", "x", "y", "demand", "service", "ready", "due"], rows)
        matrix = fmt_table(["from\\to"] + [str(i) for i in range(n + 1)], [[i] + row for i, row in enumerate(inst["distances"])])
        return "\n\n".join([
            f"Capacitated vehicle routing with time windows. Serve customers 1..{n} from depot 0. "
            f"Use any number of vehicles, each with capacity {inst['capacity']}.",
            "Nodes (node 0 is the depot)\n" + table,
            "Distance and travel time (rounded Euclidean distance)\n" + matrix,
            "Visit every customer exactly once. Each route's total demand must fit the vehicle. "
            "Leave the depot at time 0. If early, wait until ready. Start service no later than due, "
            f"then spend the listed service time. Return to the depot by time {inst['time_windows'][0][1]}.",
            "Minimise total distance including all depot trips. Waiting and service add no distance.",
            'Return {"routes": [[...], ...]} with one list of customer numbers per vehicle in visiting order. '
            'Omit the depot.',
            ANSWER_FOOTER,
        ])

    def answer_keys(self) -> Tuple[str, ...]:
        return ("routes",)

    def check(self, inst: Instance, answer: Any) -> Check:
        base = check_routes(inst, answer)
        if not base.feasible:
            return base
        dist, windows = inst["distances"], inst["time_windows"]
        horizon = windows[0][1]
        v = Violations()
        for i, route in enumerate(answer["routes"]):
            t, prev = 0, 0
            for c in route:
                arrival = t + dist[prev][c]
                ready, due = windows[c]
                if arrival > due:
                    v.add(f"route {i}: arrives at customer {c} at {arrival}, after its window closes at {due}")
                t, prev = max(arrival, ready) + inst["service_times"][c], c
            returned = t + dist[prev][0]
            if returned > horizon:
                v.add(f"route {i}: returns to the depot at {returned}, after the horizon at {horizon}")
        return Check(v.finish(), base.objective, base.metrics)

    # Part 2 supplies the solver and baselines. Family's stubs raise NotImplementedError.


register_family(VRPTW())
