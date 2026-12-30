"""Perturb-and-repair for shift rosters.

A feasible base roster (the generator's hidden feasible roster, improved by a
deterministic local search) is computed for a rostering instance. Then seeded
disruptions are injected, each of which on its own makes the roster infeasible:

* ``absence``: an employee becomes unavailable on a day they are rostered;
* ``demand``: the required staff for one (day, shift) rises by one.

Each disruption is only injected if someone could cover it, so the disrupted
instance stays feasible. The agent must return a feasible roster; the objective
is the roster cost plus ``change_cost`` for every employee-day that differs from
the current roster, i.e. repair with as little disruption as possible.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..core import Check, Family, Reference, register_family
from ._util import ANSWER_FOOTER
from .rostering import (
    OFF,
    Rostering,
    can_take,
    check_roster,
    generate_with_witness,
    marginal_cost,
    render_data,
    render_rules,
    roster_answer_format,
    roster_cost,
    roster_violations,
    solve_roster,
)

Instance = Dict[str, Any]
Moves = Tuple[Tuple[int, str], ...]
MAX_CHAIN = 3
MAX_CHAIN_ATTEMPTS = 64


def improve(inst: Instance, roster: List[str], passes: int = 20) -> List[str]:
    """Deterministic local search from a feasible roster: drop assignments that are
    not needed for coverage, and hand an assignment to a cheaper eligible employee.
    Every move keeps the roster feasible and strictly lowers its cost."""
    rows = [list(r) for r in roster]
    shifts = inst["shifts"]
    ne, nd = inst["n_employees"], inst["n_days"]
    for _ in range(passes):
        moved = False
        for d in range(nd):
            for si, s in enumerate(shifts):
                for e in range(ne):
                    if rows[e][d] != s:
                        continue
                    have = sum(1 for x in range(ne) if rows[x][d] == s)
                    if have > inst["requirements"][d][si]:
                        rows[e][d] = OFF
                        moved = True
                        continue
                    cur = marginal_cost(inst, e, d, s)
                    rows[e][d] = OFF
                    best: Optional[Tuple[int, int]] = None
                    for e2 in range(ne):
                        if e2 != e and can_take(inst, rows, e2, d, s):
                            c = marginal_cost(inst, e2, d, s)
                            if c < cur and (best is None or (c, e2) < best):
                                best = (c, e2)
                    if best is None:
                        rows[e][d] = s
                    else:
                        rows[best[1]][d] = s
                        moved = True
        if not moved:
            break
    return ["".join(r) for r in rows]


def _count(rows: List[List[str]], d: int, s: str) -> int:
    return sum(1 for r in rows if r[d] == s)


def changes(plan: List[str], roster: List[str]) -> int:
    return sum(1 for a, b in zip(plan, roster) for x, y in zip(a, b) if x != y)


def _without_absences(inst: Instance) -> List[List[str]]:
    rows = [list(r) for r in inst["current_plan"]]
    for row, unavailable in zip(rows, inst["unavailable"]):
        for day in unavailable:
            row[day] = OFF
    return rows


def _chains(
    inst: Instance, rows: List[List[str]], day: int, shift: str, path: Tuple[str, ...] = ()
) -> Iterator[Tuple[int, int, Moves]]:
    """Yield (length, cost change, moves) for each chain filling one vacancy.

    Each move covers the vacancy and opens one on the employee's old shift,
    unless they were off or that shift has spare staff. A simple path visits
    each shift once, so each employee moves at most once and can be checked
    against the rows before this chain. Sorting breaks cost ties by employee ID.
    """
    path = path + (shift,)
    for e, row in enumerate(rows):
        old = row[day]
        if old in path:
            continue  # A repeated shift would just cycle the vacancy.
        row[day] = OFF
        eligible = can_take(inst, rows, e, day, shift)
        row[day] = old
        if not eligible:
            continue
        original = inst["current_plan"][e][day]
        cost = marginal_cost(inst, e, day, shift)
        if old != OFF:
            cost -= marginal_cost(inst, e, day, old)
        if old == original:
            cost += inst["change_cost"]
        elif shift == original:
            cost -= inst["change_cost"]
        move = ((e, shift),)
        if old == OFF or _count(rows, day, old) > inst["requirements"][day][inst["shifts"].index(old)]:
            yield 1, cost, move
        elif len(path) < MAX_CHAIN:
            for length, extra, tail in _chains(inst, rows, day, old, path):
                yield length + 1, cost + extra, move + tail


def describe(dis: Dict[str, Any]) -> str:
    if dis["type"] == "absence":
        return f"Employee {dis['employee']} is now unavailable on day {dis['day']}."
    return f"Day {dis['day']} shift {dis['shift']} now needs {dis['new_required']} staff (was {dis['old_required']})."


class RosterRepair(Family):
    name = "roster_repair"
    title = "Roster repair"
    sense = "min"
    objective_name = "roster cost + change cost"
    repair = True
    presets = {
        "easy": {**Rostering.presets["easy"], "n_disruptions": 1, "change_cost": 10, "show_violations": True,
                 "prefer_chains": False},
        "medium": {**Rostering.presets["medium"], "n_disruptions": 2, "change_cost": 10, "show_violations": True,
                   "prefer_chains": True},
        "hard": {**Rostering.presets["hard"], "n_disruptions": 3, "change_cost": 10, "show_violations": False,
                 "prefer_chains": True},
    }

    def generate_instance(self, rng: random.Random, p: Dict[str, Any]) -> Instance:
        # Redraw (deterministically, from the same rng stream) in the rare case that
        # no disruption can be injected, e.g. an instance with nobody rostered.
        for _ in range(20):
            inst = self._attempt(rng, p)
            if inst is not None:
                return inst
        raise RuntimeError("could not generate a repair instance")

    def _attempt(self, rng: random.Random, p: Dict[str, Any]) -> Optional[Instance]:
        inst, hidden = generate_with_witness(rng, p)
        plan = improve(inst, hidden)
        if roster_violations(inst, plan):  # pragma: no cover - improve() preserves feasibility
            raise RuntimeError("base roster is infeasible")
        inst = copy.deepcopy(inst)
        witness = [list(r) for r in plan]
        disruptions: List[Dict[str, Any]] = []
        for _ in range(p["n_disruptions"]):
            kinds = ["absence", "demand"] if rng.random() < 0.6 else ["demand", "absence"]
            dis = None
            for kind in kinds:
                dis = self._inject(rng, inst, plan, witness, kind, p["prefer_chains"])
                if dis is not None:
                    break
            if dis is not None:
                disruptions.append(dis)
        if not disruptions:
            return None
        if roster_violations(inst, ["".join(r) for r in witness]):  # pragma: no cover - by construction
            raise RuntimeError("disrupted instance lost its feasible witness")
        inst["current_plan"] = plan
        inst["disruptions"] = disruptions
        inst["change_cost"] = p["change_cost"]
        inst["show_violations"] = bool(p["show_violations"])
        return inst

    @staticmethod
    def _cover_absence(
        rng: random.Random, inst: Instance, witness: List[List[str]], e: int, d: int, chains_only: bool
    ) -> bool:
        """Make ``e`` unavailable on day ``d`` and update ``witness`` to a feasible
        roster that covers the gap: no change needed (slack), a direct substitute,
        or a two-step chain (someone switches shift that day and a third employee
        takes their old shift). With ``chains_only`` only the chain case is
        accepted. On failure, everything is restored and False is returned."""
        ne, shifts = inst["n_employees"], inst["shifts"]
        s = witness[e][d]
        witness[e][d] = OFF
        inst["unavailable"][e].append(d)

        def short(shift: str) -> bool:
            return _count(witness, d, shift) < inst["requirements"][d][shifts.index(shift)]

        if not short(s):
            if not chains_only:
                return True
        else:
            direct = [x for x in range(ne) if x != e and can_take(inst, witness, x, d, s)]
            if direct and not chains_only:
                witness[direct[rng.randrange(len(direct))]][d] = s
                return True
            if not direct:
                movers = [x for x in range(ne) if x != e and witness[x][d] not in (OFF, s)]
                rng.shuffle(movers)
                for x in movers:
                    s2 = witness[x][d]
                    witness[x][d] = OFF
                    if can_take(inst, witness, x, d, s):
                        witness[x][d] = s
                        if not short(s2):
                            return True
                        ys = [y for y in range(ne) if y not in (e, x) and can_take(inst, witness, y, d, s2)]
                        if ys:
                            witness[ys[rng.randrange(len(ys))]][d] = s2
                            return True
                    witness[x][d] = s2
        witness[e][d] = s
        inst["unavailable"][e].pop()
        return False

    @staticmethod
    def _inject(
        rng: random.Random,
        inst: Instance,
        plan: List[str],
        witness: List[List[str]],
        kind: str,
        prefer_chains: bool = False,
    ):
        ne, nd, shifts = inst["n_employees"], inst["n_days"], inst["shifts"]
        if kind == "absence":
            cands = [(e, d) for e in range(ne) for d in range(nd) if plan[e][d] != OFF and witness[e][d] == plan[e][d]]
            rng.shuffle(cands)
            for chains_only in ((True, False) if prefer_chains else (False,)):
                for e, d in cands:
                    if RosterRepair._cover_absence(rng, inst, witness, e, d, chains_only):
                        inst["unavailable"][e].sort()
                        return {"type": "absence", "employee": e, "day": d}
            return None
        cands = [(d, s) for d in range(nd) for s in shifts]
        rng.shuffle(cands)
        for d, s in cands:
            si = shifts.index(s)
            # Only a rise that breaks the current plan counts as a disruption.
            if sum(1 for r in plan if r[d] == s) != inst["requirements"][d][si]:
                continue
            if _count(witness, d, s) > inst["requirements"][d][si]:
                inst["requirements"][d][si] += 1
                return {"type": "demand", "day": d, "shift": s, "old_required": inst["requirements"][d][si] - 1,
                        "new_required": inst["requirements"][d][si]}
            subs = [x for x in range(ne) if can_take(inst, witness, x, d, s)]
            if subs:
                witness[subs[rng.randrange(len(subs))]][d] = s
                inst["requirements"][d][si] += 1
                return {"type": "demand", "day": d, "shift": s, "old_required": inst["requirements"][d][si] - 1,
                        "new_required": inst["requirements"][d][si]}
        return None

    def render_prompt(self, inst: Instance) -> str:
        plan = "\n".join(f"employee {e}: {row}" for e, row in enumerate(inst["current_plan"]))
        parts = [
            f"Roster repair. {inst['n_employees']} employees are rostered over {inst['n_days']} days. "
            "The data below already include the disruptions.",
            render_data(inst),
            render_rules(inst),
            "Disruptions since the roster was published:\n" + "\n".join("- " + describe(d) for d in inst["disruptions"]),
            "Current roster (one string per employee; character d is the shift on day d, '-' = off):\n" + plan,
        ]
        if inst["show_violations"]:
            viol = roster_violations(inst, inst["current_plan"])
            parts.append("The current roster is no longer feasible:\n" + "\n".join("- " + x for x in viol))
        else:
            parts.append("The current roster is no longer feasible.")
        parts += [
            "Task: return a feasible roster. Objective: minimise the total cost = the sum of each worked shift's "
            f"cost for that employee, plus {inst['off_request_penalty']} for every worked day the employee asked to "
            f"have off, plus {inst['change_cost']} for every (employee, day) entry that differs from the current roster.",
            roster_answer_format(inst),
            ANSWER_FOOTER,
        ]
        return "\n\n".join(parts)

    def answer_keys(self) -> Tuple[str, ...]:
        return ("roster",)

    def check(self, inst: Instance, answer: Any) -> Check:
        c = check_roster(inst, answer)
        if c.objective is None:
            return c
        n_changed = changes(inst["current_plan"], answer["roster"])
        c.metrics["changed_entries"] = n_changed
        c.metrics["roster_cost"] = c.objective
        return Check(c.violations, c.objective + inst["change_cost"] * n_changed, c.metrics)

    def solve(self, inst: Instance, time_limit: float) -> Reference:
        return solve_roster(inst, time_limit, plan=inst["current_plan"], change_cost=inst["change_cost"])

    def _repair(self, inst: Instance, rng: Optional[random.Random]) -> Dict[str, Any]:
        """Unassign rostered employees who became unavailable, then fill each short
        (day, shift) with an eligible employee: cheapest by shift cost (ties: lower
        number), or uniformly at random when ``rng`` is given."""
        rows = _without_absences(inst)
        for d in range(inst["n_days"]):
            for si, s in enumerate(inst["shifts"]):
                while _count(rows, d, s) < inst["requirements"][d][si]:
                    cands = [e for e in range(inst["n_employees"]) if can_take(inst, rows, e, d, s)]
                    if not cands:
                        break
                    if rng is None:
                        e = min(cands, key=lambda e: (marginal_cost(inst, e, d, s), e))
                    else:
                        e = cands[rng.randrange(len(cands))]
                    rows[e][d] = s
        return {"roster": ["".join(r) for r in rows]}

    def heuristic(self, inst: Instance) -> Dict[str, Any]:
        return self._repair(inst, None)

    def random_solution(self, inst: Instance, rng: random.Random) -> Dict[str, Any]:
        return self._repair(inst, rng)

    def _swap_chain(self, inst: Instance) -> Dict[str, Any]:
        """Try direct substitutes first, then short chains. Stop at the first complete repair."""
        rows = _without_absences(inst)
        gaps = [
            (day, shift)
            for day, requirements in enumerate(inst["requirements"])
            for shift, need in zip(inst["shifts"], requirements)
            for _ in range(need - _count(rows, day, shift))
        ]
        attempts = 0

        def fill(pending: List[Tuple[int, str]]) -> bool:
            nonlocal attempts
            if not pending:
                return True
            # Fixing a neighbouring day can unlock a previously forbidden shift.
            # Try another gap first if every chain here leads to a dead end.
            for i, (day, shift) in enumerate(pending):
                for _, _, moves in sorted(_chains(inst, rows, day, shift)):
                    if attempts >= MAX_CHAIN_ATTEMPTS:
                        return False
                    attempts += 1
                    before = [(e, rows[e][day]) for e, _ in moves]
                    for e, new in moves:
                        rows[e][day] = new
                    if fill(pending[:i] + pending[i + 1:]):
                        return True
                    for e, old in before:
                        rows[e][day] = old
            return False

        if not fill(gaps):
            return self.heuristic(inst)
        return {"roster": ["".join(row) for row in rows]}

    def baselines(self):
        return {
            "noop": lambda inst, rng=None: {"roster": list(inst["current_plan"])},
            "swap_chain": self._swap_chain,
        }


register_family(RosterRepair())

__all__ = ["RosterRepair", "roster_cost", "changes"]
