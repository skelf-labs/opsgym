"""Direct replacements, same-day chains and interacting vacancies."""

from copy import deepcopy

import pytest

from opsgym import get_family
from opsgym.families import roster_repair


def _absence(plan):
    # Day 1 loses employee 0. A worker who did a late or night shift on
    # day 0 cannot fill that early shift, even if free on day 1.
    n = len(plan)
    return {
        "current_plan": plan,
        "n_employees": n,
        "n_days": 2,
        "shifts": list("ELN"),
        "requirements": [[sum(row[d] == s for row in plan) for s in "ELN"] for d in range(2)],
        "unavailable": [[1]] + [[] for _ in plan[1:]],
        "max_days": [2] * n,
        "max_consecutive": 2,
        "forbidden_sequences": [["L", "E"], ["N", "E"], ["N", "L"]],
        "costs": [[1, 1, 1] for _ in plan],
        "off_requests": [[] for _ in plan],
        "off_request_penalty": 5,
        "change_cost": 10,
    }


@pytest.mark.parametrize("plan, expected", [
    (["-E", "-L", "L-"], ["--", "-E", "LL"]),
    (["-E", "-L", "LN", "N-"], ["--", "-E", "LL", "NN"]),
])
def test_swap_chain_fills_a_gap_that_greedy_cannot(plan, expected):
    fam = get_family("roster_repair")
    inst = _absence(plan)
    original = deepcopy(inst)
    assert not fam.check(inst, fam.heuristic(inst)).feasible
    answer = fam.baselines()["swap_chain"](inst)
    assert fam.check(inst, answer).feasible
    assert answer == {"roster": expected}
    assert inst == original


def test_swap_chain_prefers_a_direct_substitute():
    fam = get_family("roster_repair")
    inst = _absence(["-E", "-L", "L-", "--"])
    inst["costs"][3][0] = 20  # the two-step chain would cost less
    greedy = fam.heuristic(inst)
    assert fam.check(inst, greedy).feasible
    assert fam.baselines()["swap_chain"](inst) == greedy


def test_swap_chain_undoes_a_move_that_blocks_the_next_day():
    # Only employee 1 can work on day 1. Greedy spends their one day on day 0.
    fam = get_family("roster_repair")
    inst = _absence(["EE", "--", "--"])
    inst["unavailable"] = [[0, 1], [], [1]]
    inst["max_days"] = [2, 1, 1]
    assert not fam.check(inst, fam.heuristic(inst)).feasible
    answer = fam.baselines()["swap_chain"](inst)
    assert answer["roster"] == ["--", "-E", "E-"]
    assert fam.check(inst, answer).feasible


def test_swap_chain_can_fix_the_second_day_first():
    # Nobody can take night 0 until employee 1's late shift on day 1
    # moves to employee 2. Night followed by late is forbidden.
    fam = get_family("roster_repair")
    inst = _absence(["NN", "-L", "--"])
    inst["unavailable"] = [[0, 1], [], [0]]
    answer = fam.baselines()["swap_chain"](inst)
    assert answer["roster"] == ["--", "NN", "-L"]
    assert fam.check(inst, answer).feasible


def test_swap_chain_prefers_lower_total_cost_and_respects_day_limits():
    fam = get_family("roster_repair")
    inst = _absence(["-E", "-L", "L-", "L-"])
    inst["off_requests"][2] = [1]
    repair = fam.baselines()["swap_chain"]
    assert repair(inst)["roster"] == ["--", "-E", "L-", "LL"]
    inst["max_days"][3] = 1
    assert repair(inst)["roster"] == ["--", "-E", "LL", "L-"]
    inst["max_consecutive"] = 1
    assert repair(inst) == fam.heuristic(inst)


def test_swap_chain_budget_exhaustion_falls_back_to_greedy(monkeypatch):
    fam = get_family("roster_repair")
    inst = _absence(["EE", "--", "--"])
    inst["unavailable"] = [[0, 1], [], [1]]
    inst["max_days"] = [2, 1, 1]
    monkeypatch.setattr(roster_repair, "MAX_CHAIN_ATTEMPTS", 1)
    assert fam.baselines()["swap_chain"](inst) == fam.heuristic(inst)
