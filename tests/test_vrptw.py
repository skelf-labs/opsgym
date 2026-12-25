"""Routing with time windows, before registration as an environment."""

import hashlib
import json

import pytest

from opsgym import DIFFICULTIES, FAMILIES, generate, get_family, split_seeds, verify
from opsgym.core import make_rng
from opsgym.families._util import MAX_VIOLATIONS
from opsgym.families.vrptw import generate_with_witness


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_train_witnesses(difficulty):
    for seed in split_seeds("train", 200):
        task = generate("vrptw", seed, difficulty)
        rng = make_rng("opsgym", "vrptw", "v0", difficulty, seed)
        inst, witness = generate_with_witness(rng, task.params)
        assert task.instance == inst
        assert "routes" not in inst and "witness" not in inst
        assert task.prompt.isascii()
        score = verify(task, witness, reward_mode="feasibility")
        assert score.feasible and score.reward == 1
        assert task.reference is None


@pytest.fixture
def instance():
    return {
        "n_customers": 2,
        "capacity": 2,
        "demands": [0, 1, 1],
        "distances": [[0, 2, 5], [2, 0, 3], [5, 3, 0]],
        "service_times": [0, 2, 1],
        "time_windows": [[0, 16], [5, 5], [10, 10]],
    }


def test_wait_and_inclusive_deadlines(instance):
    assert "vrptw" not in FAMILIES
    # Wait until 5, leave at 7, arrive at 10, finish at 11, return at 16.
    for routes, distance, vehicles in (([[1, 2]], 10, 1), ([[1], [], [2]], 14, 2)):
        check = get_family("vrptw").check(instance, {"routes": routes})
        assert check.feasible and check.objective == distance
        assert check.metrics["vehicles"] == vehicles


def test_violations(instance):
    check = get_family("vrptw").check
    answer = {"routes": [[1, 2]]}
    assert check(instance, {"routes": [[1]]}).violations == ["customer 2 is not visited"]
    assert check(dict(instance, capacity=1), answer).violations == ["route 0: load 2 exceeds capacity 1"]
    instance["time_windows"][0][1] = 15
    assert check(instance, answer).violations == ["route 0: returns to the depot at 16, after the horizon at 15"]
    instance["time_windows"][0][1] = 16
    instance["time_windows"][2] = [8, 9]
    assert check(instance, answer).violations == ["route 0: arrives at customer 2 at 10, after its window closes at 9"]


def test_malformed_answers(instance):
    check = get_family("vrptw").check
    for routes in (None, "1 2", [1, 2], [[True, 2]], [[1.0, 2]], [[{}]], [[10**5000]], [[1, 1, 2]]):
        assert check(instance, {"routes": routes}).violations
    errors = check(instance, {"routes": [[0] * MAX_VIOLATIONS]}).violations
    assert len(errors) == MAX_VIOLATIONS + 1
    assert errors[-1] == "... and 2 more violations"


@pytest.mark.parametrize("difficulty,expected", [
    ("easy", "c61e86f237d34874"),
    ("medium", "4e1d14618efe30d4"),
    ("hard", "8c7dc578b032613b"),
])
def test_golden_seed0(difficulty, expected):
    task = generate("vrptw", 0, difficulty)
    assert task.to_dict() == generate("vrptw", 0, difficulty).to_dict()
    data = json.dumps([task.instance, task.prompt], sort_keys=True).encode()
    assert hashlib.sha256(data).hexdigest()[:16] == expected
