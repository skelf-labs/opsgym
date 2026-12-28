"""The sealed test split of the 42 base IDs (quality bar Q5).

The base families keep their seed table (test 0..9,999, dev 10,000..19,999, train
20,000+). The test split is read only by final evaluation code. These tests fail
if development code reads it:

* ``opsgym.splits.sealed()`` makes ``opsgym.generate`` refuse test seeds;
* every Gymnasium ID's default split, the reasoning-gym dataset's default seed, the
  dev and train exports, stream training and the ``--split dev`` benchmark path
  generate no test-split task (a tripwire records every request);
* the heuristics and random baselines are functions of the instance only: no
  family module names a seed range, a split or the generator entry point;
* only the evaluation files listed in ``EVALUATION_READERS`` name the test split.
"""

import ast
import importlib.util
import json
import multiprocessing
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gymnasium as gym
import pytest

import opsgym
from opsgym import splits
from opsgym.envs import env_id
from opsgym.export import iter_rows
from opsgym.integrations.reasoning_gym import OpsGymConfig, OpsGymDataset

ROOT = Path(__file__).resolve().parents[1]

#: Final-evaluation code, allowed to name the test split (see docs/environment.md#sealed-evaluation).
EVALUATION_READERS = {
    "src/opsgym/splits.py",  # the table itself
    "src/opsgym/roles/seal.py",  # the roles line's own table and seal
    "src/opsgym/streams/seal.py",  # the streams' evaluation range
    "src/opsgym/baselines/llm.py",  # the language-model harness (evaluation)
    "src/opsgym/cli.py",  # `opsgym export --split test` writes an evaluation set
    "src/opsgym_verifiers/taskset.py",  # an evaluation taskset by default
    "integrations/lm_eval/opsgym/utils.py",  # external evaluation task group
    "benchmarks/benchmark.py",  # the committed baselines
    "benchmarks/roles_benchmark.py",
    "benchmarks/streams_benchmark.py",
    "train/eval_checkpoint.py",  # final evaluation of a trained checkpoint (training code: tests/test_train_seal.py)
}


def test_sealed_refuses_test_seeds_and_only_test_seeds():
    for fam in opsgym.FAMILIES:
        with splits.sealed():
            for seed in (0, 29, 9_999):
                with pytest.raises(splits.SealedSeedError):
                    opsgym.generate(fam, seed, "easy")
            assert opsgym.generate(fam, 10_000, "easy").seed == 10_000
            assert opsgym.generate(fam, 20_000, "hard").seed == 20_000
    # Outside the seal the public API is unchanged: evaluation code and examples use test seeds.
    assert opsgym.generate("jobshop", 7, "easy").seed == 7


def test_seal_is_reentrant_and_watch_records_everything():
    with splits.watch() as seen:
        opsgym.generate("knapsack", 3, "easy")
        with splits.sealed():
            with splits.sealed():
                pass
            with pytest.raises(splits.SealedSeedError):
                opsgym.generate("knapsack", 4, "easy")
        opsgym.generate("knapsack", 10_004, "easy")
    assert seen == [("knapsack", "easy", 3), ("knapsack", "easy", 4)]
    assert not splits.is_sealed()


def _exercise_process_seal(expected):
    """Top-level worker so spawn imports it instead of inheriting thread state."""
    if expected:
        with pytest.raises(splits.SealedSeedError):
            opsgym.generate("knapsack", 3, "easy")
    else:
        assert opsgym.generate("knapsack", 3, "easy").seed == 3
    assert splits.is_sealed() is expected
    for seed in (10_000, 20_000):
        assert opsgym.generate("knapsack", seed, "easy").seed == seed


@pytest.mark.parametrize("value", [None, "0", "1"])
@pytest.mark.parametrize("worker", ["main", "thread", "spawn"])
def test_process_seal_in_main_thread_worker_and_spawn(monkeypatch, value, worker):
    if value is None:
        monkeypatch.delenv("OPSGYM_SEAL_TEST", raising=False)
    else:
        monkeypatch.setenv("OPSGYM_SEAL_TEST", value)
    expected = value == "1"
    if worker == "main":
        _exercise_process_seal(expected)
        return
    if worker == "thread":
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(_exercise_process_seal, expected).result(timeout=30)
        return
    ctx = multiprocessing.get_context("spawn")
    process = ctx.Process(target=_exercise_process_seal, args=(expected,))
    process.start()
    try:
        process.join(timeout=30)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        process.close()


def test_process_seal_helper_preserves_thread_local_seal(monkeypatch):
    # Track the original value before the helper mutates os.environ directly.
    monkeypatch.setenv("OPSGYM_SEAL_TEST", "0")
    with splits.sealed():
        assert splits.is_sealed()
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert not executor.submit(splits.is_sealed).result(timeout=30)
        splits.seal_process()
        assert os.environ["OPSGYM_SEAL_TEST"] == "1"
    assert splits.is_sealed()
    # An inner thread-local scope must not undo the process-wide seal.
    with splits.sealed():
        assert splits.is_sealed()
    assert splits.is_sealed()
    monkeypatch.delenv("OPSGYM_SEAL_TEST")
    assert not splits.is_sealed()


def _answer(info):
    return json.dumps(opsgym.get_family(info["family"]).heuristic(info["instance"]))


@pytest.mark.parametrize("family", opsgym.FAMILIES)
def test_gymnasium_defaults_read_no_test_seed(family):
    with splits.watch() as seen, splits.sealed():
        for diff in opsgym.DIFFICULTIES:
            for interactive in (False, True):
                env = gym.make(env_id(family, diff, interactive))
                for s in range(3):
                    _, info = env.reset(seed=s)
                    assert splits.split_of(info["task_seed"]) == "train"
                if diff == "easy" and not interactive:
                    env.step(_answer(info))  # scoring a train task touches nothing sealed
                env.close()
        dev = gym.make(env_id(family, "easy"), split="dev")
        _, info = dev.reset(seed=0)
        assert splits.split_of(info["task_seed"]) == "dev"
    assert seen == []


def test_reasoning_gym_default_reads_no_test_seed():
    with splits.watch() as seen, splits.sealed():
        for fam in opsgym.FAMILIES:
            ds = OpsGymDataset(OpsGymConfig(family=fam, size=2))
            assert ds.seed == 20_000
            entry = ds[1]
            assert entry["metadata"]["task_id"].endswith("/20001")
    assert seen == []


def test_dev_and_train_exports_read_no_test_seed():
    with splits.watch() as seen, splits.sealed():
        for split in ("dev", "train"):
            rows = list(iter_rows(split, 1, ["knapsack", "jobshop"], ["easy"], time_limit=10))
            assert rows and all(r["split"] == split for r in rows)
    assert seen == []


def test_stream_training_reads_no_test_seed():
    from opsgym.streams import StreamFeed, get_stream

    st = get_stream("ScaleDrift")
    with splits.watch() as seen, splits.sealed():
        feed = StreamFeed(st, stream_seed=0, sampler="uniform")
        for p in range(st.n_phases):
            feed.set_phase(p)
            for _ in range(5):
                next(feed).task()
    assert seen == []


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("opsgym_benchmark", ROOT / "benchmarks" / "benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_benchmark_dev_path_is_sealed():
    bench = _load_benchmark()
    with splits.watch() as seen:
        rows = bench.run_cell(("knapsack", "easy", 10_000, 10.0, True))
        assert {r["policy"] for r in rows} >= {"random", "greedy", "optimum"}
        with pytest.raises(splits.SealedSeedError):
            bench.run_cell(("knapsack", "easy", 0, 10.0, True))  # a test seed on the dev path fails
    assert seen == [("knapsack", "easy", 0)]
    # The final benchmark (the default) still reads its test seeds.
    assert bench.run_cell(("knapsack", "easy", 0, 10.0))[0]["seed"] == 0


def _family_modules():
    return sorted((ROOT / "src" / "opsgym" / "families").glob("*.py"))


def test_heuristics_and_baselines_are_functions_of_the_instance():
    """No family module (generators, checkers, greedy and random baselines) can see
    a seed range or a split, or generate a task by seed."""
    forbidden = {"splits", "SPLITS", "split_of", "split_seeds", "generate", "api"}
    for path in _family_modules():
        tree = ast.parse(path.read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        imported = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                imported |= {n.module or ""} | {a.name for a in n.names}
            elif isinstance(n, ast.Import):
                imported |= {a.name for a in n.names}
        hits = (names | {m.rsplit(".", 1)[-1] for m in imported}) & forbidden
        assert not hits, f"{path.name} references {sorted(hits)}"


def _names_test_split(tree):
    """Places where code names the test split: ``SPLITS["test"]``, ``split_seeds("test", ...)``,
    ``split="test"``, ``split: str = "test"``, and ``add_argument("--split", default="test")``."""
    def is_test(node):
        return isinstance(node, ast.Constant) and node.value == "test"

    for n in ast.walk(tree):
        if isinstance(n, ast.Subscript) and is_test(n.slice):
            yield n.lineno
        elif isinstance(n, ast.Call):
            fname = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
            if fname == "split_seeds" and n.args and is_test(n.args[0]):
                yield n.lineno
            for kw in n.keywords:
                if kw.arg == "split" and is_test(kw.value):
                    yield n.lineno
                if fname == "add_argument" and kw.arg == "default" and is_test(kw.value) and any(
                        isinstance(a, ast.Constant) and a.value == "--split" for a in n.args):
                    yield n.lineno
        elif isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "split" and is_test(n.value):
            yield n.lineno
        elif isinstance(n, ast.Compare) and any(is_test(c) for c in n.comparators) and \
                "split" in ast.unparse(n.left).lower():
            yield n.lineno


def test_only_evaluation_code_names_the_test_split():
    out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    offenders = []
    for rel in out.split():
        path = ROOT / rel
        if rel.startswith("tests/") or rel in EVALUATION_READERS or not path.exists():
            continue
        offenders += [f"{rel}:{line}" for line in _names_test_split(ast.parse(path.read_text()))]
    assert offenders == [], offenders


def test_the_scan_catches_a_reader():
    """The static scan is what makes the previous test meaningful."""
    leaky = 'seeds = list(opsgym.split_seeds("test", 30))\nenv = gym.make(i, split="test")\n'
    assert len(list(_names_test_split(ast.parse(leaky)))) == 2
