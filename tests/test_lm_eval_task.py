"""The external lm-eval dataset/metrics bridge; offline dev seeds only."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("datasets")
pytest.importorskip("lm_eval")

import opsgym  # noqa: E402
from opsgym import splits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "integrations" / "lm_eval"
SPEC = importlib.util.spec_from_file_location("opsgym_lm_eval_utils", PATH / "opsgym" / "utils.py")
utils = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(utils)


def _answer(row):
    task = opsgym.Task.from_dict(json.loads(row["task"]))
    return json.dumps(task.reference.solution)


def test_load_and_score(tmp_path):
    with splits.sealed():
        ds = utils.load("knapsack", "easy", "dev", 3, cache_dir=tmp_path)["test"]
        assert len(ds) == 3
        assert ds.column_names == ["prompt", "task"]
        for i, row in enumerate(ds):
            task = opsgym.Task.from_dict(json.loads(row["task"]))
            assert task.seed == 10_000 + i
            assert row["prompt"] == task.prompt
            assert utils.process_results(row, [_answer(row)]) == {"reward": 1.0, "feasible": 1.0, "optimal": 1.0}
            assert utils.process_results(row, ["not JSON"]) == {"reward": 0.0, "feasible": 0.0, "optimal": 0.0}
            assert utils.process_results(row, []) == {"reward": 0.0, "feasible": 0.0, "optimal": 0.0}


def test_cache_reuses_overlapping_rows_and_preserves_provenance(tmp_path, monkeypatch):
    with splits.sealed():
        a = utils.load("knapsack", "easy", "dev", 2, cache_dir=tmp_path)["test"]
        real = opsgym.generate
        calls = []

        def track(*args, **kwargs):
            calls.append(args[1])
            return real(*args, **kwargs)

        monkeypatch.setattr(opsgym, "generate", track)
        b = utils.load("knapsack", "easy", "dev", 2, offset=1, cache_dir=tmp_path)["test"]
        assert b[0] == a[1]
        assert calls == [10002]
        assert len(list(tmp_path.glob("*.json"))) == 3
        # Same seed but different solve budget, split, difficulty and package version.
        utils.load("knapsack", "easy", "dev", 1, cache_dir=tmp_path, time_limit=3)
        utils.load("knapsack", "easy", "train", 1, cache_dir=tmp_path)
        utils.load("knapsack", "medium", "dev", 1, cache_dir=tmp_path)
        monkeypatch.setattr(opsgym, "__version__", "new-version")
        utils.load("knapsack", "easy", "dev", 1, cache_dir=tmp_path)
        assert len(list(tmp_path.glob("*.json"))) == 7
        assert calls == [10002, 10000, 20000, 10000, 10000]


def test_corrupt_or_mismatched_cache_is_regenerated(tmp_path):
    with splits.sealed():
        first = utils.load("knapsack", "easy", "dev", 1, cache_dir=tmp_path)["test"][0]
        (path,) = tmp_path.glob("*.json")
        path.write_text("not json", encoding="utf-8")
        assert utils.load("knapsack", "easy", "dev", 1, cache_dir=tmp_path)["test"][0] == first
        data = json.loads(path.read_text(encoding="utf-8"))
        data["task"]["prompt"] = "corrupted prompt"
        path.write_text(json.dumps(data), encoding="utf-8")
        assert utils.load("knapsack", "easy", "dev", 1, cache_dir=tmp_path)["test"][0] == first
        data = json.loads(path.read_text(encoding="utf-8"))
        data["provenance"]["seed"] += 1
        path.write_text(json.dumps(data), encoding="utf-8")
        assert utils.load("knapsack", "easy", "dev", 1, cache_dir=tmp_path)["test"][0] == first


def test_seal_checks_before_any_cache_access(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("cache should not be touched with sealed test seeds")

    monkeypatch.setattr(utils, "_read_cache", fail)
    with splits.sealed(), pytest.raises(splits.SealedSeedError):
        utils.load("knapsack", "easy", num_tasks=1, cache_dir=tmp_path)


@pytest.mark.parametrize("kwargs", [{"time_limit": 0}, {"time_limit": float("inf")}, {"offset": 10_000}])
def test_bad_config(tmp_path, kwargs):
    with splits.sealed(), pytest.raises(ValueError):
        utils.load("knapsack", "easy", "dev", 1, cache_dir=tmp_path, **kwargs)


def test_empty_schema(tmp_path):
    ds = utils.load("knapsack", "easy", "dev", 0, cache_dir=tmp_path)["test"]
    assert len(ds) == 0 and ds.column_names == ["prompt", "task"]


def test_harness_offline(tmp_path):
    lm_eval = pytest.importorskip("lm_eval")
    from lm_eval.tasks import TaskManager

    # Explicit metadata is needed so even the CLI-like end-to-end smoke test
    # never reads a test seed.
    with splits.sealed():
        result = lm_eval.simple_evaluate(
            model="dummy",
            tasks=["opsgym_knapsack_easy"],
            task_manager=TaskManager(
                include_path=str(PATH), include_defaults=False,
                metadata={"split": "dev", "num_tasks": 3, "cache_dir": str(tmp_path)},
            ),
            bootstrap_iters=0,
            limit=3,
            log_samples=False,
        )
    metrics = result["results"]["opsgym_knapsack_easy"]
    assert all(metrics[f"{name},none"] == 0.0 for name in ("reward", "feasible", "optimal"))

def test_harness_reference_aggregate(tmp_path):
    lm_eval = pytest.importorskip("lm_eval")
    from lm_eval.models.dummy import DummyLM
    from lm_eval.tasks import TaskManager

    with splits.sealed():
        rows = utils.load("knapsack", "easy", "dev", 3, cache_dir=tmp_path)["test"]
        answers = {row["prompt"].strip(): _answer(row) for row in rows}

        class ReferenceDummy(DummyLM):
            def generate_until(self, requests, disable_tqdm=False):
                return [answers[r.arguments[0].strip()] for r in requests]

        manager = TaskManager(
            include_path=str(PATH), include_defaults=False,
            metadata={"split": "dev", "num_tasks": 3, "cache_dir": str(tmp_path)},
        )
        result = lm_eval.simple_evaluate(
            model=ReferenceDummy(),
            tasks=["opsgym_knapsack_easy"],
            task_manager=manager,
            limit=3,
            bootstrap_iters=0,
            log_samples=False,
        )
    metrics = result["results"]["opsgym_knapsack_easy"]
    assert all(metrics[f"{name},none"] == 1.0 for name in ("reward", "feasible", "optimal"))

def test_group_discovers_all_base_families(tmp_path):
    lm_eval = pytest.importorskip("lm_eval")
    from lm_eval.tasks import TaskManager

    manager = TaskManager(
        include_path=str(PATH), include_defaults=False,
        metadata={"split": "dev", "num_tasks": 1, "cache_dir": str(tmp_path)},
    )
    names = {
        f"opsgym_{family}_{difficulty}"
        for family in opsgym.FAMILIES
        for difficulty in opsgym.DIFFICULTIES
    }
    assert names <= set(manager.all_tasks)
    with splits.sealed():
        loaded = manager.load(["opsgym"])
    assert set(loaded["tasks"]) == {f"opsgym_{family}_easy" for family in opsgym.FAMILIES}

    with splits.sealed():
        result = lm_eval.simple_evaluate(
            model="dummy",
            tasks=["opsgym"],
            task_manager=manager,
            bootstrap_iters=0,
            log_samples=False,
        )
    metrics = result["groups"]["opsgym"]
    assert all(metrics[f"{name},none"] == 0.0 for name in ("reward", "feasible", "optimal"))
