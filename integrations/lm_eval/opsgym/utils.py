"""Offline dataset and metric functions for the external lm-eval task group."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Value
import ortools

import opsgym
from opsgym import splits
from opsgym.core import DEFAULT_TIME_LIMIT


def _cache_root(cache_dir):
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "opsgym" / "lm_eval"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _read_cache(path, provenance):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["provenance"] != provenance:
            return None
        raw = data["task"]
        if data["task_sha256"] != _digest(raw):
            return None
        task = opsgym.Task.from_dict(raw)
        if (
            task.family != provenance["family"]
            or task.version != provenance["family_version"]
            or task.seed != provenance["seed"]
            or task.difficulty != provenance["difficulty"]
            or task.custom
            or task.reference is None
        ):
            return None
        return raw
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _write_cache(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same-directory replacement means readers never observe a partial JSON file.
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp_path = Path(f.name)
            json.dump(data, f, sort_keys=True, allow_nan=False)
        tmp_path.replace(path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def load(family, difficulty, split="test", num_tasks=100, offset=0, time_limit=DEFAULT_TIME_LIMIT, cache_dir=None, **_):
    """Build and solve the requested tasks; the harness's evaluation key is always 'test'."""
    fam = opsgym.get_family(family)
    if difficulty not in opsgym.DIFFICULTIES:
        raise ValueError(f"unknown difficulty {difficulty!r}")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be positive and finite")
    rows = []
    for seed in opsgym.split_seeds(split, num_tasks, offset):
        # A warm cache must not be a back door into the sealed evaluation split.
        if splits.is_test_seed(seed) and splits.is_sealed():
            splits.guard(fam.name, difficulty, seed)
        provenance = {
            "cache_schema": 1,
            "opsgym_version": opsgym.__version__,
            "ortools_version": ortools.__version__,
            "family": fam.name,
            "family_version": fam.version,
            "difficulty": difficulty,
            "split": split,
            "seed": seed,
            "time_limit": float(time_limit),
        }
        key = _digest(provenance)
        path = _cache_root(cache_dir) / f"{key}.json"
        raw = _read_cache(path, provenance)
        if raw is None:
            task = opsgym.generate(fam.name, seed, difficulty, solve=True, time_limit=time_limit)
            raw = task.to_dict()
            _write_cache(path, {"provenance": provenance, "task": raw, "task_sha256": _digest(raw)})
        else:
            splits.guard(fam.name, difficulty, seed)
        rows.append({"prompt": raw["prompt"], "task": json.dumps(raw, sort_keys=True, allow_nan=False)})
    schema = Features({"prompt": Value("string"), "task": Value("string")})
    return DatasetDict({"test": Dataset.from_dict({k: [row[k] for row in rows] for k in schema}, features=schema)})


def process_results(doc, results):
    """Score the first completion with opsgym's deterministic verifier."""
    task = opsgym.Task.from_dict(json.loads(doc["task"]))
    splits.guard(task.family, task.difficulty, task.seed)
    score = opsgym.verify(task, results[0] if results else "")
    return {"reward": score.reward, "feasible": float(score.feasible), "optimal": float(score.optimal)}
