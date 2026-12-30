"""Exercise the new policy in the baseline runner without evaluating on test seeds."""

import csv
import importlib.util
from pathlib import Path

import pytest

from opsgym import splits


@pytest.fixture
def bench():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("opsgym_benchmark", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_swap_chain_differences_are_paired_by_seed(bench):
    # Each seed gains exactly 0.5, though each policy has nonzero variance.
    rows = [
        dict(family="roster_repair", difficulty="hard", policy=policy, seed=seed,
             feasible=1, reward=reward, gap=1 - reward)
        for policy, rewards in [
            ("greedy", [(1, 0.0), (2, 0.5)]),
            ("random", [(1, 0.0), (2, 0.0)]),
            ("swap_chain", [(2, 1.0), (1, 0.5)]),
        ]
        for seed, reward in rewards
    ]
    summary = bench.summarise(rows, {})
    assert "| hard | 0.500 ± 0.000 |" in summary
    assert any(line.endswith("| swap_chain |") for line in summary.splitlines())
    with pytest.raises(ValueError, match="same seeds"):
        bench.summarise(rows[:-1], {})


def test_check_committed_uses_separate_swap_rows(bench, tmp_path, monkeypatch):
    # Use dev rows as stand-ins for the two receipts. A copy in the new
    # file must never mask a mismatch against the original greedy rows.
    monkeypatch.setattr(bench, "HERE", tmp_path)
    args = ["--families", "roster_repair", "--difficulties", "easy", "--seeds", "1"]
    with splits.sealed(), splits.watch() as seen:
        assert bench.main(args + ["--split", "dev", "--out-dir", str(tmp_path)]) == 0
    assert not seen
    with (tmp_path / "baselines_v0_dev.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {row["policy"] for row in rows} == {"random", "greedy", "swap_chain", "noop", "optimum"}
    original = tmp_path / "results"
    extra = original / "roster_repair_swap"
    extra.mkdir(parents=True)
    for directory in (original, extra):
        with (directory / "baselines_v0.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=bench.FIELDS)
            writer.writeheader()
            for row in rows:
                if directory == extra:
                    writer.writerow(row if row["policy"] == "swap_chain" else dict(row, reward="ignored"))
                elif row["policy"] != "swap_chain":
                    writer.writerow(row)
    monkeypatch.setattr(bench, "run_cell", lambda _: rows)
    assert bench.main(args + ["--check-committed"]) == 0
    next(r for r in rows if r["policy"] == "swap_chain")["reward"] = "wrong"
    assert bench.main(args + ["--check-committed"]) == 1
