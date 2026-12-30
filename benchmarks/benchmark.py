"""Baselines for every (family, difficulty): random, greedy, extra family baselines
(``noop`` for the repair families, ``swap_chain`` for roster repair) and the exact solver optimum.

Writes one CSV row per (family, difficulty, seed, policy) and a Markdown summary
with mean +/- 95% CI (Student t). See docs/baselines.md.

    python benchmarks/benchmark.py --seeds 30 --jobs 6
    python benchmarks/benchmark.py --seeds 2 --check-committed   # reproduce committed rows
    python benchmarks/benchmark.py --split dev --seeds 30 --jobs 6   # development runs

The default ``--split test`` is the final evaluation on the sealed test split
(seeds 0..N-1). Develop and tune heuristics with ``--split dev`` (seeds 10,000 and
up): that path runs inside ``opsgym.splits.sealed()``, so it cannot read a test
seed, and it writes ``baselines_v0_dev.*`` instead of the committed files.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import opsgym
from opsgym import DIFFICULTIES, FAMILIES, generate, get_family, verify
from opsgym.core import make_rng
from opsgym.splits import sealed, split_seeds

HERE = Path(__file__).resolve().parent
FIELDS = [
    "family", "difficulty", "seed", "policy", "parsed", "feasible", "objective", "reference_objective",
    "reference_proven_optimal", "gap", "reward", "solve_seconds",
]
#: Columns that must reproduce exactly (solve_seconds is wall-clock and does not).
DETERMINISTIC = FIELDS[:-1]

# Two-sided 95% Student t critical values.
_T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
      11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
      20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
      29: 2.045, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def t95(df: int) -> float:
    if df in _T:
        return _T[df]
    keys = sorted(_T)
    if df > keys[-1]:
        return 1.960
    lo = max(k for k in keys if k < df)
    hi = min(k for k in keys if k > df)
    w = (1 / df - 1 / hi) / (1 / lo - 1 / hi)  # interpolate in 1/df
    return _T[hi] + w * (_T[lo] - _T[hi])


def mean_ci(xs: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not xs:
        return None, None
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, None
    return m, t95(len(xs) - 1) * statistics.stdev(xs) / math.sqrt(len(xs))


def run_cell(args: Sequence) -> List[Dict[str, object]]:
    """One (family, difficulty, seed) cell. ``args`` is ``(family, difficulty, seed,
    time_limit[, seal])``; with ``seal`` true the cell runs inside
    ``opsgym.splits.sealed()`` (the development path)."""
    fam_name, diff, seed, time_limit = args[:4]
    if len(args) > 4 and args[4]:
        with sealed():
            return run_cell(tuple(args[:4]))
    fam = get_family(fam_name)
    task = generate(fam_name, seed, diff)
    ref = task.solve(time_limit)
    policies = {
        "optimum": lambda: ref.solution,
        "greedy": lambda: fam.heuristic(task.instance),
        "random": lambda: fam.random_solution(task.instance, make_rng("benchmark-random", fam_name, diff, seed)),
    }
    for name, fn in fam.baselines().items():
        policies[name] = (lambda f: lambda: f(task.instance))(fn)
    rows = []
    for name, fn in policies.items():
        s = verify(task, fn())
        rows.append({
            "family": fam_name, "difficulty": diff, "seed": seed, "policy": name,
            "parsed": int(s.parsed), "feasible": int(s.feasible),
            "objective": "" if s.objective is None else s.objective,
            "reference_objective": ref.objective,
            "reference_proven_optimal": int(ref.proven_optimal),
            "gap": "" if s.gap is None else f"{s.gap:.6f}",
            "reward": f"{s.reward:.6f}",
            "solve_seconds": f"{ref.seconds:.3f}" if name == "optimum" else "",
        })
    return rows


POLICY_ORDER = ["random", "greedy", "swap_chain", "noop", "optimum"]


def fmt(m: Optional[float], ci: Optional[float], pct: bool = False) -> str:
    if m is None:
        return "n/a"
    k = 100.0 if pct else 1.0
    if ci is None:
        return f"{m * k:.1f}" if pct else f"{m:.3f}"
    return f"{m * k:.1f} ± {ci * k:.1f}" if pct else f"{m:.3f} ± {ci:.3f}"


def summarise(rows: List[Dict[str, object]], meta: Dict[str, str]) -> str:
    groups: Dict[Tuple[str, str, str], List[Dict[str, object]]] = {}
    for r in rows:
        groups.setdefault((str(r["family"]), str(r["difficulty"]), str(r["policy"])), []).append(r)
    out = ["# opsgym v0 baselines (generated)", ""]
    out += [f"- {k}: {v}" for k, v in meta.items()]
    out += ["", "Gap is in % of the optimum, over feasible answers only (n = feasible count); "
            "reward is over all seeds (infeasible = 0). Mean ± 95% CI (Student t).", ""]
    out.append("| family | difficulty | policy | feasible | gap % (feasible) | reward |")
    out.append("|---|---|---|---|---|---|")
    for fam in FAMILIES:
        for diff in DIFFICULTIES:
            for pol in POLICY_ORDER:
                g = groups.get((fam, diff, pol))
                if not g:
                    continue
                n = len(g)
                feas = [r for r in g if int(r["feasible"])]
                gm, gci = mean_ci([float(r["gap"]) for r in feas])
                rm, rci = mean_ci([float(r["reward"]) for r in g])
                out.append(f"| {fam} | {diff} | {pol} | {len(feas)}/{n} | {fmt(gm, gci, pct=True)} | {fmt(rm, rci)} |")
    out += ["", "## Paired comparisons and headroom", "",
            "Per seed, same task. `greedy - random`: reward difference. `headroom`: optimum reward (1) minus "
            "the reward of the baseline with the highest mean in the cell.", "",
            "| family | difficulty | greedy - random (reward) | headroom over best baseline (reward) | best baseline |",
            "|---|---|---|---|---|"]
    swap_rows = []
    for fam in FAMILIES:
        for diff in DIFFICULTIES:
            g = {int(r["seed"]): float(r["reward"]) for r in groups.get((fam, diff, "greedy"), [])}
            rnd = {int(r["seed"]): float(r["reward"]) for r in groups.get((fam, diff, "random"), [])}
            seeds = sorted(set(g) & set(rnd))
            if not seeds:
                continue
            dm, dci = mean_ci([g[s] - rnd[s] for s in seeds])
            scores = {"greedy": g, "random": rnd}
            if (fam, diff, "swap_chain") in groups:
                swap = {int(r["seed"]): float(r["reward"]) for r in groups[(fam, diff, "swap_chain")]}
                if swap.keys() != g.keys() or g.keys() != rnd.keys():
                    raise ValueError("swap_chain comparisons require the same seeds for all three policies")
                scores["swap_chain"] = swap
                delta = mean_ci([swap[s] - g[s] for s in seeds])
                remaining = mean_ci([1.0 - swap[s] for s in seeds])
                swap_rows.append(f"| {diff} | {fmt(*delta)} | {fmt(*remaining)} |")
            best = max(scores, key=lambda p: statistics.fmean(scores[p][s] for s in seeds))
            hm, hci = mean_ci([1.0 - scores[best][s] for s in seeds])
            out.append(f"| {fam} | {diff} | {fmt(dm, dci)} | {fmt(hm, hci)} | {best} |")
    if swap_rows:
        out += ["", "## Roster repair with swap chains", "",
                "Reward differences paired by seed, including infeasible answers.", "",
                "| difficulty | swap_chain - greedy | 1 - swap_chain |", "|---|---|---|", *swap_rows]
    out += ["", "## Reference solves", "", "| family | difficulty | proven optimal | median s | max s |",
            "|---|---|---|---|---|"]
    for fam in FAMILIES:
        for diff in DIFFICULTIES:
            g = groups.get((fam, diff, "optimum"))
            if not g:
                continue
            secs = [float(r["solve_seconds"]) for r in g]
            proven = sum(int(r["reference_proven_optimal"]) for r in g)
            out.append(f"| {fam} | {diff} | {proven}/{len(g)} | {statistics.median(secs):.2f} | {max(secs):.2f} |")
    return "\n".join(out) + "\n"


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def machine() -> str:
    """CPU model and logical core count, for the run metadata."""
    model = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"{model}, {os.cpu_count()} logical cores, {platform.system()} {platform.machine()}"


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=30, help="the first N seeds of --split")
    p.add_argument("--split", choices=("test", "dev"), default="test",
                   help="test: the final evaluation (sealed split); dev: development runs, sealed against test seeds")
    p.add_argument("--families", default=",".join(FAMILIES))
    p.add_argument("--difficulties", default=",".join(DIFFICULTIES))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--time-limit", type=float, default=60.0, help="wall-clock limit per reference solve (s)")
    p.add_argument("--out-dir", default=str(HERE / "results"))
    p.add_argument("--check-committed", action="store_true",
                   help="compare the deterministic columns with the committed CSV instead of writing files")
    a = p.parse_args(argv)
    os.environ.setdefault("OPSGYM_SOLVER_WORKERS", "1")
    dev = a.split == "dev"
    if dev and a.check_committed:
        p.error("--check-committed compares against the committed test-split rows; it cannot be used with --split dev")
    seeds = list(split_seeds(a.split, a.seeds))
    cells = [(f, d, s, a.time_limit, dev) for f in a.families.split(",") for d in a.difficulties.split(",")
             for s in seeds]
    t0 = time.time()
    rows: List[Dict[str, object]] = []
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            for r in ex.map(run_cell, cells, chunksize=1):
                rows += r
    else:
        for c in cells:
            rows += run_cell(c)
    elapsed = time.time() - t0
    rows.sort(key=lambda r: (FAMILIES.index(str(r["family"])), DIFFICULTIES.index(str(r["difficulty"])),
                             int(r["seed"]), POLICY_ORDER.index(str(r["policy"]))))
    committed = HERE / "results" / "baselines_v0.csv"
    if a.check_committed:
        with committed.open() as f:
            ref = {(r["family"], r["difficulty"], r["seed"], r["policy"]): r for r in csv.DictReader(f)}
        # Keep the original v0 rows authoritative for every pre-existing policy.
        if any(r["policy"] == "swap_chain" for r in rows):
            with (committed.parent / "roster_repair_swap" / committed.name).open() as f:
                ref.update({(r["family"], r["difficulty"], r["seed"], r["policy"]): r
                            for r in csv.DictReader(f) if r["policy"] == "swap_chain"})
        bad = 0
        for r in rows:
            key = (r["family"], r["difficulty"], str(r["seed"]), r["policy"])
            old = ref.get(key)
            if old is None or any(str(r[c]) != old[c] for c in DETERMINISTIC):
                bad += 1
                print("MISMATCH", key, {c: (r[c], old and old[c]) for c in DETERMINISTIC}, file=sys.stderr)
        print(f"checked {len(rows)} rows against {committed.name}: {bad} mismatches")
        return 1 if bad else 0
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = "baselines_v0_dev" if dev else "baselines_v0"
    with (out / f"{stem}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    import ortools

    meta = {
        "seeds": f"{a.split} split, {seeds[0]}..{seeds[-1]}",
        "opsgym": f"{opsgym.__version__} (commit {git_commit()})",
        "python": platform.python_version(),
        "ortools": ortools.__version__,
        "CP-SAT workers": os.environ["OPSGYM_SOLVER_WORKERS"],
        "time limit per solve": f"{a.time_limit:g} s",
        "wall time": f"{elapsed:.0f} s with {a.jobs} processes",
        "machine": machine(),
    }
    (out / f"{stem}.md").write_text(summarise(rows, meta))
    print(f"wrote {len(rows)} rows to {out} in {elapsed:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
