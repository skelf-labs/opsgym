# opsgym v0 baselines (generated)

- seeds: test split, 0..29
- opsgym: 0.2.0 (commit 9242de7)
- python: 3.13.18
- ortools: 9.15.6755
- CP-SAT workers: 1
- time limit per solve: 60 s
- wall time: 1 s with 2 processes
- machine: arm, 10 logical cores, Darwin arm64

Gap is in % of the optimum, over feasible answers only (n = feasible count); reward is over all seeds (infeasible = 0). Mean ± 95% CI (Student t).

| family | difficulty | policy | feasible | gap % (feasible) | reward |
|---|---|---|---|---|---|
| roster_repair | easy | random | 29/30 | 0.2 ± 0.3 | 0.965 ± 0.068 |
| roster_repair | easy | greedy | 29/30 | 0.0 ± 0.0 | 0.967 ± 0.068 |
| roster_repair | easy | swap_chain | 30/30 | 0.0 ± 0.0 | 1.000 ± 0.000 |
| roster_repair | easy | noop | 0/30 | n/a | 0.000 ± 0.000 |
| roster_repair | easy | optimum | 30/30 | 0.0 ± 0.0 | 1.000 ± 0.000 |
| roster_repair | medium | random | 17/30 | 1.0 ± 1.0 | 0.561 ± 0.186 |
| roster_repair | medium | greedy | 17/30 | 0.2 ± 0.4 | 0.566 ± 0.188 |
| roster_repair | medium | swap_chain | 30/30 | 0.2 ± 0.3 | 0.998 ± 0.003 |
| roster_repair | medium | noop | 0/30 | n/a | 0.000 ± 0.000 |
| roster_repair | medium | optimum | 30/30 | 0.0 ± 0.0 | 1.000 ± 0.000 |
| roster_repair | hard | random | 6/30 | 2.4 ± 4.2 | 0.195 ± 0.148 |
| roster_repair | hard | greedy | 7/30 | 0.0 ± 0.0 | 0.233 ± 0.161 |
| roster_repair | hard | swap_chain | 30/30 | 0.6 ± 0.4 | 0.994 ± 0.004 |
| roster_repair | hard | noop | 0/30 | n/a | 0.000 ± 0.000 |
| roster_repair | hard | optimum | 30/30 | 0.0 ± 0.0 | 1.000 ± 0.000 |

## Paired comparisons and headroom

Per seed, same task. `greedy - random`: reward difference. `headroom`: optimum reward (1) minus the reward of the baseline with the highest mean in the cell.

| family | difficulty | greedy - random (reward) | headroom over best baseline (reward) | best baseline |
|---|---|---|---|---|
| roster_repair | easy | 0.002 ± 0.003 | 0.000 ± 0.000 | swap_chain |
| roster_repair | medium | 0.005 ± 0.006 | 0.002 ± 0.003 | swap_chain |
| roster_repair | hard | 0.038 ± 0.068 | 0.006 ± 0.004 | swap_chain |

## Roster repair with swap chains

Reward differences paired by seed, including infeasible answers.

| difficulty | swap_chain - greedy | 1 - swap_chain |
|---|---|---|
| easy | 0.033 ± 0.068 | 0.000 ± 0.000 |
| medium | 0.432 ± 0.188 | 0.002 ± 0.003 |
| hard | 0.761 ± 0.159 | 0.006 ± 0.004 |

## Reference solves

| family | difficulty | proven optimal | median s | max s |
|---|---|---|---|---|
| roster_repair | easy | 30/30 | 0.00 | 0.02 |
| roster_repair | medium | 30/30 | 0.00 | 0.00 |
| roster_repair | hard | 30/30 | 0.00 | 0.01 |
