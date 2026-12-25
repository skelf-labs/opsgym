# lm-evaluation-harness task group

Install the optional integration extra (from the repository root):

```sh
uv sync --extra lm-eval
```

For an actual Hugging Face model, also install the harness's `hf` extra (choose the
appropriate CPU/GPU backend for your machine). The offline dummy requires no
model weights. The task definitions are external to the harness. No upstream installation of
opsgym tasks is required.

```sh
lm_eval --include_path integrations/lm_eval --tasks opsgym --model hf --model_args pretrained=MODEL
```

`opsgym` contains all seven base families at easy difficulty. Individual tasks
are named `opsgym_<family>_<difficulty>` (easy, medium, hard). For example,
`opsgym_knapsack_easy` evaluates the knapsack family. Roles tasks have a
different reward contract, and are not part of this base-family group.

A pinned Python 3.12 development environment is available via:

```sh
uv pip install -c requirements/lm-eval-constraints.txt -e '.[test,lm-eval]'
OPSGYM_SEAL_TEST=1 pytest -q tests/test_lm_eval_task.py
```

The defaults use 100 seeds per task, the test split (reserved for final
evaluation), offset 0, and the opsgym reference solver's standard time limit.
**Develop using dev seeds, not the sealed test split.** The harness accepts
metadata overrides; for an offline smoke test:

```sh
lm_eval --include_path integrations/lm_eval --tasks opsgym_knapsack_easy --model dummy --limit 3 --metadata '{"split":"dev","num_tasks":3}'
```

Task settings are supplied by YAML and can be overridden with
`--metadata` where the harness version permits it. There are no model calls in
dataset generation or verification. The prompt contains only the instance
description; reference solutions remain in a serialized task column and are
not used as prompt or few-shot examples.

Generated references cost CPU time (especially hard instances). Rows are
cached per seed under `$XDG_CACHE_HOME/opsgym/lm_eval` (or
`~/.cache/opsgym/lm_eval`); set `cache_dir` in dataset kwargs to relocate them.
Changes in opsgym version, family version, solver version, family, difficulty,
split, seed or reference time limit produce distinct cache entries. Delete
the cache to recompute references. Treat it as local evaluation data, not
something to share or train on. The opsgym seal also applies on cache hits.

Metrics are means of the verifier's reward, feasibility and optimal flag.
Optimal means zero gap against the stored reference, which may be the best
known solution rather than proven optimal if the solver timed out. Results
are comparable only for the same opsgym and prompt versions, split, seeds,
solver configuration and generation settings. A test split evaluation is
not a development workflow.
