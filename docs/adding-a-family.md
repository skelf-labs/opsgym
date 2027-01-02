# Adding a task family

Follow [knapsack](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/families/knapsack.py#L131-L193) from a generated instance to a benchmark row. Start with the [development setup](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/CONTRIBUTING.md?plain=1#L9-L23).

## Implement the family

- Create a module alongside [knapsack](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/families/knapsack.py#L131-L140) and subclass [`Family`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/core.py#L190-L247). Set a unique `name`, a `title`, `sense` (`min` or `max`), `objective_name` and easy, medium and hard presets.
- [`generate_instance(rng, params)`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/families/knapsack.py#L142-L153) validates parameters and returns a JSON-serialisable instance. Use only the supplied RNG and its [stable methods](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/core.py#L25-L29). Knapsack sets each capacity high enough to fit any single item.
- [`render_prompt(instance)`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/families/knapsack.py#L155-L178) describes the data, constraints, objective and answer format in printable ASCII. Return the required top-level JSON keys from `answer_keys()` so the parser can find the answer in free text. Knapsack uses `("items",)`.
- [`check(instance, answer)`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/families/knapsack.py#L21-L40) must never raise on malformed answers. Return a `Check` with violations. Validate types, ranges and duplicates before indexing. Check feasibility and compute the exact integer objective. Knapsack checks every capacity and sums the chosen values.
- [`solve(instance, time_limit)`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/families/knapsack.py#L43-L94) returns a [`Reference`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/core.py#L32-L41) with the solution, integer objective, solver name and elapsed `seconds` (the [benchmark](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/benchmarks/benchmark.py#L97-L103) formats this as a number). Set `proven_optimal` only with a proof. Knapsack uses dynamic programming over capacities. Choose presets that let the solver prove optimality on **every benchmark instance** fast enough for CI.
- [`heuristic(instance)` and `random_solution(instance, rng)`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/families/knapsack.py#L111-L128) pack items in density order and shuffled order respectively. Heuristics and extra baselines must depend only on the instance. Use the supplied RNG for the random solution. Keep [seeds, splits and task generation out of family modules](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_splits_seal.py#L206-L225). For extra policies, override `baselines()` and include their names in [`POLICY_ORDER`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/benchmarks/benchmark.py#L86-L107).

Compare [`check`, `solve` and `heuristic` in knapsack](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/families/knapsack.py#L180-L187).
A greedy choice can leave too little room for a more valuable combination.
`check` confirms that the items fit and totals their value. `solve` proves the
best attainable value. Using the greedy total as the reference would give that
packing [a zero gap](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/api.py#L118-L141) even when a better packing exists.

## Register it

1. [Call `register_family` at module scope](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/families/knapsack.py#L193), then [import the module and append the family name to `FAMILIES`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/families/__init__.py#L3-L14). This sets the default order for [exports](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/export.py#L87-L91) and [benchmarks](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/benchmarks/benchmark.py#L193-L210).
2. Choose a unique Gymnasium name in [`ID_NAMES`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/envs.py#L33-L46). [Registration](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/src/opsgym/envs.py#L234-L244) creates both one-step and interactive IDs for each difficulty.

## Add tests

- Extend [`validate_instance`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_generators.py#L58-L92). Check [reproducibility and seed sensitivity](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_generators.py#L50-L55). Add the [seed-zero digest](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_generators.py#L14-L47) of the instance and prompt for each difficulty. **Adding a family must not change any existing golden hash.**
- For each difficulty and each seed from 0 to 2, supply [at least three invalid answers](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_verifier.py#L103-L114). The [knapsack tests](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_verifier.py#L76-L80) try taking every item (over capacity), repeating an item and using an out-of-range index. Adapt the [fuzz test](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_checker_fuzz.py#L20-L42) if your greedy answer has multiple keys or its value is not a non-empty list.
- [Enumerate solutions to small instances](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_verifier.py#L141-L163) and compare the optimum with the reference. Cover each constraint variant, as knapsack does for weight alone and for weight plus volume.
- Update counts in the [CLI](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_cli.py#L39-L43), [Gymnasium](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_envs.py#L15-L17) and [verifiers](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_verifiers_integration.py#L37-L40) tests. Recheck the [prompt length ranges](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/tests/test_derived_counts.py#L32-L35). Run `pytest -q` and include slow checks with `pytest --runslow`.

## Document the task

Update the [preset table](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/docs/tasks.md?plain=1#L118-L126) and add a [family section](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/docs/tasks.md?plain=1#L205-L237) covering generation, answer format, feasibility, objective, proof method and baselines. Update the [README family table](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/README.md?plain=1#L184-L196) and check the ID counts in the [interface table](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/README.md?plain=1#L261-L263), [environment guide](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/docs/environment.md?plain=1#L21-L23) and [claim ledger](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/CLAIMS.md?plain=1#L97-L101).

## Produce benchmark rows

From the repository root, try the [dev split](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/benchmarks/benchmark.py#L191-L212) with knapsack, then substitute your family name.

```bash
python benchmarks/benchmark.py --split dev --families knapsack --seeds 2 --out-dir ../opsgym-dev
```

Inspect the [policy rows](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/benchmarks/benchmark.py#L73-L104) for feasibility, objective and `reference_proven_optimal`. Compare `greedy` and `optimum` for the same hard instance and look at the gap. Tune only on dev.

Once the family is fixed, run the [full evaluation](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/CLAIMS.md?plain=1#L41-L43) for all families. Review the [generated CSV and Markdown](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/benchmarks/benchmark.py#L237-L256). Check that every row has `reference_proven_optimal=1`. Run the [CI smoke check](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/.github/workflows/ci.yml#L62-L63) against the new CSV before committing both files.

```bash
python benchmarks/benchmark.py --seeds 30 --jobs 6
python benchmarks/benchmark.py --seeds 2 --jobs 2 --check-committed
```

[`--check-committed`](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/benchmarks/benchmark.py#L205-L207) compares [deterministic columns](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/benchmarks/benchmark.py#L221-L236) and cannot be combined with `--split dev`.

Use the full results to update the [headline](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/README.md?plain=1#L7-L10), [results table](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/README.md?plain=1#L74-L87), [baseline summary](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/docs/baselines.md?plain=1#L18-L26) and [supporting claims](https://github.com/skelf-labs/opsgym/blob/5378cae7ec0bec4d2a0078d5f5c31d1c5f61567b/CLAIMS.md?plain=1#L60-L66). Keep counts for separate language-model runs tied to their own data.
