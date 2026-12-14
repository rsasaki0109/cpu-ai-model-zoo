# Contributing to CPU Model Zoo

Thanks for helping! The zoo answers one question: *what is the best model you can train
and run on a commodity CPU in N minutes?* Contributions that sharpen that answer are welcome:

| You want to... | Do this | Time |
|---|---|---|
| **Add your CPU to the community table** | `cpuzoo contribute --label <name>` → PR | ~15 min of compute |
| Add a model | [docs/adding_a_model.md](docs/adding_a_model.md) | ~20 lines + a benchmark run |
| Add a task | see "Adding a task" below | |
| Report a bug or a surprising number | open an issue (templates provided) | |

## Development setup

```bash
git clone <your fork> && cd cpu-ai-model-zoo
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only wheel
pip install -e ".[dev,deploy]"
pytest -q                              # ~1 min; every registered model is tested automatically
cpuzoo bench --suite smoke --out /tmp/smoke --md /tmp/smoke.md --csv /tmp/smoke.csv   # ~2 min, no downloads
```

A C compiler (`cc`) is optional: without one the packed ternary kernel is skipped and the
pure-PyTorch path is used.

## Submitting results from your machine

The **reference suite** is 9 short runs (MNIST, TinyShakespeare, BallRoom; ~15 min, ~60 MB
of downloads) chosen to cover CNNs, a closed-form learner, an n-gram, a transformer, two
RNNs and a world model, plus a micro-benchmark of the ternary kernel.

```bash
cpuzoo contribute --label laptop          # or --threads 8, --label graviton3, ...
git add results/community/<slug> COMMUNITY.md
git commit -m "Community results: <your CPU>" && open a pull request
```

This writes `results/community/<slug>/machine.json` (CPU model, core count, RAM, SIMD
extensions, PyTorch version, kernel micro-benchmark) and one JSON per run, and regenerates
[COMMUNITY.md](COMMUNITY.md). CI runs `cpuzoo validate` on every PR.

**What is shared:** CPU model string, core/thread count, RAM size, OS/kernel string,
Python/PyTorch versions and the benchmark numbers. No hostnames, usernames or paths.
Review `machine.json` before you commit it.

For numbers that mean something:

* Run on an otherwise idle machine (close browsers/builds; plug laptops in, disable
  battery saver). Never run two benchmarks at once — they share cores and memory bandwidth.
* Keep the defaults (same budgets, seed 0). Use `--threads` only to match your physical cores.
* One submission per machine/configuration; re-running overwrites your own directory.

## Adding a model

See [docs/adding_a_model.md](docs/adding_a_model.md). Please include in the PR:

* the benchmark JSONs for the relevant suite (`cpuzoo bench --suite <task> --only <model>`),
* the regenerated `BENCHMARKS.md` (`cpuzoo report`),
* a line in the README model table, and a reference if it implements published work.

Models must train from scratch inside the suite budget on a CPU; no pretrained weights.

## Adding a task

1. Subclass `cpuzoo.tasks.base.Task` (see `tasks/language_modeling.py` for a compact
   example): implement `setup`, `spec`, `sample_batch`, `loss`, `evaluate`, `example_input`
   and set `kind`, `metric`, `higher_is_better`.
2. Register it with `register_task("name")`, add a title to `report.TASK_TITLES` and its
   kind to `report.KIND`, and a suite to `suites.py`.
3. Data loaders go in `cpuzoo/data/`, download through `data.download.download` (cached
   under `~/.cache/cpuzoo`), and must not require credentials.

## Benchmark rules

* Every model gets the **same wall-clock training budget** on the same task; evaluation and
  latency measurement are outside the budget.
* Results are only compared within one machine. Cross-machine numbers live in COMMUNITY.md.
* Claims in the README need either 3 seeds or an explicit "1 seed" caveat.
* Do not edit the `reference` suite: it would invalidate every community submission.
  Add a new suite instead.

## Style

Plain PyTorch + NumPy, no new runtime dependencies without discussion (optional extras are
fine). Keep files readable top-to-bottom; docstrings explain *why*, not *what*. Run
`pytest -q` before pushing.

## License

By contributing you agree that your contributions are licensed under the Apache-2.0 license
of this repository.
