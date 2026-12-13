# Design

## Goals

1. **Every model trains from scratch on a laptop/desktop CPU in minutes**, not hours.
2. **Fair comparison**: same task, same wall-clock budget, same thread count, same
   evaluation data, every number produced by the same harness.
3. **Breadth of architectures** (CNN, ViT, RNN, Transformer, looped/recursive,
   closed-form, count-based, world models) behind one small interface.
4. **Minimal dependencies**: `torch` and `numpy` only. Datasets are downloaded from
   their canonical sources as raw files (no torchvision, no pickles) or generated
   procedurally.

## Package layout

```
cpuzoo/
  registry.py        model/task registries, recipe resolution
  train.py           wall-clock-budgeted trainer (+ dispatch to .fit() for non-gradient models)
  bench.py           one benchmark run (in a fresh subprocess): train, evaluate, latency, memory, FLOPs
  suites.py          named lists of runs (smoke, mnist, cifar10, tinyshakespeare, addition, ...)
  report.py          raw JSON -> BENCHMARKS.md + results/leaderboard.csv
  cli.py             `cpuzoo list | tasks | train | bench | report`
  data/              in-memory datasets & procedural generators (BallRoom env, algorithmic tasks)
  tasks/             Task implementations (classification, char-LM, algorithmic, world model)
  models/            the zoo
```

## Core abstractions

### Task

```python
class Task:
    kind: str                # "image" | "lm" | "algo" | "world"  (model compatibility)
    metric: str              # primary metric name
    higher_is_better: bool
    default_recipe: dict     # starting hyper-parameters for every model on this task
    def setup(self): ...                     # load / generate data into memory
    def spec(self) -> dict: ...              # shapes the model builder needs
    def sample_batch(self, bs, gen, train=True): ...
    def loss(self, model, batch, recipe): ...  # defers to model.loss() if defined
    def evaluate(self, model, recipe) -> dict: ...
    def example_input(self, bs) -> tuple: ...  # for latency / FLOPs
    def infer(self, model, *inputs): ...       # the call whose latency is measured
```

Data lives in memory as tensors and batches are sampled by random indexing: at this
scale a `DataLoader` with workers would cost more (process start-up, IPC, competing for
the same cores) than it saves.

### Model registration

```python
@register_model("resnet8", family="cnn", kinds=("image",),
                description="...", reference="He et al. 2016",
                recipe={"lr": 3e-3},                               # model defaults
                task_recipes={"cifar10": {"augment": True, "tta": True}})  # per-task defaults
def resnet8(spec, widths=(16, 32, 64)):
    return ResNet(spec, widths)
```

Recipes merge as `task default < model < model-per-task < CLI --set`. Model
hyper-parameters (`--hp`) go to the builder.

Three optional hooks cover non-standard models without special-casing the trainer:

| Hook | Used by | Purpose |
|---|---|---|
| `model.fit(task, recipe, budget_s)` | `kmeans_ridge`, `ngram` | no gradient training at all |
| `model.loss(batch, recipe)` | `trm_algo`, all world models | custom objectives (deep supervision, KL, VICReg) |
| `model.init_from_data(task)` | `airnet` | data-dependent initialisation (patch whitening) |

## Benchmark protocol

A run is `(task, model, budget_s, seed, threads)`. `cpuzoo bench` launches each run in
its own Python subprocess (`python -m cpuzoo.bench ...`) so that:

* peak memory (`VmHWM`) is not polluted by previous runs; we additionally reset the
  high-water mark via `/proc/self/clear_refs` right before model construction and right
  before batched inference to isolate **training** and **inference** memory;
* `torch.set_num_threads` / interop settings are fresh.

Recorded per run (JSON in `results/raw/`):

| Field | Meaning |
|---|---|
| `score`, `metrics` | primary metric and all task metrics |
| `train_time_s`, `steps`, `samples_per_s` | training throughput within the budget |
| `train_mem_mb` | peak RSS increase during model construction + training |
| `latency_bs1_1t_ms` | median forward latency, batch 1, **1 thread** (embedded / per-request serving) |
| `latency_bs1_ms` | same with all threads |
| `throughput_bs64` | samples/s at batch 64, all threads |
| `infer_mem_mb` | peak RSS increase during batched inference |
| `params`, `model_size_mb`, `flops_per_sample` | static model cost (FLOPs via `torch.utils.flop_counter`) |
| `hardware`, `git`, `recipe`, `hparams` | full provenance |

`cpuzoo report` aggregates runs (mean ± std over seeds) into `BENCHMARKS.md` and
`results/leaderboard.csv`.

### Why wall-clock budgets rather than epochs?

Epoch-based comparison hides the cost axis that matters on a CPU. A ViT and a ResNet
trained "for 10 epochs" can differ 5x in wall-clock time. Fixing the budget turns every
leaderboard into the practically relevant question *"what is the best model I can get
in N seconds on this machine?"*; the `*_scaling` suites sweep N to produce
accuracy-vs-time curves.

Caveat: wall-clock results are hardware-dependent. Absolute numbers should be compared
only within one `BENCHMARKS.md`; rankings are much more stable across machines. The
hardware block at the top of every report makes this explicit.

## Testing

* `tests/test_components.py`: components with known answers (scan equivalence,
  parallel-vs-recurrent minGRU, data generators, n-gram normalisation, BitLinear).
* `tests/test_models.py`: every registered model builds, trains a few steps, evaluates
  and is latency-measurable on procedural data. Adding a model automatically adds it to
  the test matrix.
* CI runs the tests and the `smoke` suite (procedural data, ~2 minutes).
