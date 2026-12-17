# Adding a model

1. Pick the file in `cpuzoo/models/` that matches the task kind (`vision.py`,
   `sequence.py`, `reasoning.py`, `world.py`), or create a new module and import it in
   `cpuzoo/models/__init__.py`.
2. Write an `nn.Module` whose constructor takes the task `spec` dict.
3. Register a builder:

```python
from cpuzoo.registry import register_model

@register_model(
    "my_net", family="cnn", kinds=("image",),
    description="One line shown by `cpuzoo list`",
    reference="Author et al. 2025",
    recipe={"lr": 2e-3},                         # optional overrides of the task defaults
    task_recipes={"cifar10": {"augment": True}},  # optional per-task overrides
    tags=("novel",),
)
def my_net(spec, width=64):
    return MyNet(spec["in_channels"], spec["num_classes"], width)
```

4. Run `pytest` - the model is automatically included in `tests/test_models.py`.
5. Benchmark it against the zoo:

```bash
cpuzoo train --task mnist --model my_net --budget 60
cpuzoo bench --task cifar10 --models my_net,resnet8,airnet --budget 300
```

6. Add it to the relevant list in `cpuzoo/suites.py` and regenerate `BENCHMARKS.md`
   with `cpuzoo bench --suite <task>` (or run it alone with `--only my_net` and then
   `cpuzoo report`).

## Interface by task kind

| kind | forward signature | spec keys |
|---|---|---|
| `image` | `model(x: (B,C,H,W)) -> logits (B,K)` | `in_channels, image_size, num_classes` |
| `lm` | `model(x: (B,T) long) -> logits (B,T,V)`; optional `generate`, `eval_nll` | `vocab_size, seq_len` |
| `algo` | `model(x: (B,L) long, n: int) -> logits (B,L,V_out)` | `vocab_in, vocab_out, max_len, train_max` |
| `world` | `model.loss(batch, recipe)`, `model.rollout(obs_ctx, actions, horizon)` | `channels, size, n_actions, ctx` |
| `dynamics` | `model(s: (B,4), u: (B,)) -> s' (B,4)`; `loss((S (B,K+1,4), U (B,K)), recipe)` or `fit` (the task's CEM planner calls it in closed loop) | `state_dim, action_dim, stats` |
| `navigation` | `model.step(obs (B,35), state) -> (logits (B,5), state)`, `model.seq(obs (B,L,35))`, `loss((obs, act, mask), recipe)` | `obs_dim, n_actions` |

Non-gradient models implement `fit(task, recipe, budget_s) -> dict` instead of being
trained by the optimizer loop; see `kmeans_ridge` and `ngram`.

## Checklist for a good contribution

- [ ] Trains to a sensible score within the suite budget on a 4-core CPU.
- [ ] Docstring explains *why* the model is interesting on CPU.
- [ ] Reference to the paper / prior work it builds on.
- [ ] Results added to `BENCHMARKS.md` by running the suite (not edited by hand).
