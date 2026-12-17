# SINDy sparsity threshold: one setting does not fit both robots

`dyn_sindy` with its default STLSQ threshold 0.01 vs 0.05 (coefficients on normalised features),
30 s budget, 3 seeds, 400 training transitions (`*_few` tasks):

| task | threshold 0.01 (default) | threshold 0.05 |
|---|---|---|
| `arm_reach_few` (reach success) | 97 / 81 / 75% | **100 / 100 / 100%** |
| `cartpole_few` (swing-up success) | **100 / 100 / 100%** | 25 / 58 / 100% |

On the arm, the true dynamics are rational in `cos q2` (the inertia matrix is inverted), so a
dense degree-3 polynomial fitted to 400 transitions overfits; a sparser one extrapolates better.
On the cart-pole the same pruning removes terms the swing-up needs. The browser arm demo uses
0.05; the benchmark keeps the default so that no setting was tuned on the evaluation seeds.
Reproduce: `python -m cpuzoo.bench --task arm_reach_few --model dyn_sindy --budget 30 --hp threshold=0.05`.
