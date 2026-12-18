# Robotics on a CPU: what we learned

Six small robots, each learned on an ordinary CPU in seconds to minutes, each playable in the
browser ([demo](https://rsasaki0109.github.io/cpu-ai-model-zoo/#pole)). This page condenses the
robotics half of the zoo: what was measured, what held, and what to take away. The numbers come
from `results/raw` (3 seeds per run, 4-core x86 CPU); the numbered findings in the
[README](../README.md#key-findings) and [research.md](research.md) have the details.

![With little data, which learned model controls the robot?](../results/plots/robotics_models.svg)

![What one small addition buys](../results/plots/robotics_additions.svg)

## The setup in one paragraph

Two ways to get a robot to do something, both cheap on a CPU:

* **Learn the physics, then plan.** Record a few seconds to minutes of random motion, fit a
  dynamics model `s' = f(s, u)`, and at every 50 ms step let a cross-entropy-method planner
  (CEM) imagine a few hundred action sequences with that model, act on the best, and re-plan.
  The model never sees the task; the planner gets the goal. Used for the cart-pole swing-up
  (`cartpole`), the two-link arm (`arm_reach`) and the drone in wind (`quad_hover`).
* **Imitate an expert.** A LiDAR robot sees 32 laser ranges and the goal direction; an expert
  that knows the map shows it what to do (`lidar_nav`). Behaviour cloning, DAgger, and a
  hand-written safety filter around the learned policy.

## The robots

| Robot | Task | Learned from | Best result | Demo |
|---|---|---|---|---|
| Cart-pole | swing up and balance | 400 random transitions (20 s) | SINDy 100%, fitted in milliseconds | [Balance a pole](https://rsasaki0109.github.io/cpu-ai-model-zoo/#pole) |
| Two-link arm | reach a target and stop | 400 transitions | SINDy + mass matrix 100% (MLP 94%) | [Move an arm](https://rsasaki0109.github.io/cpu-ai-model-zoo/#arm) |
| Drone (2D quadrotor) | hold a target in unmodelled wind + a gust | 120 transitions (6 s) | SINDy + wind estimate 99% | [Fly a drone](https://rsasaki0109.github.io/cpu-ai-model-zoo/#drone) |
| LiDAR robot | reach a flag in an unseen room, never touch a wall | 1,000 expert drives, 2 min | cloned CNN + safety filter 96%, no learning + filter 95% (expert 96%) | [Drive a robot](https://rsasaki0109.github.io/cpu-ai-model-zoo/#robot) |
| LiDAR robot, rooms with traps | the same, with U-shaped pockets | nothing (maps as it drives) | own occupancy map + replanning 92.5% (learned + filter ≤ 84%, expert 94%) | – |
| LiDAR robot, in the browser | the same, trained in JavaScript | 15 expert drives + 4 DAgger rounds | 82% (95% with the filter) | same tab, *Teach one here* |
| Line follower's camera | is the line in the near / middle / far row, and where | 20K synthetic, domain-randomized frames, 2 min | CNN 93.7% of rows (row scan 40%); laps on rendered tracks: CNN 100%, row scan 89%; hard tracks with gaps: CNN 95% once trained on broken lines and coasting through gaps (10% without); 0.44 ms per frame | [Follow a line](https://rsasaki0109.github.io/cpu-ai-model-zoo/#lines) (phone camera) |
| Line follower, learned steering | camera frame straight to steering, hard tracks | imitating a track-aware expert on 80 tracks, 2 min | 99-100% of hard laps; best under unseen shifts (GRU 92% mean) | [Follow a line](https://rsasaki0109.github.io/cpu-ai-model-zoo/#lines), *Learned steering* |

## Six lessons

1. **With little data, a sparse equation beats a neural net, when its terms fit the physics.**
   Sparse regression over polynomial terms (SINDy) needs no backprop, fits in milliseconds and
   extrapolates from the data it saw to the states the task needs: 100% on the cart-pole from
   400 transitions (MLP 71%), 85% on the drone from 120 (MLP 53%). On the arm it lost (84% vs
   94%) because the arm's equations are fractions, not polynomials. With more data every
   nonlinear model ends near 100%; the linear model never works, because thrust times
   `sin(tilt)` and a swinging pole are not linear.
2. **Give the regression the one piece of structure every robot shares.** Rigid bodies obey
   `M(q) dv = f(q, v, u)`. Putting the mass-matrix terms on the input side keeps the fit a
   linear least-squares problem and recovers SINDy's lead on the arm: 84% → 100% from 400
   transitions, with a 6x smaller one-step error. A physics check (the mass matrix must be
   invertible at every angle, not only at the recorded ones) catches the one case where the
   fitted fraction had a pole in a region the data never visited. In the browser pole demo the
   same trick turns 6 s of flailing into 16 of 16 swing-ups, against 8 of 16 for plain SINDy.
3. **Estimate what you cannot see instead of modelling it.** None of the drone's models knows
   about wind. Adding the smoothed difference between predicted and actual velocity change to
   every planned step (a disturbance observer, offset-free MPC) lifts the 120-transition SINDy
   drone from 85% to 99% and the MLP from 53% to 70%. It cancels what is the same everywhere
   (wind, a constant bias), not errors that change with the state. In the browser, the push the
   drone infers matches the true wind force to within 2%. The same observer on the arm's joint
   speeds handles a 1 N string pulling its hand: mass-matrix SINDy from 400 transitions falls from
   100% to 42% under the pull and recovers to 94%.
4. **In imitation, the data the learner collects matters more than its architecture.** MLP,
   circular CNN and GRU policies all reach 83-85% by cloning; DAgger (the learner drives, the
   expert labels what it sees) adds about 4-5 points for the MLP and the CNN inside the same
   2-minute budget, mostly by cutting collisions (not for the GRU). The browser version
   reproduces it: 67% → 82% after four rounds, against 78% for the same number of extra expert
   drives.
5. **Keep the easy-to-check part as code, and let it look a few moves ahead.** A few dozen
   lines of LiDAR geometry (a safety filter) allow a move only if some three-move path starting
   with it stays clear of what the scan sees; the robot cannot reverse or spin on the spot, so
   checking one move is not enough (that version still drove into dead ends). Every policy gains
   4-12 points (collisions 8-15% → 2-3%), the cloned CNN reaches 96% against the map-aware
   expert's 96%, and DAgger's gain disappears because both fix the same failure. A policy that
   only turns toward the goal goes from 36% to 95% behind the filter, as good as any learned
   policy: in these rooms the learned part has nothing left to add. Learn the part that is hard
   to write down; check the part that is easy to check.
6. **When the room has traps, remember it explicitly.** In rooms with U-shaped pockets the
   filtered no-learning policy falls to 83% (expert 94%), and no learned policy does better:
   cloning with or without a GRU's memory, or with DAgger, ends at 78-84% behind the filter. A
   robot that writes every LiDAR hit into a 20x20 occupancy grid and replans on it each step
   reaches 92.5%, with no training and ~4 ms per decision on one core. Memory as a map beats memory as a
   recurrent state here.

## Why this suits a CPU

Every model here is tiny: the closed-form models have tens of non-zero terms and fit in
milliseconds; the neural policies have 20K-120K parameters and decide in 0.03-0.14 ms. Planning
is the expensive part (CEM calls the model ~10^4 times per second of control), which is exactly
where a sparse equation is cheapest. The simulators are a few tensor operations, so on-policy
data (DAgger) costs less CPU time than more gradient steps. All five demos learn or plan in real
time in a browser tab on one thread.

## Reproduce

```bash
pip install -e .
cpuzoo bench --suite cartpole_few --seeds 0,1,2      # also: arm_reach_few, quad_hover_few, lidar_nav
cpuzoo report                                        # leaderboard, plots and these two charts
python -m cpuzoo.robotics_summary                    # just the two charts
```
