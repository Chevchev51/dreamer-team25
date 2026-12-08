# Results

All runs: our own DreamerV1, DeepMind Control **cartpole-swingup**, 64×64 pixels, action repeat 2.
Final eval = mean ± std of the return over 10 evaluation episodes (seeds 1000–1009, no exploration noise). Max is 1000.
Each folder has `logs/` (numbers) and `figures/` (plots); model checkpoints are kept out of git.

## Summary

| Folder | Seed | Horizon | Expl. noise | Agent episodes | Env steps | Final eval |
|---|---|---|---|---|---|---|
| [base_s0_1M](base_s0_1M) | 0 | 15 | 0.3 | 1000 | 1,022,040 | **857.7 ± 1.8** |
| [base_s1_1M](base_s1_1M) | 1 | 15 | 0.3 | 1000 | 1,022,040 | **796.0 ± 2.3** |
| [base_s2_1M](base_s2_1M) | 2 | 15 | 0.3 | 1000 | 1,022,040 | **853.4 ± 27.8** |
| [h5_s0_1M](h5_s0_1M) | 0 | 5 | 0.3 | 1000 | 1,022,040 | **691.7 ± 56.1** |
| [h30_s0](h30_s0) | 0 | 30 | 0.3 | 1000 | 1,022,040 | **863.8 ± 1.7** |
| [h30_s0_b](h30_s0_b) | 0 | 30 | 0.3 | 1000 | 1,022,040 | **860.4 ± 26.5** |
| [noise06_s0](noise06_s0) | 0 | 15 | 0.6 | 300 | 320,640 | 413.4 ± 7.2 |
| [base_s0](base_s0) | 0 | 15 | 0.3 | 300 | 320,640 | 435.4 ± 24.9 |
| [base_s1](base_s1) | 1 | 15 | 0.3 | 300 | 320,640 | 544.5 ± 32.0 |
| [base_s2](base_s2) | 2 | 15 | 0.3 | 300 | 320,640 | 382.7 ± 22.5 |
| [h5_s0](h5_s0) | 0 | 5 | 0.3 | 300 | 320,640 | 408.6 ± 39.3 |

- `base_s0` / `base_s1` / `base_s2` / `h5_s0` are the same runs as the `_1M` folders, saved at 300 episodes before they were extended.
- `h30_s0` and `h30_s0_b` use identical settings (seed 0, H=30) on two machines; they differ only through GPU nondeterminism.
- Baseline across 3 seeds at 1M steps: **835.7 mean, 34.4 sd across seeds**.

Reference points: random policy ≈ 60 · DreamerV1 paper ≈ 800 at 1M steps (read off its curve), 834 at 5M ·
juliusfrost/dreamer-pytorch 634 at 1M.

## Walker-walk (horizon study, run for Daniel's experiment set)

Code: `dreamer_task.py` (= `dreamer_aws.py` + `DOMAIN`/`TASK` and `ACTOR_RAW_INIT_STD` settings, left at the default 0.54),
started with `walker_run.sh <horizon> [seed]`. Ubuntu 26.04 Deep Learning AMI, Python 3.13, torch 2.8.0.

| Folder | Seed | Horizon | Machine (GPU) | Agent episodes | Final eval |
|---|---|---|---|---|---|
| [walker_h30_s0](walker_h30_s0) | 0 | 30 | g5.2xlarge (A10G) | 1000 (1.02M steps) | **964.4 ± 17.3** |
| [walker_h5_s0](walker_h5_s0) | 0 | 5 | g6.2xlarge (L4) | stopped at 281 | diverged (eval ~25) |
| [walker_h5_s1](walker_h5_s1) | 1 | 5 | g6.2xlarge (L4) | 1000 (1.02M steps) | **25.4 ± 3.0** (diverged) |

- H=30 matches the walker H=15 baseline of the team's Delta runs (967.9 ± 9.1, 3 seeds) and the reference (955.6).
- **H=5 diverged in both seeds:** the imagined return explodes within the first 2–3 episodes
  (seed 0: 33 → 349 → 2.9e3 at episode 5 → 1.1e10 at episode 280; seed 1: 8 → 98 → 554 → 3.9e3 at episode 5 → 1.5e11 at episode 1000),
  while the real return stays at random level (~25). The critic learns from its own bootstrapped predictions,
  and a short horizon relies on them most; DreamerV1 has no target network for the critic. This explanation is not tested.
- Walker folders contain `logs/` and the full console log (`<run>.log`); `walker_h30_s0` also has `figures/`.

## Learning curves

| base_s0 (to 1M) | base_s1 (to 1M) | base_s2 (to 1M) |
|---|---|---|
| ![base_s0_1M](base_s0_1M/figures/return_curve.png) | ![base_s1_1M](base_s1_1M/figures/return_curve.png) | ![base_s2_1M](base_s2_1M/figures/return_curve.png) |

| H=5 (to 1M) | H=30 (to 1M) | Expl. noise 0.6 (300 episodes) |
|---|---|---|
| ![h5_s0_1M](h5_s0_1M/figures/return_curve.png) | ![h30_s0](h30_s0/figures/return_curve.png) | ![noise06_s0](noise06_s0/figures/return_curve.png) |

## What is in each folder

- `logs/final_eval.json` — the final score above (all 10 episode returns, mean, std, settings)
- `logs/dreamer_returns.csv` — return of every training episode, plus an evaluation every 5 episodes
- `logs/world_model_losses.csv` — world-model pretraining losses
- `logs/random_returns.json` — random-policy baseline
- `logs/run_config.json`, `logs/config.json` — exact settings of the run
- `figures/return_curve.png` — return vs environment steps (training, evaluation, random line)
- `figures/loss_curves.png`, `figures/reconstructions.png`, `figures/frames.png` — world-model figures
  (for resumed runs, `reconstructions.png` shows the pretrained world model, not the final one)
