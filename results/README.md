# Results

All runs: our own DreamerV1, DeepMind Control **cartpole-swingup**, 64×64 pixels, action repeat 2.
Final eval = mean ± std of the return over 10 evaluation episodes (seeds 1000–1009, no exploration noise). Max is 1000.
Each folder has `logs/` (numbers) and `figures/` (plots); model checkpoints are kept out of git.

## Summary

| Folder | Seed | Horizon | Expl. noise | Agent episodes | Env steps | Final eval |
|---|---|---|---|---|---|---|
| [base_s0_1M](base_s0_1M) | 0 | 15 | 0.3 | 1000 | 1,022,040 | **857.7 ± 1.8** |
| [base_s1_1M](base_s1_1M) | 1 | 15 | 0.3 | 1000 | 1,022,040 | **796.0 ± 2.3** |
| [base_s0](base_s0) | 0 | 15 | 0.3 | 300 | 320,640 | 435.4 ± 24.9 |
| [base_s1](base_s1) | 1 | 15 | 0.3 | 300 | 320,640 | 544.5 ± 32.0 |
| [base_s2](base_s2) | 2 | 15 | 0.3 | 300 | 320,640 | 382.7 ± 22.5 |
| [h5_s0](h5_s0) | 0 | 5 | 0.3 | 300 | 320,640 | 408.6 ± 39.3 |

`base_s0` / `base_s1` are the same runs as `base_s0_1M` / `base_s1_1M`, saved at 300 episodes before they were extended.

Reference points: random policy ≈ 60 · DreamerV1 paper ≈ 800 at 1M steps (read off its curve), 834 at 5M ·
juliusfrost/dreamer-pytorch 634 at 1M · upstream run by Daniel 181.7 ± 27.6 at 100k.

## Learning curves

| base_s0 (to 1M) | base_s1 (to 1M) |
|---|---|
| ![base_s0_1M](base_s0_1M/figures/return_curve.png) | ![base_s1_1M](base_s1_1M/figures/return_curve.png) |

## What is in each folder

- `logs/final_eval.json` — the final score above (all 10 episode returns, mean, std, settings)
- `logs/dreamer_returns.csv` — return of every training episode, plus an evaluation every 5 episodes
- `logs/world_model_losses.csv` — world-model pretraining losses
- `logs/random_returns.json` — random-policy baseline
- `logs/run_config.json`, `logs/config.json` — exact settings of the run
- `figures/return_curve.png` — return vs environment steps (training, evaluation, random line)
- `figures/loss_curves.png`, `figures/reconstructions.png`, `figures/frames.png` — world-model figures
  (for resumed runs, `reconstructions.png` shows the pretrained world model, not the final one)

## Still running (to 1M steps)

base_s2, h5_s0, h30_s0 (horizon 30), noise06_s0 (exploration noise 0.6).
