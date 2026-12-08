# Dreamer from Pixels — Team 25 (CMU 11-785, Fall 2026)

Our own PyTorch implementation of **DreamerV1** ([Hafner et al., ICLR 2020](https://arxiv.org/abs/1912.01603)),
trained from 64×64 pixels on DeepMind Control **cartpole-swingup**, plus experiments on the imagination
horizon and on the early "plateau" in learning.

Team: Chevy Yang, Hao Deng, Zhiyuan (Daniel) Yang · TA mentor: Kangping Liu

## What is in this repo

| Path | What it is |
|---|---|
| `dreamer_aws.py` | **Main script.** One run = one complete experiment: collect 20 random episodes → pretrain the world model → train world model + actor + critic for `EPISODES` episodes → evaluate on fixed seeds 1000–1009 → save logs and figures. Resumes from its checkpoint if restarted. |
| `notebooks/` | Earlier Colab notebooks used for the midterm (world model only, and the first full run). Same model; no experiment settings. |
| `results/` | Logs and figures of finished runs (one folder per run). |

## The model (DreamerV1)

- **Encoder:** 4 conv layers (stride 2) → 1024-d embedding of a 64×64×3 image
- **RSSM:** deterministic state h (GRU, 200) + stochastic state z (Gaussian, 30); prior p(z|h) for imagination, posterior q(z|h, image) for real data
- **Decoder** (image from latent) and **reward head** (MLP)
- **Actor** (tanh-Gaussian, 4×400) and **critic** (3×400) trained only on imagined 15-step rollouts with λ-returns (γ=0.99, λ=0.95)
- World-model loss: image reconstruction + reward prediction + KL(posterior‖prior) with 3 free nats
- Batch 50 sequences × 50 steps, 100 updates per collected episode, action repeat 2, exploration noise 0.3

Differences from the paper: the world model is pretrained on 20 random episodes before actor–critic training;
no episode-continuation head (DMC episodes never end early).

## Running an experiment

Settings are environment variables (defaults in brackets):
`SEED` [0], `EPISODES` [68], `HORIZON` [15], `EXPL_NOISE` [0.3], `AUG` [0 = off, 1 = random-shift augmentation].

```bash
source /opt/pytorch/bin/activate        # AWS Deep Learning AMI
PYTHONUNBUFFERED=1 MUJOCO_GL=egl SEED=0 EPISODES=300 HORIZON=15 \
  python dreamer_aws.py base_s0 2>&1 | tee base_s0.log; sudo shutdown -h now
```

- Output goes to `runs/<run_name>/` (`logs/`, `figures/`, `checkpoints/`, `episodes/`).
- Running the same command again **resumes**; raising `EPISODES` extends a finished run (e.g. 300 → 1000).
- `MUJOCO_GL=egl` = headless GPU rendering. `PYTHONUNBUFFERED=1` makes output appear live through `tee`.
- `; sudo shutdown -h now` **turns the AWS machine off when the run ends**, so it can't sit idle and cost money.

Setup on a fresh machine (Python 3.13; `labmaze` has no 3.13 build, so dm_control is installed without it):

```bash
pip install -q --no-deps dm_control
pip install -q absl-py dm-env dm-tree glfw lxml "mujoco>=3.17.0" protobuf pyopengl pyparsing scipy tqdm matplotlib
```

## AWS how-to (our setup)

- Project "Dreamer Experiments", region **Ohio (us-east-2)**, instance type **g4dn.xlarge** (1× T4, ~$0.53/hour),
  AMI "Deep Learning OSS Nvidia Driver AMI GPU PyTorch" (Ubuntu). Key file `dreamer-key2.pem` (**never commit it**).
- Connect: `ssh -i dreamer-key2.pem ubuntu@<public IP>` (the IP changes every time the machine is started).
- Always run inside `tmux new -s <name>`; leave with **Ctrl+B, then d** (or just close the window).
- Check progress without logging in: `ssh -i dreamer-key2.pem ubuntu@<IP> "tail -n 5 <run>.log"`
- Download results: `scp -i dreamer-key2.pem -r ubuntu@<IP>:~/runs/<run>/logs ubuntu@<IP>:~/runs/<run>/figures results/<run>/`
- **Cost rule:** a running machine costs money even when idle. Stop it (EC2 → Instance state → Stop) whenever nothing is running on it.

## Experiment plan

All on cartpole-swingup. Final score = mean ± std of the return on evaluation seeds 1000–1009 (no exploration noise).

| Run | Settings | Purpose |
|---|---|---|
| base_s0, base_s1, base_s2 | H=15, seeds 0/1/2 | Baseline (3 seeds) |
| h5_s0, h30_s0 | H=5, H=30 | Imagination-horizon study |
| noise06_s0 | EXPL_NOISE=0.6 | Plateau: does more exploration end it sooner? |
| aug_s0 (optional) | AUG=1 | Random-shift augmentation |

Target budget: 1M environment steps (1,000 episodes) per run where time allows; every run passes 300k steps first.

## Results

Final score = mean ± std of the return over 10 evaluation episodes (seeds 1000–1009, no exploration noise). Max possible is 1000.
Full table, curves and logs: [results/](results/README.md).

**At 1M environment steps (1,000 agent episodes):**

| Run | Seed | Horizon | Final eval |
|---|---|---|---|
| base_s0 | 0 | 15 | 857.7 ± 1.8 |
| base_s1 | 1 | 15 | 796.0 ± 2.3 |
| base_s2 | 2 | 15 | 853.4 ± 27.8 |
| **Baseline, 3 seeds** | | 15 | **835.7 (sd 34.4 across seeds)** |
| h5_s0 | 0 | 5 | 691.7 ± 56.1 |
| h30_s0 | 0 | 30 | 863.8 ± 1.7 |
| h30_s0_b | 0 | 30 | 860.4 ± 26.5 |

- The baseline reproduces DreamerV1 at 1M steps (paper ≈ 800, read off its curve; 834 at 5M); juliusfrost/dreamer-pytorch reaches 634 at 1M.
- H=5 ends well below the baseline; H=30 is as good as H=15 (two runs, same seed).

**Exploration noise (300 agent episodes, ~320k steps):** noise 0.6 scores 413.4 ± 7.2 against 435.4 ± 24.9 for the same seed with noise 0.3,
and its evaluation return reaches 300 at episode 205 instead of 90. More exploration did not shorten the early plateau.

**Walker-walk (1M steps):** H=30 seed 0 reaches **964.4 ± 17.3**. H=5 **diverged in both seeds** (imagined return explodes within 2–3 episodes, real return ~25). Details: [results/](results/README.md).

**At ~320k environment steps (300 agent episodes):** base_s0 435.4 ± 24.9 · base_s1 544.5 ± 32.0 · base_s2 382.7 ± 22.5 · h5_s0 408.6 ± 39.3.
