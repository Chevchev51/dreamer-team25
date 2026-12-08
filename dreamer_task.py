"""Dreamer V1 (Team 25) - AWS script version of the Colab notebook.
Usage:  SEED=0 EPISODES=300 HORIZON=15 EXPL_NOISE=0.3 AUG=0 python dreamer_aws.py <run_name>
Outputs go to runs/<name>/ (episodes, checkpoints, logs, figures). Re-running resumes."""
# %% [markdown]
# # Dreamer (DreamerV1) — Midterm notebook: data pipeline + world model
# **Team 25 · 11-785**
#
# What this notebook does (Parts 0–5 of our plan):
# 1. Sets up DeepMind Control rendering on Colab and a Google Drive project folder.
# 2. Wraps a DMC task as a pixel environment (64×64 images, action repeat 2).
# 3. Collects **random-policy** episodes → saves them to Drive and reports random returns (our lower-bound baseline).
# 4. Builds a replay buffer that samples (batch × 50-step) sequences.
# 5. Builds the DreamerV1 **world model** (CNN encoder, RSSM, decoder, reward head) and trains it on the random data,
#    with checkpoint/resume so Colab disconnects don't lose progress.
# 6. Saves report figures: frame grid, loss curves, reconstructions, open-loop predictions.
#
# **Before running:** Runtime → Change runtime type → **T4 GPU**. Then Runtime → Run all.
# If Colab disconnects, just Run all again: data and the latest checkpoint are reloaded from Drive.

# %% [markdown]
# ## Part 0 — Setup

# %%
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    # Colab now runs Python 3.13, and dm_control's optional dependency `labmaze` (only needed for
    # maze tasks, not the DMC suite) has no 3.13 build. So we install dm_control without it.
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.run(pip + ["--no-deps", "dm_control"], check=True)
    subprocess.run(pip + ["absl-py", "dm-env", "dm-tree", "glfw", "lxml", "mujoco>=3.17.0",
                          "protobuf", "pyopengl", "pyparsing", "requests", "scipy", "tqdm"], check=True)

os.environ["MUJOCO_GL"] = "egl"   # headless GPU rendering; must be set BEFORE importing dm_control

import glob, time, json, csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as td
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dm_control import suite

# Project folder on Google Drive (survives disconnects). Falls back to a local folder outside Colab.
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = "/content/drive/MyDrive/dreamer_team25"
else:
    ROOT = os.path.abspath(f"runs/{sys.argv[1] if len(sys.argv) > 1 else 'cartpole_swingup_seed1'}")
for sub in ["episodes", "checkpoints", "logs", "figures"]:
    os.makedirs(os.path.join(ROOT, sub), exist_ok=True)

CFG = dict(
    # environment
    domain=os.environ.get("DOMAIN", "cartpole"), task=os.environ.get("TASK", "swingup"),      # task used to train the world model
    eval_tasks=[("cartpole", "swingup"), ("walker", "walk"), ("cheetah", "run")],  # for random-return table
    image_size=64, action_repeat=2,
    # data
    random_return_episodes=5,               # per task, for the lower-bound table
    train_episodes=20,                      # random episodes stored for world-model training (500 steps each)
    # replay sampling
    batch_size=50, seq_len=50,
    # world model (DreamerV1 sizes)
    deter=200, stoch=30, hidden=200, embed=1024, cnn_depth=32,
    free_nats=3.0, kl_scale=1.0,
    lr=6e-4, eps=1e-4, grad_clip=100.0,
    # training budget
    train_steps=6744, time_budget_min=100000,  # stops at whichever comes first; resume continues
    log_every=50, ckpt_every=500,
    seed=int(os.environ.get("SEED", 1)),
)
np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, "| Project folder:", ROOT)
with open(os.path.join(ROOT, "logs", "config.json"), "w") as f:
    json.dump(CFG, f, indent=2)

# %% [markdown]
# ## Part 1 — Environment wrapper
# Each agent step repeats the action `action_repeat` times in the simulator and **sums** the rewards,
# then renders one 64×64 RGB image. DMC episodes are 1000 simulator steps → 500 agent steps.

# %%
class DMCEnv:
    def __init__(self, domain, task, size=64, action_repeat=2, seed=0):
        self._env = suite.load(domain, task, task_kwargs={"random": seed})
        self.size, self.action_repeat = size, action_repeat
        spec = self._env.action_spec()
        self.action_dim = spec.shape[0]
        self.action_low, self.action_high = spec.minimum, spec.maximum   # [-1, 1] for these tasks

    def _render(self):
        return self._env.physics.render(height=self.size, width=self.size, camera_id=0)

    def reset(self):
        self._env.reset()
        return self._render()

    def step(self, action):
        reward, done = 0.0, False
        for _ in range(self.action_repeat):
            ts = self._env.step(action)
            reward += ts.reward or 0.0
            if ts.last():
                done = True
                break
        return self._render(), reward, done

# Quick check
_env = DMCEnv(CFG["domain"], CFG["task"])
_img = _env.reset()
print("image:", _img.shape, _img.dtype, "| action_dim:", _env.action_dim)
plt.figure(figsize=(2, 2)); plt.imshow(_img); plt.axis("off"); plt.title(f'{CFG["domain"]}-{CFG["task"]}'); plt.show()

# %% [markdown]
# ## Part 2 — Data collection (random policy)
# Storage convention (one episode, T = 500 agent steps):
# - `image[t]`  : observation at time t, shape (T+1, 64, 64, 3), uint8
# - `action[t]` : the action that **led to** `image[t]` (action[0] = zeros), shape (T+1, A)
# - `reward[t]` : reward received when arriving at `image[t]` (reward[0] = 0), shape (T+1,)
#
# This alignment makes the RSSM step simple: h_t = f(h_{t-1}, z_{t-1}, action[t]).

# %%
def random_policy(env):
    return np.random.uniform(env.action_low, env.action_high).astype(np.float32)

def collect_episode(env, policy):
    img = env.reset()
    images, actions, rewards = [img], [np.zeros(env.action_dim, np.float32)], [0.0]
    done = False
    while not done:
        a = policy(env)
        img, r, done = env.step(a)
        images.append(img); actions.append(a); rewards.append(r)
    return dict(image=np.stack(images).astype(np.uint8),
                action=np.stack(actions).astype(np.float32),
                reward=np.array(rewards, np.float32))

def episode_dir(domain, task):
    d = os.path.join(ROOT, "episodes", f"{domain}_{task}")
    os.makedirs(d, exist_ok=True)
    return d

def save_episode(ep, domain, task):
    d = episode_dir(domain, task)
    idx = len(glob.glob(os.path.join(d, "ep_*.npz")))
    np.savez_compressed(os.path.join(d, f"ep_{idx:04d}.npz"), **ep)

# %% [markdown]
# ### 2a. Random-policy returns (lower-bound baseline table)

# %%
results_path = os.path.join(ROOT, "logs", "random_returns.json")
if os.path.exists(results_path):
    random_returns = json.load(open(results_path))
    print("Loaded saved random returns.")
else:
    random_returns = {}
    for (dom, tsk) in CFG["eval_tasks"]:
        env = DMCEnv(dom, tsk, seed=CFG["seed"] + 100)
        rets = []
        for i in range(CFG["random_return_episodes"]):
            ep = collect_episode(env, random_policy)
            rets.append(float(ep["reward"].sum()))
        random_returns[f"{dom}-{tsk}"] = dict(mean=float(np.mean(rets)), std=float(np.std(rets)), returns=rets)
        print(f"{dom}-{tsk}: {np.mean(rets):.1f} ± {np.std(rets):.1f}")
    json.dump(random_returns, open(results_path, "w"), indent=2)

print("\n| Task | Random return (mean ± std, %d eps) |" % CFG["random_return_episodes"])
print("|---|---|")
for k, v in random_returns.items():
    print(f"| {k} | {v['mean']:.1f} ± {v['std']:.1f} |")

# %% [markdown]
# ### 2b. Collect random training episodes for the world model (saved to Drive as they finish)

# %%
train_env = DMCEnv(CFG["domain"], CFG["task"], seed=CFG["seed"])
d = episode_dir(CFG["domain"], CFG["task"])
have = len(glob.glob(os.path.join(d, "ep_*.npz")))
t0 = time.time()
for i in range(have, CFG["train_episodes"]):
    save_episode(collect_episode(train_env, random_policy), CFG["domain"], CFG["task"])
    print(f"episode {i+1}/{CFG['train_episodes']} saved ({time.time()-t0:.0f}s)")
print("Episodes on Drive:", len(glob.glob(os.path.join(d, "ep_*.npz"))))

# %% [markdown]
# ## Part 3 — Replay buffer
# Samples `batch_size` random chunks of `seq_len` consecutive steps from stored episodes.
# Images are converted to float in [-0.5, 0.5].

# %%
AUG = os.environ.get("AUG", "0") == "1"   # random-shift augmentation on training batches

def random_shift(imgs, pad=4):
    """DrQ-style random shift: pad by `pad` (edge replicate) and crop back to 64x64.
    ONE random shift per sequence, shared by all its frames, so no fake motion is added."""
    B, T, C, H, W = imgs.shape
    x = F.pad(imgs.reshape(B, T * C, H, W), (pad, pad, pad, pad), mode="replicate")
    dx = np.random.randint(0, 2 * pad + 1, size=B); dy = np.random.randint(0, 2 * pad + 1, size=B)
    out = torch.stack([x[b, :, dy[b]:dy[b] + H, dx[b]:dx[b] + W] for b in range(B)])
    return out.reshape(B, T, C, H, W)

class ReplayBuffer:
    def __init__(self):
        self.episodes = []

    def load_dir(self, path):
        for f in sorted(glob.glob(os.path.join(path, "ep_*.npz"))):
            with np.load(f) as z:
                self.episodes.append({k: z[k] for k in z.files})
        return self

    def add(self, ep):
        self.episodes.append(ep)

    @property
    def num_steps(self):
        return sum(len(e["reward"]) for e in self.episodes)

    def sample(self, batch_size, seq_len):
        imgs, acts, rews = [], [], []
        for _ in range(batch_size):
            ep = self.episodes[np.random.randint(len(self.episodes))]
            start = np.random.randint(0, len(ep["reward"]) - seq_len + 1)
            sl = slice(start, start + seq_len)
            imgs.append(ep["image"][sl]); acts.append(ep["action"][sl]); rews.append(ep["reward"][sl])
        imgs = torch.as_tensor(np.stack(imgs), device=DEVICE).float() / 255.0 - 0.5   # (B,T,64,64,3)
        imgs = imgs.permute(0, 1, 4, 2, 3).contiguous()                                 # (B,T,3,64,64)
        if AUG:
            imgs = random_shift(imgs)
        acts = torch.as_tensor(np.stack(acts), device=DEVICE)
        rews = torch.as_tensor(np.stack(rews), device=DEVICE)
        return imgs, acts, rews

buffer = ReplayBuffer().load_dir(episode_dir(CFG["domain"], CFG["task"]))
print(f"Buffer: {len(buffer.episodes)} episodes, {buffer.num_steps} steps")
_i, _a, _r = buffer.sample(CFG["batch_size"], CFG["seq_len"])
print("images:", tuple(_i.shape), "| actions:", tuple(_a.shape), "| rewards:", tuple(_r.shape))

# Figure: grid of frames from one sampled sequence (every 5th step)
frames = (_i[0, ::5].permute(0, 2, 3, 1).cpu().numpy() + 0.5).clip(0, 1)
fig, axes = plt.subplots(1, len(frames), figsize=(1.6 * len(frames), 1.8))
for k, ax in enumerate(axes):
    ax.imshow(frames[k]); ax.axis("off"); ax.set_title(f"t={5*k}", fontsize=8)
plt.suptitle(f'Random-policy observations ({CFG["domain"]}-{CFG["task"]}, 64×64, action repeat 2)', fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "figures", "frames.png"), dpi=200); plt.show()

# %% [markdown]
# ## Part 4 — World model (DreamerV1 architecture)
# - **Encoder**: 4 conv layers (stride 2) → 1024-d embedding
# - **RSSM**: deterministic state h (GRU, 200) + stochastic state z (diagonal Gaussian, 30)
#   - prior p(z_t | h_t): guess *without* seeing the image (used for imagination)
#   - posterior q(z_t | h_t, e_t): *after* seeing the image's embedding e_t
# - **Decoder**: (h, z) → image (transposed convs), **Reward head**: (h, z) → reward

# %%
class Encoder(nn.Module):
    def __init__(self, depth=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, depth, 4, 2), nn.ReLU(),
            nn.Conv2d(depth, 2 * depth, 4, 2), nn.ReLU(),
            nn.Conv2d(2 * depth, 4 * depth, 4, 2), nn.ReLU(),
            nn.Conv2d(4 * depth, 8 * depth, 4, 2), nn.ReLU(),
        )
    def forward(self, x):                       # x: (B,T,3,64,64)
        B, T = x.shape[:2]
        return self.net(x.reshape(B * T, *x.shape[2:])).reshape(B, T, -1)   # (B,T,1024)

class Decoder(nn.Module):
    def __init__(self, feat_dim, depth=32):
        super().__init__()
        self.fc = nn.Linear(feat_dim, 32 * depth)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(32 * depth, 4 * depth, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(4 * depth, 2 * depth, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(2 * depth, depth, 6, 2), nn.ReLU(),
            nn.ConvTranspose2d(depth, 3, 6, 2),
        )
    def forward(self, feat):                    # feat: (B,T,F) -> mean image (B,T,3,64,64)
        B, T = feat.shape[:2]
        x = self.fc(feat.reshape(B * T, -1)).reshape(B * T, -1, 1, 1)
        return self.net(x).reshape(B, T, 3, 64, 64)

class MLP(nn.Module):
    def __init__(self, inp, out, hidden=400, layers=2):
        super().__init__()
        mods, d = [], inp
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ELU()]; d = hidden
        mods.append(nn.Linear(d, out))
        self.net = nn.Sequential(*mods)
    def forward(self, x):
        return self.net(x)

class RSSM(nn.Module):
    def __init__(self, action_dim, embed=1024, deter=200, stoch=30, hidden=200):
        super().__init__()
        self.deter, self.stoch = deter, stoch
        self.img_in = nn.Linear(stoch + action_dim, hidden)
        self.gru = nn.GRUCell(hidden, deter)
        self.prior_net = nn.Sequential(nn.Linear(deter, hidden), nn.ELU(), nn.Linear(hidden, 2 * stoch))
        self.post_net = nn.Sequential(nn.Linear(deter + embed, hidden), nn.ELU(), nn.Linear(hidden, 2 * stoch))

    @staticmethod
    def _stats(x):
        mean, std = x.chunk(2, -1)
        return mean, F.softplus(std) + 0.1

    def initial(self, B):
        return (torch.zeros(B, self.deter, device=DEVICE), torch.zeros(B, self.stoch, device=DEVICE))

    def img_step(self, h, z, a):
        """Prior step: advance the deterministic state, then guess z without an image."""
        h = self.gru(F.elu(self.img_in(torch.cat([z, a], -1))), h)
        mean, std = self._stats(self.prior_net(h))
        z = mean + std * torch.randn_like(std)
        return h, z, mean, std

    def obs_step(self, h, z, a, e):
        """Posterior step: same deterministic update, then correct z using the image embedding e."""
        h, _, p_mean, p_std = self.img_step(h, z, a)
        q_mean, q_std = self._stats(self.post_net(torch.cat([h, e], -1)))
        z = q_mean + q_std * torch.randn_like(q_std)
        return h, z, (p_mean, p_std), (q_mean, q_std)

    def observe(self, embeds, actions):
        """Run the posterior over a whole sequence. embeds (B,T,E), actions (B,T,A)."""
        B, T = embeds.shape[:2]
        h, z = self.initial(B)
        hs, zs, pm, ps, qm, qs = [], [], [], [], [], []
        for t in range(T):
            h, z, (a1, a2), (b1, b2) = self.obs_step(h, z, actions[:, t], embeds[:, t])
            hs.append(h); zs.append(z); pm.append(a1); ps.append(a2); qm.append(b1); qs.append(b2)
        st = lambda xs: torch.stack(xs, 1)
        return st(hs), st(zs), (st(pm), st(ps)), (st(qm), st(qs))

    def imagine_open_loop(self, h, z, actions):
        """Roll the prior forward with given actions (no images). actions (B,T,A)."""
        hs, zs = [], []
        for t in range(actions.shape[1]):
            h, z, _, _ = self.img_step(h, z, actions[:, t])
            hs.append(h); zs.append(z)
        return torch.stack(hs, 1), torch.stack(zs, 1)

class WorldModel(nn.Module):
    def __init__(self, action_dim, cfg):
        super().__init__()
        feat = cfg["deter"] + cfg["stoch"]
        self.encoder = Encoder(cfg["cnn_depth"])
        self.rssm = RSSM(action_dim, cfg["embed"], cfg["deter"], cfg["stoch"], cfg["hidden"])
        self.decoder = Decoder(feat, cfg["cnn_depth"])
        self.reward = MLP(feat, 1)
        self.cfg = cfg

    def loss(self, images, actions, rewards):
        embeds = self.encoder(images)
        h, z, (pm, ps), (qm, qs) = self.rssm.observe(embeds, actions)
        feat = torch.cat([h, z], -1)
        recon = self.decoder(feat)
        # Gaussian log-likelihoods with unit variance (= scaled squared error), summed over pixels
        image_loss = 0.5 * ((recon - images) ** 2).sum(dim=[2, 3, 4]).mean()
        reward_loss = 0.5 * ((self.reward(feat).squeeze(-1) - rewards) ** 2).mean()
        kl = td.kl_divergence(td.Normal(qm, qs), td.Normal(pm, ps)).sum(-1).mean()
        kl_loss = torch.clamp(kl, min=self.cfg["free_nats"])     # "free nats": don't push KL below 3
        total = image_loss + reward_loss + self.cfg["kl_scale"] * kl_loss
        return total, dict(total=total.item(), image=image_loss.item(),
                           reward=reward_loss.item(), kl=kl.item())

model = WorldModel(train_env.action_dim, CFG).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"], eps=CFG["eps"])
print(f"World model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

# Shape check on one small batch
with torch.no_grad():
    _i, _a, _r = buffer.sample(4, 10)
    _, _parts = model.loss(_i, _a, _r)
print("Forward pass OK:", {k: round(v, 2) for k, v in _parts.items()})

# %% [markdown]
# ## Part 5 — Train the world model (checkpoint + auto-resume)
# Stops at `train_steps` or after `time_budget_min` minutes. If Colab disconnects, Run all again:
# it reloads the latest checkpoint from Drive and continues from that step.

# %%
CKPT = os.path.join(ROOT, "checkpoints", "world_model.pt")
LOG = os.path.join(ROOT, "logs", "world_model_losses.csv")

step = 0
if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location=DEVICE)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    print("Resumed from step", step)
else:
    with open(LOG, "w", newline="") as f:
        csv.writer(f).writerow(["step", "total", "image", "reward", "kl", "minutes"])

def save_ckpt():
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, CKPT + ".tmp")
    os.replace(CKPT + ".tmp", CKPT)          # atomic: a disconnect mid-save can't corrupt the checkpoint

t_start = time.time()
model.train()
while step < CFG["train_steps"] and (time.time() - t_start) / 60 < CFG["time_budget_min"]:
    images, actions, rewards = buffer.sample(CFG["batch_size"], CFG["seq_len"])
    loss, parts = model.loss(images, actions, rewards)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
    opt.step()
    step += 1
    if step % CFG["log_every"] == 0:
        mins = (time.time() - t_start) / 60
        with open(LOG, "a", newline="") as f:
            csv.writer(f).writerow([step, parts["total"], parts["image"], parts["reward"], parts["kl"], round(mins, 2)])
        print(f"step {step:6d} | total {parts['total']:9.2f} | image {parts['image']:9.2f} | "
              f"reward {parts['reward']:.4f} | kl {parts['kl']:.2f} | {mins:.1f} min")
    if step % CFG["ckpt_every"] == 0:
        save_ckpt()
save_ckpt()
print("Done. Step", step)

# %% [markdown]
# ## Part 6 — Figures for the report

# %%
# 6a. Loss curves
rows = list(csv.DictReader(open(LOG)))
s = np.array([int(r["step"]) for r in rows])
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, key, title in zip(axes, ["image", "reward", "kl"],
                          ["Image reconstruction loss", "Reward prediction loss", "KL(posterior || prior)"]):
    ax.plot(s, [float(r[key]) for r in rows])
    ax.set_title(title, fontsize=10); ax.set_xlabel("gradient step")
    if key == "kl":
        ax.axhline(CFG["free_nats"], ls="--", c="gray", lw=1, label="free nats")
        ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "figures", "loss_curves.png"), dpi=200); plt.show()

# %%
# 6b. Reconstructions (posterior) and open-loop predictions (prior only, no images after the context)
CONTEXT, HORIZON = 5, 45
model.eval()
with torch.no_grad():
    images, actions, rewards = buffer.sample(1, CONTEXT + HORIZON)
    embeds = model.encoder(images)
    h, z, _, _ = model.rssm.observe(embeds[:, :CONTEXT], actions[:, :CONTEXT])
    recon_ctx = model.decoder(torch.cat([h, z], -1))
    h_ol, z_ol = model.rssm.imagine_open_loop(h[:, -1], z[:, -1], actions[:, CONTEXT:])
    pred_ol = model.decoder(torch.cat([h_ol, z_ol], -1))
    # full posterior reconstruction for comparison
    h_all, z_all, _, _ = model.rssm.observe(embeds, actions)
    recon_all = model.decoder(torch.cat([h_all, z_all], -1))

to_img = lambda x: (x.permute(1, 2, 0).cpu().numpy() + 0.5).clip(0, 1)
cols = [0, 2, 4, 9, 14, 19, 29, 39, 49]
fig, axes = plt.subplots(3, len(cols), figsize=(1.5 * len(cols), 4.8))
for j, t in enumerate(cols):
    axes[0, j].imshow(to_img(images[0, t])); axes[0, j].set_title(f"t={t}", fontsize=8)
    axes[1, j].imshow(to_img(recon_all[0, t]))
    pred = recon_ctx[0, t] if t < CONTEXT else pred_ol[0, t - CONTEXT]
    axes[2, j].imshow(to_img(pred))
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])
axes[0, 0].set_ylabel("real", fontsize=9)
axes[1, 0].set_ylabel("reconstruction", fontsize=9)
axes[2, 0].set_ylabel(f"open-loop\n(after t={CONTEXT-1})", fontsize=9)
plt.suptitle("World model: posterior reconstructions and open-loop predictions", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "figures", "reconstructions.png"), dpi=200); plt.show()
print("Figures saved to", os.path.join(ROOT, "figures"))

# %% [markdown]
# ## Part 7 — Full DreamerV1: actor + critic in imagination, and the collect–train loop
# Run this AFTER Parts 0–5 (it reuses `model`, `opt`, `buffer`, `train_env`).
# Each iteration: 100 updates (world model → imagine 15 steps → actor → critic), then play 1 episode
# with the actor (+ exploration noise) and add it to the buffer. Every few episodes: evaluate without noise.
# Checkpoints to Drive; if Colab disconnects, run Parts 0–4, then this cell — it resumes.

# %%
AC = dict(horizon=int(os.environ.get("HORIZON", 15)), gamma=0.99, lam=0.95, actor_lr=8e-5, value_lr=8e-5,
          updates_per_episode=100, expl_noise=float(os.environ.get("EXPL_NOISE", 0.3)), eval_every=5,
          time_budget_min=100000, max_episodes=int(os.environ.get("EPISODES", 68)))
print(f"RUN CONFIG: seed={CFG['seed']} horizon={AC['horizon']} expl_noise={AC['expl_noise']} aug={AUG} "
      f"episodes={AC['max_episodes']} -> {ROOT}", flush=True)
json.dump(dict(cfg=CFG, ac=AC, aug=AUG), open(os.path.join(ROOT, "logs", "run_config.json"), "w"), indent=2)

class Actor(nn.Module):
    """Latent state -> tanh-squashed Gaussian action (DreamerV1: 4 x 400 ELU)."""
    def __init__(self, feat, act_dim):
        super().__init__()
        self.net = MLP(feat, 2 * act_dim, hidden=400, layers=4)
    def forward(self, feat, deterministic=False):
        mean, std = self.net(feat).chunk(2, -1)
        mean = 5 * torch.tanh(mean / 5)
        std = F.softplus(std + float(os.environ.get("ACTOR_RAW_INIT_STD", 0.54))) + 1e-4          # init std ≈ 1
        if deterministic:
            return torch.tanh(mean)
        return torch.tanh(mean + std * torch.randn_like(std))   # reparameterized sample

feat_dim = CFG["deter"] + CFG["stoch"]
actor = Actor(feat_dim, train_env.action_dim).to(DEVICE)
value = MLP(feat_dim, 1, hidden=400, layers=3).to(DEVICE)
actor_opt = torch.optim.Adam(actor.parameters(), lr=AC["actor_lr"], eps=CFG["eps"])
value_opt = torch.optim.Adam(value.parameters(), lr=AC["value_lr"], eps=CFG["eps"])

def lambda_returns(rewards, values, gamma, lam):
    """rewards, values: (H+1, N). Returns (H, N) λ-returns, bootstrapped with the last value."""
    ret = values[-1]
    out = []
    for t in reversed(range(rewards.shape[0] - 1)):
        ret = rewards[t + 1] + gamma * ((1 - lam) * values[t + 1] + lam * ret)
        out.append(ret)
    return torch.stack(out[::-1])

def train_step():
    # 1) world model
    images, actions, rewards = buffer.sample(CFG["batch_size"], CFG["seq_len"])
    embeds = model.encoder(images)
    h, z, (pm, ps), (qm, qs) = model.rssm.observe(embeds, actions)
    feat = torch.cat([h, z], -1)
    image_loss = 0.5 * ((model.decoder(feat) - images) ** 2).sum(dim=[2, 3, 4]).mean()
    reward_loss = 0.5 * ((model.reward(feat).squeeze(-1) - rewards) ** 2).mean()
    kl = td.kl_divergence(td.Normal(qm, qs), td.Normal(pm, ps)).sum(-1).mean()
    wm_loss = image_loss + reward_loss + CFG["kl_scale"] * torch.clamp(kl, min=CFG["free_nats"])
    opt.zero_grad(set_to_none=True); wm_loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"]); opt.step()

    # 2) imagine H steps from every posterior state (world model frozen; gradients still flow through it)
    for p in model.parameters(): p.requires_grad_(False)
    hh = h.detach().reshape(-1, CFG["deter"]); zz = z.detach().reshape(-1, CFG["stoch"])
    feats = [torch.cat([hh, zz], -1)]
    for _ in range(AC["horizon"]):
        a = actor(feats[-1].detach())
        hh, zz, _, _ = model.rssm.img_step(hh, zz, a)
        feats.append(torch.cat([hh, zz], -1))
    feats = torch.stack(feats)                                   # (H+1, N, F)
    im_rewards = model.reward(feats).squeeze(-1)
    im_values = value(feats).squeeze(-1)
    returns = lambda_returns(im_rewards, im_values, AC["gamma"], AC["lam"])   # (H, N)
    discount = (AC["gamma"] ** torch.arange(AC["horizon"], device=DEVICE)).unsqueeze(1)

    # 3) actor: maximize λ-returns (backprop through the learned dynamics)
    actor_loss = -(discount * returns).mean()
    actor_opt.zero_grad(set_to_none=True); actor_loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), CFG["grad_clip"]); actor_opt.step()
    for p in model.parameters(): p.requires_grad_(True)

    # 4) critic: regress values toward (detached) λ-returns
    v_pred = value(feats[:-1].detach()).squeeze(-1)
    value_loss = 0.5 * (discount * (v_pred - returns.detach()) ** 2).mean()
    value_opt.zero_grad(set_to_none=True); value_loss.backward()
    nn.utils.clip_grad_norm_(value.parameters(), CFG["grad_clip"]); value_opt.step()
    return dict(image=image_loss.item(), reward=reward_loss.item(), kl=kl.item(),
                actor=actor_loss.item(), value=value_loss.item(), imag_return=returns.mean().item())

@torch.no_grad()
def run_episode(env, explore):
    """Play one episode with the actor, tracking the latent state with the posterior at every step."""
    img = env.reset()
    h, z = model.rssm.initial(1)
    prev_a = torch.zeros(1, env.action_dim, device=DEVICE)
    images, actions, rewards = [img], [np.zeros(env.action_dim, np.float32)], [0.0]
    done = False
    while not done:
        x = torch.as_tensor(np.ascontiguousarray(img), device=DEVICE).float().div(255).sub(0.5).permute(2, 0, 1)[None, None]
        e = model.encoder(x)[:, 0]
        h, z, _, _ = model.rssm.obs_step(h, z, prev_a, e)
        a = actor(torch.cat([h, z], -1), deterministic=not explore)
        if explore:
            a = (a + AC["expl_noise"] * torch.randn_like(a)).clamp(-1, 1)
        a_np = a[0].cpu().numpy().astype(np.float32)
        img, r, done = env.step(a_np)
        images.append(img); actions.append(a_np); rewards.append(r)
        prev_a = a
    return dict(image=np.stack(images).astype(np.uint8), action=np.stack(actions),
                reward=np.array(rewards, np.float32))

# ---- checkpoint / resume ----
AC_CKPT = os.path.join(ROOT, "checkpoints", "dreamer_full.pt")
RET_LOG = os.path.join(ROOT, "logs", "dreamer_returns.csv")
episodes_done, env_steps = 0, buffer.num_steps * CFG["action_repeat"]
if os.path.exists(AC_CKPT):
    ck = torch.load(AC_CKPT, map_location=DEVICE)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    actor.load_state_dict(ck["actor"]); value.load_state_dict(ck["value"])
    actor_opt.load_state_dict(ck["actor_opt"]); value_opt.load_state_dict(ck["value_opt"])
    episodes_done = ck["episodes_done"]
    print(f"Resumed full Dreamer after {episodes_done} agent episodes")
else:
    WM_CKPT = os.path.join(ROOT, "checkpoints", "world_model.pt")
    if os.path.exists(WM_CKPT):   # start from the world model trained in Part 5
        ck = torch.load(WM_CKPT, map_location=DEVICE)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        print(f"Loaded pretrained world model (step {ck['step']})")
    with open(RET_LOG, "w", newline="") as f:
        csv.writer(f).writerow(["episode", "env_steps", "kind", "return", "imag_return", "minutes"])

def save_full():
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), actor=actor.state_dict(),
                    value=value.state_dict(), actor_opt=actor_opt.state_dict(),
                    value_opt=value_opt.state_dict(), episodes_done=episodes_done), AC_CKPT + ".tmp")
    os.replace(AC_CKPT + ".tmp", AC_CKPT)

eval_env = DMCEnv(CFG["domain"], CFG["task"], seed=CFG["seed"] + 1)
t0 = time.time()
while (time.time() - t0) / 60 < AC["time_budget_min"] and episodes_done < AC["max_episodes"]:
    for _ in range(AC["updates_per_episode"]):
        stats = train_step()
    ep = run_episode(train_env, explore=True)
    buffer.add(ep); save_episode(ep, CFG["domain"], CFG["task"])
    episodes_done += 1
    env_steps = buffer.num_steps * CFG["action_repeat"]
    mins = (time.time() - t0) / 60
    rows = [[episodes_done, env_steps, "train", float(ep["reward"].sum()), stats["imag_return"], round(mins, 1)]]
    msg = (f"ep {episodes_done:3d} | env steps {env_steps:7d} | train return {ep['reward'].sum():6.1f} | "
           f"imag return {stats['imag_return']:6.2f} | image {stats['image']:.2f} | {mins:.0f} min")
    if episodes_done % AC["eval_every"] == 0:
        ev = float(run_episode(eval_env, explore=False)["reward"].sum())
        rows.append([episodes_done, env_steps, "eval", ev, stats["imag_return"], round(mins, 1)])
        msg += f" | EVAL return {ev:6.1f}"
        save_full()
    with open(RET_LOG, "a", newline="") as f:
        csv.writer(f).writerows(rows)
    print(msg, flush=True)
save_full()

# Final evaluation on fixed seeds 1000-1009 (same protocol as the upstream run), no exploration noise
FINAL = os.path.join(ROOT, "logs", "final_eval.json")
if not os.path.exists(FINAL) or json.load(open(FINAL)).get("episodes_done") != episodes_done:
    rets = [float(run_episode(DMCEnv(CFG["domain"], CFG["task"], seed=s), explore=False)["reward"].sum())
            for s in range(1000, 1010)]
    json.dump(dict(episodes_done=episodes_done, env_steps=env_steps, seed=CFG["seed"], horizon=AC["horizon"],
                   expl_noise=AC["expl_noise"], aug=AUG, returns=rets, mean=float(np.mean(rets)),
                   std=float(np.std(rets, ddof=1))), open(FINAL, "w"), indent=2)
r = json.load(open(FINAL))
print(f"FINAL EVAL (seeds 1000-1009): {r['mean']:.1f} +- {r['std']:.1f}", flush=True)

# %%
# Return curve for the report
rows = list(csv.DictReader(open(RET_LOG)))
plt.figure(figsize=(5.5, 3.2))
for kind, style in [("train", "o-"), ("eval", "s-")]:
    r = [x for x in rows if x["kind"] == kind]
    if r:
        plt.plot([int(x["env_steps"]) for x in r], [float(x["return"]) for x in r], style, ms=3,
                 label=f"Dreamer ({kind}{', with noise' if kind == 'train' else ''})")
rr = random_returns.get(f'{CFG["domain"]}-{CFG["task"]}')
if rr:
    plt.axhline(rr["mean"], ls="--", c="gray", label="random policy")
plt.xlabel("environment steps"); plt.ylabel("episode return")
plt.title(f'DreamerV1 (ours) on {CFG["domain"]}-{CFG["task"]}', fontsize=10)
plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "return_curve.png"), dpi=200); plt.show()
