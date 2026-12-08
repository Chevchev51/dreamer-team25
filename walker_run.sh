#!/bin/bash
# Daniel's walker-walk run on a fresh g5.xlarge (Ubuntu 22.04 Deep Learning AMI).
# Usage:  bash walker_run.sh <horizon> [seed]   e.g.  bash walker_run.sh 5 1   -- log: ~/walker_h<H>_s<seed>.log
# The machine ALWAYS turns itself off: when the run ends, if anything fails, or after 12 h at the latest.
H=${1:?give the horizon, e.g. 5 or 30}
SEED=${2:-0}
RUN=walker_h${H}_s${SEED}
LOG=$HOME/$RUN.log
exec > >(tee -a "$LOG") 2>&1
cd "$HOME"
echo "=== $(date -u '+%F %T UTC')  setup for $RUN"
sudo shutdown -h +720                       # safety net: off after 12 hours no matter what

if [ -f /opt/pytorch/bin/activate ]; then source /opt/pytorch/bin/activate
elif command -v conda >/dev/null; then source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate pytorch
fi
python --version
pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 \
  || echo "=== torch 2.8.0 not available for this Python, keeping the preinstalled torch"
if ! pip install -q numpy==2.2.6 matplotlib==3.10.6 dm_control==1.0.52 mujoco==4.0.1; then
  # Newer Python (e.g. 3.13 on Ubuntu 26.04): labmaze has no build, so install dm_control without it
  echo "=== falling back to dm_control --no-deps"
  pip install -q --no-deps dm_control==1.0.52
  pip install -q numpy==2.2.6 matplotlib==3.10.6 mujoco==4.0.1 absl-py dm-env dm-tree glfw lxml protobuf pyopengl pyparsing scipy tqdm \
    || pip install -q numpy matplotlib mujoco absl-py dm-env dm-tree glfw lxml protobuf pyopengl pyparsing scipy tqdm
fi
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
if ! python -c "from dm_control import suite; suite.load('walker','walk').physics.render(64, 64)"; then
  echo "=== EGL render failed, installing EGL libraries"
  sudo apt-get update -qq && sudo apt-get install -y -qq libegl1 libgles2 libopengl0
fi
python -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.is_available())"

echo "=== $(date -u '+%F %T UTC')  START $RUN"
DOMAIN=walker TASK=walk SEED=$SEED HORIZON=$H EPISODES=1000 python dreamer_task.py "$RUN"
echo "=== $(date -u '+%F %T UTC')  END $RUN (exit $?), shutting down"
sudo shutdown -h now
