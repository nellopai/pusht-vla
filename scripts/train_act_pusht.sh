#!/usr/bin/env bash
# Train ACT from scratch on PushT (all 206 demonstrations).
#
# Usage:  bash scripts/train_act_pusht.sh <run_name> [extra lerobot-train args...]
# Example: bash scripts/train_act_pusht.sh act_full_s1000 --seed=1000 --steps=<equal-cost steps>
#
# LeRobot's default ACT (chunk 100, ImageNet ResNet-18, CVAE, constant learning rate 1e-5: no scheduler, so a
# checkpoint at 20k steps of a longer run equals a 20k-step run). Batch 32 as for the other PushT policies.
# At evaluation it executes 8 actions per chunk like Diffusion Policy and SmolVLA (--policy.n_action_steps=8);
# the default (all 100, 10 s open-loop at 10 Hz) is evaluated as a secondary setting. See scripts/run_pusht_act.sh.
set -euo pipefail

RUN_NAME=${1:?usage: bash scripts/train_act_pusht.sh <run_name> [extra args]}
shift

lerobot-train \
  --policy.type=act \
  --dataset.repo_id=lerobot/pusht \
  --batch_size=32 \
  --steps=20000 \
  --save_freq=20000 \
  --log_freq=100 \
  --env_eval_freq=0 \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --output_dir="outputs/train/${RUN_NAME}" \
  "$@"
