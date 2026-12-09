#!/usr/bin/env bash
# Train Diffusion Policy from scratch on ALOHA sim transfer cube (50 human demonstrations).
#
# Usage:  bash scripts/train_diffusion_aloha.sh <run_name> [extra lerobot-train args...]
# Example: bash scripts/train_diffusion_aloha.sh aloha_dp_s1000 --seed=1000
#
# Same architecture as on PushT (scripts/train_diffusion.sh): GroupNorm, ResNet-18 from scratch, random crop
# at ~0.9 of the image side, LeRobot's diffusion optimizer and schedule. Two adaptations to ALOHA:
#   - Time spans instead of step counts: PushT predicts 16 steps at 10 Hz (1.6 s) and executes 8 (0.8 s);
#     at ALOHA's 50 Hz that is 80 predicted and 40 executed actions.
#   - The 480x640 camera image is resized to 240x320 before the crop (216x288).
set -euo pipefail

RUN_NAME=${1:?usage: bash scripts/train_diffusion_aloha.sh <run_name> [extra args]}
shift

lerobot-train \
  --policy.type=diffusion \
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human \
  --policy.horizon=80 \
  --policy.n_action_steps=40 \
  --policy.resize_shape='[240, 320]' \
  --policy.crop_shape='[216, 288]' \
  --policy.use_group_norm=true \
  --policy.pretrained_backbone_weights=null \
  --batch_size=32 \
  --steps=20000 \
  --num_workers=8 \
  --save_freq=5000 \
  --log_freq=100 \
  --env_eval_freq=0 \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --output_dir="outputs/train/${RUN_NAME}" \
  "$@"
