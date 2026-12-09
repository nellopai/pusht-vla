#!/usr/bin/env bash
# Train ACT from scratch on ALOHA sim transfer cube (50 human demonstrations).
#
# Usage:  bash scripts/train_act_aloha.sh <run_name> [extra lerobot-train args...]
# Example: bash scripts/train_act_aloha.sh aloha_act_s1000 --seed=1000
#
# ACT is the policy ALOHA was introduced with (Zhao et al., 2023). Recipe of the official LeRobot checkpoint
# lerobot/act_aloha_sim_transfer_cube_human: batch 8, 100k steps, default ACT settings (chunk 100,
# ImageNet ResNet-18, CVAE). That checkpoint is evaluated as a reference, like the pretrained DP on PushT.
set -euo pipefail

RUN_NAME=${1:?usage: bash scripts/train_act_aloha.sh <run_name> [extra args]}
shift

lerobot-train \
  --policy.type=act \
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human \
  --batch_size=8 \
  --steps=100000 \
  --num_workers=8 \
  --save_freq=25000 \
  --log_freq=100 \
  --env_eval_freq=0 \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --output_dir="outputs/train/${RUN_NAME}" \
  "$@"
