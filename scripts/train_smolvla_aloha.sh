#!/usr/bin/env bash
# Fine-tune SmolVLA (lerobot/smolvla_base) on ALOHA sim transfer cube (50 human demonstrations).
#
# Usage:  bash scripts/train_smolvla_aloha.sh <run_name> [extra lerobot-train args...]
# Example: bash scripts/train_smolvla_aloha.sh aloha_smolvla_s1000 --seed=1000
#
# Same recipe as on PushT (scripts/train_smolvla.sh): batch 32, 20k steps, schedule over the run length.
# ALOHA has one 480x640 top camera and 14 joint positions as state and action (two 7-DoF arms), so the
# image key is renamed to the model's camera1 and the feature shapes are set explicitly.
# LEROBOT_TRAIN overrides the training command (e.g. scripts/train_smolvla_visionft.py).
# ALOHA_DATASET overrides the dataset (e.g. lerobot/aloha_sim_insertion_human, scripts/run_aloha_insertion.sh).
set -euo pipefail

RUN_NAME=${1:?usage: bash scripts/train_smolvla_aloha.sh <run_name> [extra args]}
shift

${LEROBOT_TRAIN:-lerobot-train} \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=${ALOHA_DATASET:-lerobot/aloha_sim_transfer_cube_human} \
  --rename_map='{"observation.images.top": "observation.images.camera1"}' \
  --policy.input_features='{"observation.images.camera1": {"type": "VISUAL", "shape": [3, 480, 640]}, "observation.state": {"type": "STATE", "shape": [14]}}' \
  --policy.output_features='{"action": {"type": "ACTION", "shape": [14]}}' \
  --batch_size=32 \
  --steps=20000 \
  --policy.scheduler_decay_steps=20000 \
  --num_workers=8 \
  --save_freq=5000 \
  --log_freq=100 \
  --env_eval_freq=0 \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --output_dir="outputs/train/${RUN_NAME}" \
  "$@"
