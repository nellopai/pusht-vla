#!/usr/bin/env bash
# Frozen SmolVLA on ALOHA transfer cube with pixel-noise augmentation (scripts/noise_patch.py), then evaluation.
#
# Training: as aloha_frozen_s<seed> (scripts/train_smolvla_aloha.sh: 480x640, batch 32, 20k steps), plus Gaussian
# pixel noise sigma 0.02 on every training image. Evaluation: clean images, as scripts/run_aloha_evals.sh
# (100 episodes, env seeds 1000-1099, 40 actions per chunk) -> outputs/eval/aloha_frozennoise_s<seed>_020000_a40_n100
#
# Usage: bash scripts/run_aloha_noise.sh <gpu> <seed>
set -uo pipefail
export MUJOCO_GL=egl
GPU=${1:?usage: bash scripts/run_aloha_noise.sh <gpu> <seed>}
SEED=${2:?usage: bash scripts/run_aloha_noise.sh <gpu> <seed>}
export CUDA_VISIBLE_DEVICES=$GPU
NAME=aloha_frozennoise_s$SEED
TASK="Pick up the cube with the right arm and transfer it to the left arm."
mkdir -p outputs/logs outputs/eval logs_aloha

if [[ ! -f outputs/train/$NAME/DONE ]]; then
  echo "$(date +%F_%T) start train $NAME gpu=$GPU"
  LEROBOT_TRAIN="python scripts/train_smolvla_noise.py" bash scripts/train_smolvla_aloha.sh $NAME --seed=$SEED \
    > logs_aloha/$NAME.log 2>&1 || { echo "$(date +%F_%T) FAILED train $NAME"; exit 1; }
  touch outputs/train/$NAME/DONE
  echo "$(date +%F_%T) end train $NAME"
fi

CKPT=outputs/train/$NAME/checkpoints/020000/pretrained_model
python - "$CKPT/config.json" <<'PY'  # as strip_unused_cameras in run_aloha_evals.sh
import json, os, shutil, sys
p = sys.argv[1]
if not os.path.exists(p + ".orig"):
    shutil.copy(p, p + ".orig")
c = json.load(open(p))
for k in ("observation.images.camera2", "observation.images.camera3"):
    c["input_features"].pop(k, None)
json.dump(c, open(p, "w"), indent=4)
PY
EVAL=${NAME}_020000_a40_n100
if [[ ! -f outputs/eval/$EVAL/eval_info.json ]]; then
  echo "$(date +%F_%T) start eval $EVAL"
  python scripts/eval_smolvla.py --task "$TASK" --policy.path=$CKPT --policy.n_action_steps=40 \
    --rename_map='{"observation.images.top": "observation.images.camera1"}' \
    --env.type=aloha --env.task=AlohaTransferCube-v0 --eval.n_episodes=100 --eval.batch_size=10 \
    --seed=1000 --policy.device=cuda --output_dir=outputs/eval/$EVAL > outputs/logs/eval_$EVAL.log 2>&1 \
    && echo "$(date +%F_%T) done eval $EVAL" || echo "$(date +%F_%T) FAILED eval $EVAL"
fi
