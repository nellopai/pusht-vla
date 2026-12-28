#!/usr/bin/env bash
# Frozen SmolVLA on ALOHA transfer cube with images blurred at 480x640 (scripts/blur_patch.py), then evaluation.
#
# Training: as aloha_frozen_s<seed> (scripts/train_smolvla_aloha.sh: 480x640, batch 32, 20k steps), every image
# Gaussian-blurred (sigma 2.5 px). Evaluation: blurred the same way, otherwise as scripts/run_aloha_evals.sh
# (100 episodes, env seeds 1000-1099, 40 actions per chunk) -> outputs/eval/aloha_frozenblur_s<seed>_020000_a40_n100
#
# Usage: bash scripts/run_aloha_blur.sh <gpu> <seed> [--after-noise]
#   --after-noise waits until the noise-augmentation runs (scripts/run_aloha_noise.sh) have finished.
# Blur-strength sweep: BLUR_SIGMA=1.25 or 5 (default 2.5) -> run aloha_frozenblur<sigma x 100>_s<seed>, e.g.
#   BLUR_SIGMA=5 bash scripts/run_aloha_blur.sh 0 1000   -> aloha_frozenblur500_s1000 (only the 20k checkpoint kept)
set -uo pipefail
export MUJOCO_GL=egl
GPU=${1:?usage: bash scripts/run_aloha_blur.sh <gpu> <seed>}
SEED=${2:?usage: bash scripts/run_aloha_blur.sh <gpu> <seed>}
export CUDA_VISIBLE_DEVICES=$GPU
export BLUR_SIGMA=${BLUR_SIGMA:-2.5}
TAG=$(python3 -c "s=float('$BLUR_SIGMA'); print('' if s == 2.5 else int(round(s * 100)))")
NAME=aloha_frozenblur${TAG}_s$SEED
EXTRA=(); [[ -n $TAG ]] && EXTRA=(--save_freq=20000)
TASK="Pick up the cube with the right arm and transfer it to the left arm."
mkdir -p outputs/logs outputs/eval logs_aloha
if [[ "${3:-}" == "--after-noise" ]]; then
  while pgrep -f run_aloha_noise.sh > /dev/null; do sleep 120; done
fi

if [[ ! -f outputs/train/$NAME/DONE ]]; then
  echo "$(date +%F_%T) start train $NAME gpu=$GPU"
  LEROBOT_TRAIN="python scripts/train_smolvla_blur.py" bash scripts/train_smolvla_aloha.sh $NAME --seed=$SEED "${EXTRA[@]}" \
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
  python scripts/eval_smolvla_blur.py --task "$TASK" --policy.path=$CKPT --policy.n_action_steps=40 \
    --rename_map='{"observation.images.top": "observation.images.camera1"}' \
    --env.type=aloha --env.task=AlohaTransferCube-v0 --eval.n_episodes=100 --eval.batch_size=10 \
    --seed=1000 --policy.device=cuda --output_dir=outputs/eval/$EVAL > outputs/logs/eval_$EVAL.log 2>&1 \
    && echo "$(date +%F_%T) done eval $EVAL" || echo "$(date +%F_%T) FAILED eval $EVAL"
fi
