#!/usr/bin/env bash
# Second ALOHA task: does blurring help frozen SmolVLA beyond transfer cube? (ALOHA insertion, 50 human demos)
#
# Same recipe as aloha_frozen / aloha_frozenblur on transfer cube (scripts/train_smolvla_aloha.sh: 480x640,
# batch 32, 20k steps; blur sigma 2.5 px via scripts/blur_patch.py, in training and evaluation), only the
# dataset, instruction and episode length (500 steps, the length of the demonstrations) differ.
# Evaluation: 100 episodes, env seeds 1000-1099, 40 actions per chunk.
#   -> outputs/eval/<name>_020000_a40_n100, name = aloha_ins_frozen_s<seed> or aloha_ins_frozenblur_s<seed>
#
# Usage: bash scripts/run_aloha_insertion.sh <gpu> <frozen|frozenblur|act_official> [seed]
set -uo pipefail
export MUJOCO_GL=egl
GPU=${1:?usage: bash scripts/run_aloha_insertion.sh <gpu> <frozen|frozenblur|act_official> [seed]}
VARIANT=${2:?variant}
SEED=${3:-1000}
export CUDA_VISIBLE_DEVICES=$GPU
export ALOHA_DATASET=lerobot/aloha_sim_insertion_human
TASK="Insert the peg into the socket."
COMMON=(--env.type=aloha --env.task=AlohaInsertion-v0 --env.episode_length=500 --eval.n_episodes=100
        --eval.batch_size=10 --seed=1000 --policy.device=cuda)
mkdir -p outputs/logs outputs/eval logs_aloha

if [[ $VARIANT == act_official ]]; then  # reference: LeRobot's ACT checkpoint for this task
  EVAL=aloha_ins_act_official_n100
  [[ -f outputs/eval/$EVAL/eval_info.json ]] || lerobot-eval --policy.path=lerobot/act_aloha_sim_insertion_human \
    "${COMMON[@]}" --output_dir=outputs/eval/$EVAL > outputs/logs/eval_$EVAL.log 2>&1 \
    && echo "$(date +%F_%T) done eval $EVAL" || echo "$(date +%F_%T) FAILED eval $EVAL"
  exit 0
fi

NAME=aloha_ins_${VARIANT}_s$SEED
case $VARIANT in
  frozen)     TRAIN=lerobot-train;                          EVALPY=scripts/eval_smolvla.py ;;
  frozenblur) TRAIN="python scripts/train_smolvla_blur.py"; EVALPY=scripts/eval_smolvla_blur.py ;;
  *) echo "unknown variant $VARIANT"; exit 1 ;;
esac

if [[ ! -f outputs/train/$NAME/DONE ]]; then
  echo "$(date +%F_%T) start train $NAME gpu=$GPU"
  LEROBOT_TRAIN="$TRAIN" bash scripts/train_smolvla_aloha.sh $NAME --seed=$SEED --save_freq=20000 \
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
  python $EVALPY --task "$TASK" --policy.path=$CKPT --policy.n_action_steps=40 \
    --rename_map='{"observation.images.top": "observation.images.camera1"}' "${COMMON[@]}" \
    --output_dir=outputs/eval/$EVAL > outputs/logs/eval_$EVAL.log 2>&1 \
    && echo "$(date +%F_%T) done eval $EVAL" || echo "$(date +%F_%T) FAILED eval $EVAL"
fi
