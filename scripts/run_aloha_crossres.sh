#!/usr/bin/env bash
# Cross-resolution evaluation of frozen SmolVLA on ALOHA transfer cube (no training).
#
# Question: frozen SmolVLA succeeds more often with 72x96 images than with 480x640 (88-91% vs 74-75%). Is that
# an inference effect (the frozen encoder's low-res features are better at test time) or a training effect
# (low-res training regularises the action head)? Swap the test resolution of the 20k checkpoints:
#   aloha_frozen_s<seed>_020000_a40_testlr_n100     trained on 480x640, evaluated with 72x96 images
#   aloha_frozenlr_s<seed>_020000_a40_testfull_n100 trained on 72x96,  evaluated with 480x640 images
# Same settings as scripts/run_aloha_evals.sh (100 episodes, env seeds 1000-1099, 40 actions per chunk).
#
# Usage: bash scripts/run_aloha_crossres.sh <gpu> <seed> [<seed> ...]
set -uo pipefail
export MUJOCO_GL=egl
GPU=${1:?usage: bash scripts/run_aloha_crossres.sh <gpu> <seed>...}
shift
export CUDA_VISIBLE_DEVICES=$GPU

N=100
TASK="Pick up the cube with the right arm and transfer it to the left arm."
COMMON=(--env.type=aloha --env.task=AlohaTransferCube-v0 --eval.n_episodes=$N --eval.batch_size=10
        --seed=1000 --policy.device=cuda --policy.n_action_steps=40
        --rename_map='{"observation.images.top": "observation.images.camera1"}')
mkdir -p outputs/logs outputs/eval

run() {  # run <name> <command...>
  local name=$1; shift
  if [[ -f outputs/eval/$name/eval_info.json ]]; then return; fi
  echo "$(date +%F_%T) start $name"
  "$@" --output_dir=outputs/eval/$name > outputs/logs/eval_$name.log 2>&1 \
    && echo "$(date +%F_%T) done  $name" || echo "$(date +%F_%T) FAILED $name (see log)"
}

for seed in "$@"; do
  run aloha_frozen_s${seed}_020000_a40_testlr_n$N python scripts/eval_smolvla_lowres.py --task "$TASK" \
    --policy.path=outputs/train/aloha_frozen_s$seed/checkpoints/020000/pretrained_model "${COMMON[@]}"
  run aloha_frozenlr_s${seed}_020000_a40_testfull_n$N python scripts/eval_smolvla.py --task "$TASK" \
    --policy.path=outputs/train/aloha_frozenlr_s$seed/checkpoints/020000/pretrained_model "${COMMON[@]}"
done
echo "$(date +%F_%T) crossres done (GPU $GPU)"
