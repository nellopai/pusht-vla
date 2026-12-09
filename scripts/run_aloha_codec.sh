#!/usr/bin/env bash
# Codec intervention for frozen SmolVLA on ALOHA transfer cube (no training).
#
# The demonstrations are AV1 video; the simulator gives raw renders. Evaluate the unchanged 20k checkpoints with
# every test image AV1 round-tripped like the dataset (scripts/codec_patch.py):
#   aloha_frozen_s<seed>_020000_a40_testcodec_n100    480x640 model: should improve if the codec gap hurts it
#   aloha_frozenlr_s<seed>_020000_a40_testcodec_n100  72x96 model (codec, then downsampling): control, no change
#                                                    expected since downsampling already removes the artefacts
# Same settings as scripts/run_aloha_evals.sh (100 episodes, env seeds 1000-1099, 40 actions per chunk).
#
# Usage: bash scripts/run_aloha_codec.sh <gpu> <seed> [<seed> ...]
set -uo pipefail
export MUJOCO_GL=egl
GPU=${1:?usage: bash scripts/run_aloha_codec.sh <gpu> <seed>...}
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
  run aloha_frozen_s${seed}_020000_a40_testcodec_n$N python scripts/eval_smolvla_codec.py --task "$TASK" \
    --policy.path=outputs/train/aloha_frozen_s$seed/checkpoints/020000/pretrained_model "${COMMON[@]}"
  run aloha_frozenlr_s${seed}_020000_a40_testcodec_n$N env LOWRES=1 python scripts/eval_smolvla_codec.py --task "$TASK" \
    --policy.path=outputs/train/aloha_frozenlr_s$seed/checkpoints/020000/pretrained_model "${COMMON[@]}"
done
echo "$(date +%F_%T) codec done (GPU $GPU)"
