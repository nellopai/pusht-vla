#!/usr/bin/env bash
# ALOHA transfer cube under test-time perturbations (scripts/eval_perturbed_aloha.py): the main-table models,
# dark (brightness x 0.6) and pixel noise (sigma 25/255), 100 episodes each, env seeds 1000-1099.
# Prediction, fixed before the runs: the blur-trained frozen SmolVLA is more robust to pixel noise than the plain
# frozen one (the blur removes fine detail, which noise adds).
# -> outputs/eval/aloha_<run>_s<seed>_<step>[_a40]_perturb-<dark|noise>_n100
#
# Usage: bash scripts/run_aloha_perturb.sh <gpu> <seed>
set -uo pipefail
export MUJOCO_GL=egl
GPU=${1:?usage: bash scripts/run_aloha_perturb.sh <gpu> <seed>}
S=${2:?usage: bash scripts/run_aloha_perturb.sh <gpu> <seed>}
export CUDA_VISIBLE_DEVICES=$GPU
TASK="Pick up the cube with the right arm and transfer it to the left arm."
COMMON=(--env.type=aloha --env.task=AlohaTransferCube-v0 --eval.n_episodes=${N:-100} --eval.batch_size=10
        --seed=1000 --policy.device=cuda)
SMOLVLA=(--task "$TASK" --policy.n_action_steps=40 --rename_map='{"observation.images.top": "observation.images.camera1"}')
mkdir -p outputs/logs outputs/eval

run() {  # run <name> <command...>
  local name=$1; shift
  [[ -f outputs/eval/$name/eval_info.json ]] && return
  echo "$(date +%F_%T) start $name"
  "$@" --output_dir=outputs/eval/$name > outputs/logs/eval_$name.log 2>&1 \
    && echo "$(date +%F_%T) done  $name" || echo "$(date +%F_%T) FAILED $name (see log)"
}
ck() { echo outputs/train/$1/checkpoints/$2/pretrained_model; }

for P in noise dark; do
  E=(python scripts/eval_perturbed_aloha.py --perturb $P)
  run aloha_act_s${S}_100000_perturb-${P}_n${N:-100}     "${E[@]}" --policy.path=$(ck aloha_act_s$S 100000) "${COMMON[@]}"
  run aloha_dp60k_s${S}_040000_perturb-${P}_n${N:-100}   "${E[@]}" --policy.path=$(ck aloha_dp60k_s$S 040000) "${COMMON[@]}"
  run aloha_frozen_s${S}_020000_a40_perturb-${P}_n${N:-100}   "${E[@]}" --policy.path=$(ck aloha_frozen_s$S 020000) "${SMOLVLA[@]}" "${COMMON[@]}"
  run aloha_visionft_s${S}_020000_a40_perturb-${P}_n${N:-100} "${E[@]}" --policy.path=$(ck aloha_visionft_s$S 020000) "${SMOLVLA[@]}" "${COMMON[@]}"
  run aloha_frozenblur_s${S}_020000_a40_perturb-${P}_n${N:-100} "${E[@]}" --blur --policy.path=$(ck aloha_frozenblur_s$S 020000) "${SMOLVLA[@]}" "${COMMON[@]}"
done
echo "$(date +%F_%T) all done perturb seed $S"
