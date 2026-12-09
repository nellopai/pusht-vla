#!/usr/bin/env bash
# Evaluate the ALOHA transfer-cube runs: 100 episodes per model, environment seeds 1000-1099 for all.
#
# Usage: bash scripts/run_aloha_evals.sh [--wait]
#   Evaluates every finished training run (outputs/train/aloha_*/DONE) and the official ACT checkpoint;
#   skips evaluations whose eval_info.json exists. --wait keeps polling while training runs are still going
#   (run_aloha_train.sh), then does a final pass.
# Results: outputs/eval/<name>/eval_info.json, logs in outputs/logs/eval_<name>.log
#
# SmolVLA executes 40 actions per chunk (main setting: 0.8 s at 50 Hz, the same time span as 8 actions at
# PushT's 10 Hz) and 8 (the PushT step count, appendix). It gets the dataset's instruction, not the env id.
set -uo pipefail
export MUJOCO_GL=egl

N=100
TASK="Pick up the cube with the right arm and transfer it to the left arm."
COMMON=(--env.type=aloha --env.task=AlohaTransferCube-v0 --eval.n_episodes=$N --eval.batch_size=10
        --seed=1000 --policy.device=cuda)
SMOLVLA_ARGS=(--rename_map='{"observation.images.top": "observation.images.camera1"}')
mkdir -p outputs/logs outputs/eval

strip_unused_cameras() {  # smolvla_base lists cameras 2/3; never in the batch, but lerobot-eval asks for them
  python - "$1" <<'EOF'
import json, os, shutil, sys
p = sys.argv[1]
if not os.path.exists(p + ".orig"):
    shutil.copy(p, p + ".orig")
c = json.load(open(p))
for k in ("observation.images.camera2", "observation.images.camera3"):
    c["input_features"].pop(k, None)
json.dump(c, open(p, "w"), indent=4)
EOF
}

run() {  # run <name> <command...>
  local name=$1; shift
  if [[ -f outputs/eval/$name/eval_info.json ]]; then return; fi
  echo "$(date +%F_%T) start $name"
  "$@" --output_dir=outputs/eval/$name > outputs/logs/eval_$name.log 2>&1 \
    && echo "$(date +%F_%T) done  $name" || echo "$(date +%F_%T) FAILED $name (see log)"
}

eval_finished() {
  run aloha_act_official_n$N lerobot-eval --policy.path=lerobot/act_aloha_sim_transfer_cube_human "${COMMON[@]}"
  for seed in 1000 2000 3000; do
    local d
    d=outputs/train/aloha_act_s$seed
    [[ -f $d/DONE ]] && run aloha_act_s${seed}_100000_n$N lerobot-eval \
      --policy.path=$d/checkpoints/100000/pretrained_model "${COMMON[@]}"
    d=outputs/train/aloha_dp_s$seed
    [[ -f $d/DONE ]] && run aloha_dp_s${seed}_020000_n$N lerobot-eval \
      --policy.path=$d/checkpoints/020000/pretrained_model "${COMMON[@]}"
    # Equal training cost: 60k-step schedule, evaluated at 40k (~ACT / frozen SmolVLA budget) and 60k (~unfrozen)
    d=outputs/train/aloha_dp60k_s$seed
    if [[ -f $d/DONE ]]; then
      for step in 040000 060000; do
        run aloha_dp60k_s${seed}_${step}_n$N lerobot-eval \
          --policy.path=$d/checkpoints/$step/pretrained_model "${COMMON[@]}"
      done
    fi
    # Images degraded to PushT's resolution (scripts/lowres_patch.py): 40 actions per chunk only
    for kind in frozenlr visionftlr; do
      d=outputs/train/aloha_${kind}_s$seed
      [[ -f $d/DONE ]] || continue
      strip_unused_cameras $d/checkpoints/020000/pretrained_model/config.json
      run aloha_${kind}_s${seed}_020000_a40_n$N python scripts/eval_smolvla_lowres.py --task "$TASK" \
        --policy.path=$d/checkpoints/020000/pretrained_model --policy.n_action_steps=40 \
        "${SMOLVLA_ARGS[@]}" "${COMMON[@]}"
    done
    for kind in frozen visionft; do
      d=outputs/train/aloha_${kind}_s$seed
      [[ -f $d/DONE ]] || continue
      strip_unused_cameras $d/checkpoints/020000/pretrained_model/config.json
      for a in 40 8; do
        run aloha_${kind}_s${seed}_020000_a${a}_n$N python scripts/eval_smolvla.py --task "$TASK" \
          --policy.path=$d/checkpoints/020000/pretrained_model --policy.n_action_steps=$a \
          "${SMOLVLA_ARGS[@]}" "${COMMON[@]}"
      done
    done
  done
}

eval_finished
if [[ "${1:-}" == "--wait" ]]; then
  while pgrep -f run_aloha_train.sh > /dev/null; do
    sleep 300
    eval_finished
  done
  eval_finished
  echo "$(date +%F_%T) all ALOHA evaluations done"
fi
