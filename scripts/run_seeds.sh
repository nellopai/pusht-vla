#!/usr/bin/env bash
# Extra training seeds for the main configurations, each followed by its 100-episode evaluations.
# Same settings as the seed-1000 runs; checkpoints every 5k steps (disk space); evaluated at 10k and 20k.
#
# Usage: bash scripts/run_seeds.sh <seed> [main|subsetH|promptaug|all]   (default: all)
# Example (as used for the results): seeds 2000 and 3000, two jobs per GPU on a machine with two 48 GB GPUs:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_seeds.sh 2000 main
# Equal-time control (Diffusion Policy, all demos, 80k steps ~ SmolVLA's 20k in wall-clock time):
#   bash scripts/train_diffusion.sh dp_full80k_s1000 --seed=1000 --steps=80000 --save_freq=5000
#   (evaluated by scripts/run_evals.sh)
set -uo pipefail

SEED=${1:?usage: bash scripts/run_seeds.sh <seed> [main|subsetH|promptaug|all]}
WHAT=${2:-all}
mkdir -p outputs/logs outputs/eval
H=$(python -c "import json; print(json.load(open('configs/subsets.json'))['H'])")
COMMON=(--env.type=pusht --eval.n_episodes=100 --eval.batch_size=10 --seed=1000 --policy.device=cuda)
SMOLVLA_ARGS=(--rename_map='{"observation.image": "observation.images.camera1"}')

log() { echo "$(date +%H:%M) $*"; }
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
train() { local name=$1; shift; log "start train $name"
  "$@" > outputs/logs/$name.log 2>&1 && log "done  train $name" || log "FAILED train $name"; }
ev() { local name=$1; shift; [[ -f outputs/eval/$name/eval_info.json ]] && return; log "start eval $name"
  "$@" --output_dir=outputs/eval/$name > outputs/logs/eval_$name.log 2>&1 && log "done  eval $name" || log "FAILED eval $name"; }
ev_dp() { for s in 010000 020000; do ck=outputs/train/$1/checkpoints/$s/pretrained_model
  [[ -d $ck ]] && ev ${1}_${s}_n100 lerobot-eval --policy.path=$ck --policy.use_amp=false "${COMMON[@]}"; done; }
ev_smolvla() { for s in 010000 020000; do ck=outputs/train/$1/checkpoints/$s/pretrained_model
  [[ -d $ck ]] && { strip_unused_cameras $ck/config.json
    ev ${1}_${s}_a8_n100 python scripts/eval_smolvla.py --policy.path=$ck --policy.n_action_steps=8 \
      "${SMOLVLA_ARGS[@]}" "${COMMON[@]}"; }; done; }

if [[ $WHAT == main || $WHAT == all ]]; then
  train smolvla_full_s$SEED bash scripts/train_smolvla.sh smolvla_full_s$SEED --seed=$SEED
  ev_smolvla smolvla_full_s$SEED
  train dp_full_s$SEED bash scripts/train_diffusion.sh dp_full_s$SEED --seed=$SEED --save_freq=5000
  ev_dp dp_full_s$SEED
fi
if [[ $WHAT == subsetH || $WHAT == all ]]; then
  train smolvla_subsetH_s$SEED bash scripts/train_smolvla.sh smolvla_subsetH_s$SEED --seed=$SEED --dataset.episodes="$H"
  ev_smolvla smolvla_subsetH_s$SEED
  train dp_subsetH_s$SEED bash scripts/train_diffusion.sh dp_subsetH_s$SEED --seed=$SEED --save_freq=5000 --dataset.episodes="$H"
  ev_dp dp_subsetH_s$SEED
fi
if [[ $WHAT == promptaug || $WHAT == all ]]; then
  train smolvla_promptaug_s$SEED env LEROBOT_TRAIN="python scripts/train_smolvla_prompts.py" \
    bash scripts/train_smolvla.sh smolvla_promptaug_s$SEED --seed=$SEED
  ck=outputs/train/smolvla_promptaug_s$SEED/checkpoints/020000/pretrained_model
  if [[ -d $ck ]]; then
    strip_unused_cameras $ck/config.json
    ev smolvla_promptaug_s${SEED}_020000_a8_n100 python scripts/eval_smolvla.py --policy.path=$ck \
      --policy.n_action_steps=8 "${SMOLVLA_ARGS[@]}" "${COMMON[@]}"
    mapfile -t HELD < <(python -c "import json; print(*json.load(open('configs/prompts.json'))['test'], sep=chr(10))")
    declare -A T=([envid]="PushT-v0" [empty]="" [paraphrase]="${HELD[0]}" [heldout2]="${HELD[1]}" \
                  [heldout3]="${HELD[2]}" [heldout4]="${HELD[3]}")
    for k in envid empty paraphrase heldout2 heldout3 heldout4; do
      ev smolvla_promptaug_s${SEED}_020000_a8_task-${k}_n100 python scripts/eval_smolvla.py --task "${T[$k]}" \
        --policy.path=$ck --policy.n_action_steps=8 "${SMOLVLA_ARGS[@]}" "${COMMON[@]}"
    done
  fi
fi
log "all done"
