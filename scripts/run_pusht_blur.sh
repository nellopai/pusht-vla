#!/usr/bin/env bash
# Frozen SmolVLA on PushT with images Gaussian-blurred (scripts/blur_patch.py, sigma 0.375 px = ALOHA's 2.5 px scaled
# to 96x96), then evaluation, blurred the same way. Prediction fixed before the runs: no change vs. the unblurred
# runs (PushT images are already at the resolution the ALOHA filter keeps).
#   20k: as smolvla_full_s<seed>   (equal steps)  -> outputs/eval/smolvla_blur_s<seed>_020000_a8_n100
#   40k: as smolvla_full40k_s<seed> (equal cost)  -> outputs/eval/smolvla_blur40k_s<seed>_040000_a8_n100
#
# Usage: bash scripts/run_pusht_blur.sh <gpu> <seed> <20k|40k>
set -uo pipefail
GPU=${1:?usage: bash scripts/run_pusht_blur.sh <gpu> <seed> <20k|40k>}
SEED=${2:?}; LEN=${3:?}
export CUDA_VISIBLE_DEVICES=$GPU BLUR_SIGMA=0.375
STEPS=${STEPS:-$([[ $LEN == 40k ]] && echo 40000 || echo 20000)}
NAME=$([[ $LEN == 40k ]] && echo smolvla_blur40k_s$SEED || echo smolvla_blur_s$SEED)
mkdir -p outputs/logs outputs/eval
log() { echo "$(date +%F_%T) $*"; }

if [[ ! -f outputs/train/$NAME/DONE ]]; then
  log "start train $NAME gpu=$GPU"
  LEROBOT_TRAIN="python scripts/train_smolvla_blur.py" bash scripts/train_smolvla.sh $NAME --seed=$SEED \
    --steps=$STEPS --policy.scheduler_decay_steps=$STEPS --save_freq=$STEPS > outputs/logs/$NAME.log 2>&1 \
    || { log "FAILED train $NAME"; exit 1; }
  touch outputs/train/$NAME/DONE
  log "done  train $NAME"
fi

STEP=$(printf %06d $STEPS)
CKPT=outputs/train/$NAME/checkpoints/$STEP/pretrained_model
python - "$CKPT/config.json" <<'PY'  # as strip_unused_cameras in run_evals.sh
import json, os, shutil, sys
p = sys.argv[1]
if not os.path.exists(p + ".orig"):
    shutil.copy(p, p + ".orig")
c = json.load(open(p))
for k in ("observation.images.camera2", "observation.images.camera3"):
    c["input_features"].pop(k, None)
json.dump(c, open(p, "w"), indent=4)
PY
EVAL=${NAME}_${STEP}_a8_n${N:-100}
if [[ ! -f outputs/eval/$EVAL/eval_info.json ]]; then
  log "start eval $EVAL"
  python scripts/eval_smolvla_blur.py --policy.path=$CKPT --policy.n_action_steps=8 \
    --rename_map='{"observation.image": "observation.images.camera1"}' \
    --env.type=pusht --eval.n_episodes=${N:-100} --eval.batch_size=10 --seed=1000 --policy.device=cuda \
    --output_dir=outputs/eval/$EVAL > outputs/logs/eval_$EVAL.log 2>&1 && log "done  eval $EVAL" || log "FAILED eval $EVAL"
fi
