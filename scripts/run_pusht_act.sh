#!/usr/bin/env bash
# ACT on PushT (scripts/train_act_pusht.sh), one seed, then its 100-episode evaluations.
#
# Steps: 200k = equal training cost to Diffusion Policy's 140k (per-step cost alone on the 48 GB GPU, batch 32:
# ACT ~0.05 s, Diffusion Policy 0.072 s; notes/05-latency.md). Constant learning rate, so the 20k checkpoint is the
# equal-steps result and 100k the ~70k-equivalent one. Only these three checkpoints are kept (disk space).
# Evaluation: 8 executed actions per chunk (as Diffusion Policy and SmolVLA); ACT's default 100 as a secondary setting.
# -> outputs/eval/act_full_s<seed>_<step>_a<8|100>_n100
#
# Usage: bash scripts/run_pusht_act.sh <gpu> <seed>
# Shorter chunk (reviewer control for ACT's ALOHA defaults): CHUNK=16 bash scripts/run_pusht_act.sh <gpu> <seed>
#   -> act_chunk16_s<seed>: predicts 16 actions like Diffusion Policy, executes 8; same 200k steps; no 100-action eval.
set -uo pipefail
GPU=${1:?usage: bash scripts/run_pusht_act.sh <gpu> <seed>}
SEED=${2:?usage: bash scripts/run_pusht_act.sh <gpu> <seed>}
STEPS=${STEPS:-200000}
export CUDA_VISIBLE_DEVICES=$GPU
NAME=act_full_s$SEED
EXTRA=()
if [[ -n ${CHUNK:-} ]]; then NAME=act_chunk${CHUNK}_s$SEED; EXTRA=(--policy.chunk_size=$CHUNK --policy.n_action_steps=8); SMOKE=${SMOKE:-1}; fi
KEEP=${KEEP:-"020000 100000 200000"}
COMMON=(--env.type=pusht --eval.n_episodes=${N:-100} --eval.batch_size=10 --seed=1000 --policy.device=cuda)
mkdir -p outputs/logs outputs/eval
log() { echo "$(date +%F_%T) $*"; }

prune() {  # delete checkpoints that are not evaluated, keep the newest (it may still be written)
  local d=outputs/train/$NAME/checkpoints
  [[ -d $d ]] || return 0
  local newest; newest=$(ls $d | grep -E '^[0-9]{6}$' | sort | tail -1)
  for c in $(ls $d | grep -E '^[0-9]{6}$'); do
    [[ $c == "$newest" || " $KEEP " == *" $c "* ]] || rm -rf "$d/$c"
  done
}

if [[ ! -f outputs/train/$NAME/DONE ]]; then
  log "start train $NAME gpu=$GPU"
  bash scripts/train_act_pusht.sh $NAME --seed=$SEED --steps=$STEPS --save_freq=${SAVE_FREQ:-20000} "${EXTRA[@]}" \
    > outputs/logs/$NAME.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do prune; sleep 60; done
  wait $pid || { log "FAILED train $NAME"; exit 1; }
  prune
  touch outputs/train/$NAME/DONE
  log "done  train $NAME"
fi

ev() {  # ev <step> <actions>
  local ck=outputs/train/$NAME/checkpoints/$1/pretrained_model name=${NAME}_$1_a$2_n${N:-100}
  [[ -d $ck ]] || return 0
  [[ -f outputs/eval/$name/eval_info.json ]] && return 0
  log "start eval $name"
  lerobot-eval --policy.path=$ck --policy.n_action_steps=$2 --policy.use_amp=false "${COMMON[@]}" \
    --output_dir=outputs/eval/$name > outputs/logs/eval_$name.log 2>&1 && log "done  eval $name" || log "FAILED eval $name"
}
for s in $KEEP; do ev $s 8; done
[[ -z ${SMOKE:-} ]] && { ev 020000 100; ev 200000 100; }
log "all done $NAME"
