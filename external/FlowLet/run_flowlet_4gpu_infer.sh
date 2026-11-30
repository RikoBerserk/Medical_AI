#!/usr/bin/env bash
set -euo pipefail

BASE_OUT="generated_samples/thesis_202_ode30_4gpu"
CKPT="checkpoints_flowlet/flowlet_rfm182_base_200ep_b64/fmw_best.pth"
CFG="checkpoints_flowlet/flowlet_rfm182_base_200ep_b64/config.json"
RANGES="checkpoints_flowlet/flowlet_rfm182_base_200ep_b64/condition_ranges.json"

run_job () {
  GPU_ID="$1"
  N_SAMPLES="$2"
  OUTDIR="$3"
  SEED="$4"

  echo "Launching GPU ${GPU_ID} -> ${N_SAMPLES} samples -> ${OUTDIR}"

  CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  PYTHONPATH=. \
  /usr/bin/time -f $'ELAPSED_SEC=%e\nMAX_RSS_KB=%M' \
  python -u scripts/generate.py \
    --checkpoint_path "$CKPT" \
    --config_path "$CFG" \
    --condition_ranges_path "$RANGES" \
    --output_dir "$OUTDIR" \
    --num_synthetic "$N_SAMPLES" \
    --save_size 182 218 182 \
    --num_flow_steps 30 \
    --batch_size 4 \
    --device cuda \
    --seed "$SEED" \
    --generation_conditions \
    > "${OUTDIR}/stdout.log" 2>&1 &
}

run_job 0 51 "${BASE_OUT}/part_0" 42
run_job 1 51 "${BASE_OUT}/part_1" 43
run_job 2 50 "${BASE_OUT}/part_2" 44
run_job 3 50 "${BASE_OUT}/part_3" 45

wait
echo "Tutti i processi di generazione sono terminati."
