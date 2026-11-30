#!/usr/bin/env bash
set -euo pipefail

STEPS="$1"

ROOT="$HOME/work/Palmisano/Medical_AI"
OUT_ROOT="generated_samples/thesis_202_steps${STEPS}_4gpu"

COUNTS=(51 51 50 50)
SEEDS=(42 43 44 45)

mkdir -p "$OUT_ROOT"

run_gpu() {
    GPU="$1"
    COUNT="$2"
    SEED="$3"

    PART="$OUT_ROOT/part_${GPU}"
    mkdir -p "$PART"

    echo "GPU $GPU -> $COUNT MRI | steps=$STEPS | seed=$SEED"

    (
        CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. \
        /usr/bin/time -f $'ELAPSED_SEC=%e\nMAX_RSS_KB=%M' \
        python -u scripts/generate.py \
          --checkpoint_path checkpoints_flowlet/flowlet_rfm182_base_200ep_b64/fmw_best.pth \
          --config_path checkpoints_flowlet/flowlet_rfm182_base_200ep_b64/config.json \
          --condition_ranges_path checkpoints_flowlet/flowlet_rfm182_base_200ep_b64/condition_ranges.json \
          --output_dir "$PART" \
          --num_synthetic "$COUNT" \
          --save_size 182 218 182 \
          --num_flow_steps "$STEPS" \
          --batch_size 4 \
          --device cuda \
          --seed "$SEED" \
          --generation_conditions \
        2>&1 | tee "$PART/stdout.log"
    ) &
}

for GPU in 0 1 2 3; do
    run_gpu "$GPU" "${COUNTS[$GPU]}" "${SEEDS[$GPU]}"
done

wait

echo
echo "Totale MRI:"
find "$OUT_ROOT" -name "*.nii.gz" | wc -l
echo "DONE steps=$STEPS"
