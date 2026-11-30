#!/usr/bin/env bash
set -euo pipefail

cd ~/work/Palmisano/Medical_AI/external/NV-Generate-CTMR
source ~/work/Palmisano/Medical_AI/.venv-nv-generate-ctmr/bin/activate
export MONAI_DATA_DIRECTORY="./temp_work_dir"

OUT_ROOT="generated_samples/thesis_202_maisi_ft_ode30_4gpu"
mkdir -p "$OUT_ROOT"

BASE_ENV="finetune_hc/environment_infer_smoke.json"
BASE_CFG="finetune_hc/config_infer_smoke.json"
FT_CKPT="/home/ubuntu/work/Palmisano/Medical_AI/finetune_hc/checkpoints/rflow_mr_brain_HC_finetuned_b32_200ep.pt"

# Suddivisione 202 = 51 + 51 + 50 + 50
COUNTS=(51 51 50 50)

# seed iniziale
BASE_SEED=1234

run_gpu() {
    local gpu_id="$1"
    local count="$2"
    local offset="$3"

    local part_dir="$OUT_ROOT/part_${gpu_id}"
    mkdir -p "$part_dir"

    echo "Launching GPU ${gpu_id} -> ${count} samples -> ${part_dir}"

    (
        /usr/bin/time -f $'ELAPSED_SEC=%e\nMAX_RSS_KB=%M' bash -c "
        set -euo pipefail

        for ((j=0; j<${count}; j++)); do
            idx=\$(( ${offset} + j ))
            seed=\$(( ${BASE_SEED} + idx ))

            cfg_tmp='${part_dir}/config_seed_'\${seed}'.json'
            env_tmp='${part_dir}/env_seed_'\${seed}'.json'

            SEED=\$seed CFG_TMP=\$cfg_tmp ENV_TMP=\$env_tmp PART_DIR='${part_dir}' FT_CKPT='${FT_CKPT}' BASE_CFG='${BASE_CFG}' BASE_ENV='${BASE_ENV}' python - <<'PY'
import json
import os

seed = int(os.environ['SEED'])
cfg_tmp = os.environ['CFG_TMP']
env_tmp = os.environ['ENV_TMP']
part_dir = os.environ['PART_DIR']
ft_ckpt = os.environ['FT_CKPT']
base_cfg = os.environ['BASE_CFG']
base_env = os.environ['BASE_ENV']

with open(base_cfg) as f:
    cfg = json.load(f)

with open(base_env) as f:
    env = json.load(f)

# Config inference
cfg['diffusion_unet_inference']['random_seed'] = seed
cfg['diffusion_unet_inference']['num_inference_steps'] = 30
cfg['diffusion_unet_inference']['modality'] = 29

# Env inference
env['output_dir'] = part_dir
env['existing_ckpt_filepath'] = ft_ckpt

with open(cfg_tmp, 'w') as f:
    json.dump(cfg, f, indent=4)

with open(env_tmp, 'w') as f:
    json.dump(env, f, indent=4)
PY

            CUDA_VISIBLE_DEVICES=${gpu_id} python -m scripts.diff_model_infer \
                -t configs/config_network_rflow.json \
                -e \"\$env_tmp\" \
                -c \"\$cfg_tmp\"

            rm -f \"\$cfg_tmp\" \"\$env_tmp\"
        done
        " 2>&1 | tee "${part_dir}/stdout.log"
    ) &
}

offset=0
for gpu in 0 1 2 3; do
    run_gpu "$gpu" "${COUNTS[$gpu]}" "$offset"
    offset=$(( offset + COUNTS[$gpu] ))
done

wait
echo "Tutti i processi di generazione sono terminati."
