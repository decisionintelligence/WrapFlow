#!/usr/bin/env bash
set -euo pipefail

script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
repo_root="$(CDPATH= cd -- "${script_dir}/../.." && pwd)"
cd "${repo_root}"

python_bin="${PYTHON:-python}"
accelerate_bin="${ACCELERATE_BIN:-accelerate}"
use_gpu="${USE_GPU:-1}"
use_multi_gpu="${USE_MULTI_GPU:-0}"
gpu_id="${GPU_ID:-5}"

if [ "${use_multi_gpu}" -eq 0 ]; then
    launch_command=("${python_bin}")
else
    launch_command=("${accelerate_bin}" "launch")
fi

model_name="CTFlow"
dataset_name="HumanActivity"
dataset_root_path="${DATASET_ROOT_PATH:-storage/datasets/${dataset_name}}"
model_id="${MODEL_ID:-${model_name}_${dataset_name}}"

train_epochs="${TRAIN_EPOCHS:-100}"
patience="${PATIENCE:-10}"
itr="${ITR:-5}"
batch_size="${BATCH_SIZE:-32}"
learning_rate="${LEARNING_RATE:-0.001}"

"${launch_command[@]}" main.py \
    --gpu_id "${gpu_id}" \
    --use_gpu "${use_gpu}" \
    --use_multi_gpu "${use_multi_gpu}" \
    --is_training 1 \
    --model_id "${model_id}" \
    --model_name "${model_name}" \
    --dataset_root_path "${dataset_root_path}" \
    --dataset_name "${dataset_name}" \
    --features M \
    --seq_len 3000 \
    --pred_len 300 \
    --enc_in 12 \
    --dec_in 12 \
    --c_out 12 \
    --loss CTFlowLoss \
    --num_workers 0 \
    --train_epochs "${train_epochs}" \
    --patience "${patience}" \
    --val_interval 1 \
    --itr "${itr}" \
    --batch_size "${batch_size}" \
    --learning_rate "${learning_rate}" \
    --d_model 256 \
    --d_ff 512 \
    --e_layers 3 \
    --n_layers 1 \
    --n_heads 16 \
    --dropout 0 \
    --mask_revin 1 \
    --tpatchgnn_te_dim 10 \
    --ctflow_tau_gap 0.03 \
    --ctflow_span_ratio 0.10 \
    --ctflow_span_min_points 4 \
    --ctflow_span_max_points 24 \
    --ctflow_max_history_events 0 \
    --ctflow_future_weight 0.5 \
    --ctflow_history_weight 0 \
    --ctflow_direct_weight 0.5 \
    --ctflow_direct_loss mse \
    --ctflow_flow_loss mse \
    --ctflow_eval_mode flow \
    --ctflow_ode_steps 4 \
    --ctflow_solver euler \
    "$@"
