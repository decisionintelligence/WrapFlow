#!/usr/bin/env bash
set -euo pipefail

script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
repo_root="$(CDPATH= cd -- "${script_dir}/../.." && pwd)"
cd "${repo_root}"

python_bin="${PYTHON:-python}"
accelerate_bin="${ACCELERATE_BIN:-accelerate}"
use_gpu="${USE_GPU:-1}"
use_multi_gpu="${USE_MULTI_GPU:-0}"
gpu_id="${GPU_ID:-0}"

if [ "${use_multi_gpu}" -eq 0 ]; then
    launch_command=("${python_bin}")
else
    launch_command=("${accelerate_bin}" "launch")
fi

model_name="CTFlow"
dataset_name="USHCN"
dataset_root_path="${DATASET_ROOT_PATH:-storage/datasets/${dataset_name}}"
model_id="${MODEL_ID:-${model_name}_${dataset_name}}"

train_epochs="${TRAIN_EPOCHS:-200}"
patience="${PATIENCE:-10}"
itr="${ITR:-5}"
batch_size="${BATCH_SIZE:-96}"
learning_rate="${LEARNING_RATE:-0.01}"
num_workers="${NUM_WORKERS:-0}"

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
    --seq_len 150 \
    --pred_len 3 \
    --enc_in 5 \
    --dec_in 5 \
    --c_out 5 \
    --loss CTFlowLoss \
    --num_workers "${num_workers}" \
    --train_epochs "${train_epochs}" \
    --patience "${patience}" \
    --val_interval 1 \
    --itr "${itr}" \
    --batch_size "${batch_size}" \
    --learning_rate "${learning_rate}" \
    --d_model 48 \
    --d_ff 96 \
    --e_layers 1 \
    --n_layers 1 \
    --n_heads 4 \
    --dropout 0.0 \
    --mask_revin 0 \
    --tpatchgnn_te_dim 10 \
    --ctflow_tau_gap 2.0 \
    --ctflow_span_ratio 0.12 \
    --ctflow_span_min_points 2 \
    --ctflow_span_max_points 6 \
    --ctflow_max_history_events 0 \
    --ctflow_future_weight 1.0 \
    --ctflow_history_weight 0.0 \
    --ctflow_direct_weight 1.0 \
    --ctflow_direct_loss mse \
    --ctflow_flow_loss mse \
    --ctflow_eval_mode flow \
    --ctflow_ode_steps 4 \
    --ctflow_solver euler \
    "$@"
