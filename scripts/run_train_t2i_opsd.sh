#!/usr/bin/env bash
# Copyright 2026 AlphaGRPO Authors.
# SPDX-License-Identifier: Apache-2.0
# Single-node launcher for T2I-OPSD.
set -euo pipefail
cd "$(dirname "$0")/.."

export WANDB_MODE="${WANDB_MODE:-offline}"
args=()
add_option() {
    if [[ -n "$2" ]]; then
        args+=("$1" "$2")
    fi
}
add_option --model-path "${MODEL_PATH:-}"
add_option --srr-lora "${SRR_LORA:-}"
add_option --train-jsonl "${TRAIN_JSONL:-}"
add_option --test-jsonl "${TEST_JSONL:-}"
add_option --output-dir "${OUTPUT_DIR:-}"
add_option --grad-accum "${GRAD_ACCUM:-}"
add_option --lr "${LEARNING_RATE:-}"
add_option --beta "${BETA:-}"
add_option --max-steps "${MAX_STEPS:-}"
add_option --monitor-reward "${MONITOR_REWARD:-}"
add_option --eval-reward "${EVAL_REWARD:-}"
add_option --wandb-project "${WANDB_PROJECT:-}"

exec "${PYTHON_BIN:-python3}" -m torch.distributed.run \
    --nnodes=1 --nproc-per-node="${GPUS:-8}" \
    --master-addr=127.0.0.1 --master-port="${MASTER_PORT:-29502}" \
    --module alpha_grpo.train_opsd_beta "${args[@]}" "$@"
