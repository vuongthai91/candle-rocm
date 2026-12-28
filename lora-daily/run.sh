#!/usr/bin/env bash
# Daily LoRA retrain + eval-gate — cron entry point.
#
# Cron usage (see crontab.example):
#   15 4 * * * /path/to/candle-rocm-v2/lora-daily/run.sh
#
# Environment:
#   LORA_DAILY_DIR  store location (default ~/.lora-daily)
#   DEVICE          rocm|cpu    (default rocm)
#   EPOCHS / LR     training hyperparameters (defaults 30 / 0.05)
set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-rocm}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-0.05}"

cargo build -p lora-daily --features rocm --release
exec ./target/release/lora-daily train \
    --device "$DEVICE" --epochs "$EPOCHS" --lr "$LR"