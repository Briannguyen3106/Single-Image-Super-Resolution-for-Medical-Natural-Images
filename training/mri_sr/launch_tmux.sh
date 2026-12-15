#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/disk4/pquan/Super"
PY="/mnt/disk4/pquan/envs/super/bin/python"
H5="$ROOT/data/IXI/prepared/ixi_t1_x4.h5"
RES_DIR="$ROOT/outputs/runs/srresnet_mri/bicubic_v1"
GAN_DIR="$ROOT/outputs/runs/srgan_mri/bicubic_v1"
EVAL_DIR="$ROOT/outputs/evaluation/mri"
LOG_DIR="$ROOT/outputs/runs/mri_logs"
export TMUX_TMPDIR="$ROOT/outputs/runs/tmux_tmp"
export MPLCONFIGDIR="$ROOT/outputs/runs/mpl_cache"
mkdir -p "$LOG_DIR" "$TMUX_TMPDIR" "$MPLCONFIGDIR"

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

check_vram() {
  local min_mb="$1"
  local free_mb
  free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  echo "[vram-guard] GPU free=${free_mb} MiB (required >= ${min_mb} MiB)"
  if [ "$free_mb" -lt "$min_mb" ]; then
    echo "[vram-guard] Insufficient VRAM (${free_mb} < ${min_mb} MiB). Waiting up to 30m..."
    for _ in $(seq 1 60); do
      sleep 30
      free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
      if [ "$free_mb" -ge "$min_mb" ]; then
        echo "[vram-guard] VRAM available (${free_mb} MiB). Proceeding."
        return 0
      fi
    done
    echo "[vram-guard] Timeout waiting for ${min_mb} MiB VRAM."
    exit 1
  fi
}

cmd="${1:-help}"
case "$cmd" in
  prepare)
    tmux kill-session -t mri_prep 2>/dev/null || true
    tmux new-session -d -s mri_prep \
      "cd /mnt/disk4/pquan && PYTHONUNBUFFERED=1 PYTHONPATH=$ROOT $PY -m training.mri_sr.prepare_ixi --data-root $ROOT/data/IXI 2>&1 | tee $LOG_DIR/prepare.log"
    echo "Started tmux session: mri_prep (log: $LOG_DIR/prepare.log)"
    ;;
  train_all)
    tmux kill-session -t mri_train 2>/dev/null || true
    tmux new-session -d -s mri_train "bash $ROOT/training/mri_sr/launch_tmux.sh _run_train_all 2>&1 | tee $LOG_DIR/train_all.log"
    echo "Started tmux session: mri_train (log: $LOG_DIR/train_all.log)"
    ;;
  _run_train_all)
    cd /mnt/disk4/pquan
    if [ ! -f "$EVAL_DIR/zeroshot/summary.json" ]; then
      echo "=== Step 1: Zero-Shot Baseline Eval (Aligned Bicubic x4 + k-Space Zero-Fill Ref) ==="
      check_vram 4000
      $PY -m training.mri_sr.evaluate_mri --h5-path "$H5" --out-dir "$EVAL_DIR/zeroshot" --split test --degradation bicubic --batch-size 64
    else
      echo "=== Step 1: Zero-Shot Baseline Eval already cached at $EVAL_DIR/zeroshot/summary.json (skipping) ==="
    fi

    echo "=== Step 2: Stage 1 SRResNet-MRI (60k steps, BF16, EMA) ==="
    check_vram 4500
    $PY -m training.mri_sr.train_srresnet --h5-path "$H5" --run-dir "$RES_DIR" --degradation bicubic --total-updates 60000 --val-every 5000 --batch-size 32 --resume auto

    echo "=== Step 3: Stage 2 SRGAN-MRI (25k steps, UNetDiscriminatorSN + ShallowVGG19) ==="
    check_vram 5500
    $PY -m training.mri_sr.train_srgan --h5-path "$H5" --pretrain-g "$RES_DIR/best.pt" --run-dir "$GAN_DIR" --degradation bicubic --perceptual shallow_vgg19 --total-updates 25000 --val-every 2500 --batch-size 32 --resume auto

    echo "=== Step 4: Final Held-Out Test Evaluation (All 6 Comparators) ==="
    check_vram 4000
    $PY -m training.mri_sr.evaluate_mri --h5-path "$H5" --out-dir "$EVAL_DIR" --split test --degradation bicubic --batch-size 64 --srresnet-mri "$RES_DIR/best.pt" --srgan-mri "$GAN_DIR/best.pt"
    echo "=== ALL MRI TRAINING & EVALUATION COMPLETE ==="
    ;;
  *)
    echo "Usage: $0 {prepare|train_all}"
    exit 1
    ;;
esac
