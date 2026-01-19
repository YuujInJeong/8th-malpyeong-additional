#!/bin/bash
#SBATCH --job-name=gpu_test
#SBATCH --output=logs/slurm-%j_gpu_test.out
#SBATCH --error=logs/slurm-%j_gpu_test.err
#SBATCH --partition=debug_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=20G
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2

# =============================================================================
# GPU 테스트 스크립트 (debug 파티션용)
# =============================================================================

set -e

echo "=============================================="
echo "[INFO] === GPU DEBUG TEST ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] host=$(hostname)"
echo "[INFO] pwd=$(pwd)"
echo "[INFO] start=$(date)"
echo "=============================================="

# GPU 정보
echo ""
echo "[INFO] === GPU INFO ==="
nvidia-smi

# 환경 변수
export HF_HOME="/data/guswns0429/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"

echo ""
echo "[INFO] === ENVIRONMENT ==="
echo "[INFO] HF_HOME=$HF_HOME"
echo "[INFO] TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE"

# Conda
echo ""
echo "[INFO] === CONDA ==="
source ~/.bashrc
conda activate nams || echo "[WARN] Conda env 'nams' not found"
echo "[INFO] python=$(which python)"
echo "[INFO] python version=$(python --version 2>&1)"

# PyTorch 테스트
echo ""
echo "[INFO] === PYTORCH TEST ==="
python << 'EOF'
import torch
print(f"[INFO] torch version: {torch.__version__}")
print(f"[INFO] CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[INFO] CUDA version: {torch.version.cuda}")
    print(f"[INFO] Device count: {torch.cuda.device_count()}")
    print(f"[INFO] Device name: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] Device memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # 간단한 GPU 연산 테스트
    x = torch.randn(1000, 1000, device='cuda')
    y = torch.matmul(x, x)
    print(f"[OK] GPU computation test passed")
EOF

# HuggingFace 테스트
echo ""
echo "[INFO] === HUGGINGFACE TEST ==="
python << 'EOF'
import os
print(f"[INFO] HF_HOME: {os.environ.get('HF_HOME', 'not set')}")

try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    print(f"[OK] Transformers test passed")
    print(f"[INFO] Vocab size: {tokenizer.vocab_size}")
except Exception as e:
    print(f"[ERROR] Transformers test failed: {e}")
EOF

echo ""
echo "=============================================="
echo "[INFO] === GPU TEST COMPLETE ==="
echo "[INFO] end=$(date)"
echo "=============================================="
