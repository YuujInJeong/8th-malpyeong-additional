#!/bin/bash
#SBATCH --job-name=s2_preprocess
#SBATCH --output=logs/slurm-%j_s2_preprocess.out
#SBATCH --error=logs/slurm-%j_s2_preprocess.err
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=20G
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4

# =============================================================================
# 시나리오 2: 전처리 3종 비교
# =============================================================================

set -e

# ===== 필수 로그 출력 =====
echo "=============================================="
echo "[INFO] === SCENARIO 2: PREPROCESS COMPARISON ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] job_name=$SLURM_JOB_NAME"
echo "[INFO] partition=$SLURM_JOB_PARTITION"
echo "[INFO] host=$(hostname)"
echo "[INFO] pwd=$(pwd)"
echo "[INFO] python=$(which python)"
echo "[INFO] start=$(date)"
echo "=============================================="

nvidia-smi || echo "[WARN] nvidia-smi failed"

# ===== 환경 설정 =====
export PROJECT_ROOT="/data/guswns0429/repos/malpyeong_parliament"
export HF_HOME="/data/guswns0429/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

echo ""
echo "[INFO] PROJECT_ROOT=$PROJECT_ROOT"
echo "[INFO] HF_HOME=$HF_HOME"

# ===== Conda 활성화 =====
source ~/.bashrc
conda activate nams || exit 1
echo "[OK] Conda activated: $(which python)"

# ===== PyTorch CUDA 확인 =====
python -c "
import torch
print(f'[INFO] torch={torch.__version__}')
print(f'[INFO] cuda={torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'[INFO] device={torch.cuda.get_device_name(0)}')
"

# ===== 전처리 데이터 존재 확인 =====
echo ""
echo "[INFO] 전처리 데이터 확인..."
for v in v0 v1 v2; do
    if [ -f "$PROJECT_ROOT/data/processed/$v/processed_data.json" ]; then
        echo "[OK] $v 데이터 존재"
    else
        echo "[WARN] $v 데이터 없음 - 전처리 먼저 실행 필요"
    fi
done

# ===== 실험 실행 =====
echo ""
echo "[INFO] === RUNNING SCENARIO 2 ==="

cd "$PROJECT_ROOT"

python -m src.scenarios.s2_preprocess_comparison \
    --max-samples ${MAX_SAMPLES:-100} \
    --model-type seq2seq \
    --model-name gogamza/kobart-summarization \
    --versions v0 v1 v2 \
    --output-dir outputs

# ===== 완료 =====
echo ""
echo "=============================================="
echo "[INFO] === SCENARIO 2 COMPLETE ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] end=$(date)"
echo "=============================================="

echo ""
echo "[INFO] 생성된 결과 파일:"
find outputs/s2_preprocess_comparison -type f -name "*.json" 2>/dev/null | head -10
