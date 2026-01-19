#!/bin/bash
#SBATCH --job-name=s1_baseline
#SBATCH --output=logs/slurm-%j_s1_baseline.out
#SBATCH --error=logs/slurm-%j_s1_baseline.err
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=20G
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4

# =============================================================================
# 시나리오 1: 베이스라인 실패유형 분석
# =============================================================================

set -e

# ===== 필수 로그 출력 =====
echo "=============================================="
echo "[INFO] === SCENARIO 1: BASELINE ANALYSIS ==="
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

# ===== 실험 실행 =====
echo ""
echo "[INFO] === RUNNING SCENARIO 1 ==="

cd "$PROJECT_ROOT"

python -m src.scenarios.s1_baseline_analysis \
    --data-version v2 \
    --max-samples ${MAX_SAMPLES:-100} \
    --model-type seq2seq \
    --model-name gogamza/kobart-summarization \
    --output-dir outputs

# ===== 완료 =====
echo ""
echo "=============================================="
echo "[INFO] === SCENARIO 1 COMPLETE ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] end=$(date)"
echo "=============================================="

# 결과 파일 확인
echo ""
echo "[INFO] 생성된 결과 파일:"
find outputs/s1_baseline_analysis -type f -name "*.json" 2>/dev/null | head -10
