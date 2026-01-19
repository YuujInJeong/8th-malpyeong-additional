#!/bin/bash
#SBATCH --job-name=prefetch_models
#SBATCH --output=logs/slurm-%j_prefetch.out
#SBATCH --error=logs/slurm-%j_prefetch.err
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=20G
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4

# =============================================================================
# 00_prefetch_models.sbatch - HuggingFace 모델 사전 다운로드
# =============================================================================
# 사용법: sbatch slurm/00_prefetch_models.sbatch
# =============================================================================

set -e

# ===== 환경 정보 출력 (필수) =====
echo "=============================================="
echo "[INFO] === PREFETCH MODELS JOB START ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] job_name=$SLURM_JOB_NAME"
echo "[INFO] partition=$SLURM_JOB_PARTITION"
echo "[INFO] host=$(hostname)"
echo "[INFO] pwd=$(pwd)"
echo "[INFO] python=$(which python)"
echo "[INFO] start=$(date)"
echo "=============================================="

# GPU 정보
echo ""
echo "[INFO] === GPU INFO ==="
nvidia-smi || echo "[WARN] nvidia-smi failed"

# ===== 환경 변수 설정 =====
export PROJECT_ROOT="/data/guswns0429/repos/malpyeong_parliament"
export HF_HOME="/data/guswns0429/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export PYTHONUNBUFFERED=1

echo ""
echo "[INFO] === ENVIRONMENT VARIABLES ==="
echo "[INFO] PROJECT_ROOT=$PROJECT_ROOT"
echo "[INFO] HF_HOME=$HF_HOME"
echo "[INFO] TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE"
echo "=============================================="

# 캐시 디렉토리 생성
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE"

# ===== Conda 환경 활성화 =====
echo ""
echo "[INFO] === CONDA ACTIVATION ==="
source ~/.bashrc
conda activate nams || {
    echo "[ERROR] Conda 환경 'nams' 활성화 실패"
    echo "[INFO] 먼저 setup_env.sh를 실행하세요"
    exit 1
}
echo "[OK] Conda env: $(conda info --envs | grep '*')"

# ===== PyTorch CUDA 확인 =====
echo ""
echo "[INFO] === PYTORCH CUDA CHECK ==="
python -c "
import torch
print(f'[INFO] torch_version={torch.__version__}')
print(f'[INFO] cuda_available={torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'[INFO] cuda_version={torch.version.cuda}')
    print(f'[INFO] device_name={torch.cuda.get_device_name(0)}')
    print(f'[INFO] device_count={torch.cuda.device_count()}')
"

# ===== 모델 다운로드 =====
echo ""
echo "[INFO] === MODEL PREFETCH START ==="
echo "[INFO] 소형 모델부터 순차적으로 다운로드합니다..."

cd "$PROJECT_ROOT"

# 기본 모델 세트 다운로드 (필요에 따라 수정)
# 소형 모델: 테스트 및 빠른 실험용
# 중형 모델: 실제 실험용
MODELS_TO_DOWNLOAD="phi-2 bart-ko t5-ko"

echo "[INFO] 다운로드 예정 모델: $MODELS_TO_DOWNLOAD"

python -m src.utils.prefetch_models --models $MODELS_TO_DOWNLOAD

# ===== 완료 =====
echo ""
echo "=============================================="
echo "[INFO] === PREFETCH MODELS JOB COMPLETE ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] end=$(date)"
echo "=============================================="

# 캐시 크기 확인
echo ""
echo "[INFO] === CACHE SIZE ==="
du -sh "$HF_HOME" 2>/dev/null || echo "[INFO] 캐시 크기 확인 불가"
du -sh "$HF_HOME"/* 2>/dev/null || true
