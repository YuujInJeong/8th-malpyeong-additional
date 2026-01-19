#!/bin/bash
#SBATCH --job-name=s5_pivot
#SBATCH --output=logs/slurm-%j_s5_pivot.out
#SBATCH --error=logs/slurm-%j_s5_pivot.err
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=30G
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4

# =============================================================================
# 시나리오 5: 한→영→한 피벗 요약 (실험적)
# 주의: 번역 모델 + 요약 모델 = 메모리 많이 사용
# =============================================================================

set -e

# ===== 필수 로그 출력 =====
echo "=============================================="
echo "[INFO] === SCENARIO 5: PIVOT TRANSLATION ==="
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
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'[INFO] gpu_memory={mem:.1f}GB')
"

# ===== 실험 실행 =====
echo ""
echo "[INFO] === RUNNING SCENARIO 5 ==="
echo "[INFO] 주의: 번역이 느려서 샘플 수 적게 설정"

cd "$PROJECT_ROOT"

python -m src.scenarios.s5_pivot_translation \
    --data-version v2 \
    --max-samples ${MAX_SAMPLES:-10} \
    --output-dir outputs

# ===== 완료 =====
echo ""
echo "=============================================="
echo "[INFO] === SCENARIO 5 COMPLETE ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] end=$(date)"
echo "=============================================="

echo ""
echo "[INFO] 생성된 결과 파일:"
find outputs/s5_pivot_translation -type f -name "*.json" 2>/dev/null | head -10
