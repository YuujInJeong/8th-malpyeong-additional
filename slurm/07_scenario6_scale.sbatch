#!/bin/bash
#SBATCH --job-name=s6_scale
#SBATCH --output=logs/slurm-%j_s6_scale.out
#SBATCH --error=logs/slurm-%j_s6_scale.err
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=40G
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4

# =============================================================================
# 시나리오 6: 모델 규모 비교
# =============================================================================

set -e

# ===== 필수 로그 출력 =====
echo "=============================================="
echo "[INFO] === SCENARIO 6: MODEL SCALE COMPARISON ==="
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
echo "[INFO] === RUNNING SCENARIO 6 ==="
echo "[INFO] 비교 규모: small (KoBART), mid_phi2 (Phi-2)"
echo "[INFO] (large_mistral 추가하려면 --scales 옵션 수정)"

cd "$PROJECT_ROOT"

python -m src.scenarios.s6_model_scale \
    --data-version v2 \
    --max-samples ${MAX_SAMPLES:-100} \
    --scales small mid_phi2 \
    --output-dir outputs

# ===== 완료 =====
echo ""
echo "=============================================="
echo "[INFO] === SCENARIO 6 COMPLETE ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] end=$(date)"
echo "=============================================="

echo ""
echo "[INFO] 생성된 결과 파일:"
find outputs/s6_model_scale -type f -name "*.json" 2>/dev/null | head -10
