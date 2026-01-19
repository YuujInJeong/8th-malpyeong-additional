#!/bin/bash
#SBATCH --job-name=s4_prompt
#SBATCH --output=logs/slurm-%j_s4_prompt.out
#SBATCH --error=logs/slurm-%j_s4_prompt.err
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=20G
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4

# =============================================================================
# 시나리오 4: 프롬프트 LLM 비교
# =============================================================================

set -e

# ===== 필수 로그 출력 =====
echo "=============================================="
echo "[INFO] === SCENARIO 4: PROMPT COMPARISON ==="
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
echo "[INFO] === RUNNING SCENARIO 4 ==="
echo "[INFO] 모델: phi2"
echo "[INFO] 프롬프트: simple, structured, extractive_guide"

cd "$PROJECT_ROOT"

python -m src.scenarios.s4_prompt_comparison \
    --data-version v2 \
    --max-samples ${MAX_SAMPLES:-100} \
    --models phi2 \
    --prompts simple structured extractive_guide \
    --output-dir outputs

# ===== 완료 =====
echo ""
echo "=============================================="
echo "[INFO] === SCENARIO 4 COMPLETE ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] end=$(date)"
echo "=============================================="

echo ""
echo "[INFO] 생성된 결과 파일:"
find outputs/s4_prompt_comparison -type f -name "*.json" 2>/dev/null | head -10
