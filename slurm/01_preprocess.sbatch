#!/bin/bash
#SBATCH --job-name=preprocess
#SBATCH --output=logs/slurm-%j_preprocess.out
#SBATCH --error=logs/slurm-%j_preprocess.err
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4

# =============================================================================
# 01_preprocess.sbatch - 전처리 파이프라인 실행
# =============================================================================
# 사용법: sbatch slurm/01_preprocess.sbatch
# 옵션:   sbatch slurm/01_preprocess.sbatch --export=VERSION=v1
# =============================================================================

set -e

# ===== 환경 정보 출력 (필수) =====
echo "=============================================="
echo "[INFO] === PREPROCESS JOB START ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] job_name=$SLURM_JOB_NAME"
echo "[INFO] partition=$SLURM_JOB_PARTITION"
echo "[INFO] host=$(hostname)"
echo "[INFO] pwd=$(pwd)"
echo "[INFO] python=$(which python)"
echo "[INFO] start=$(date)"
echo "=============================================="

# ===== 환경 변수 설정 =====
export PROJECT_ROOT="/data/guswns0429/repos/malpyeong_parliament"
export HF_HOME="/data/guswns0429/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export PYTHONUNBUFFERED=1

# 전처리 버전 (환경변수로 오버라이드 가능)
VERSION=${VERSION:-"all"}

echo ""
echo "[INFO] === CONFIGURATION ==="
echo "[INFO] PROJECT_ROOT=$PROJECT_ROOT"
echo "[INFO] VERSION=$VERSION"
echo "=============================================="

# ===== Conda 환경 활성화 =====
echo ""
echo "[INFO] === CONDA ACTIVATION ==="
source ~/.bashrc
conda activate nams || {
    echo "[ERROR] Conda 환경 'nams' 활성화 실패"
    exit 1
}
echo "[OK] Conda env activated"
echo "[OK] python=$(which python)"

# ===== 입출력 디렉토리 확인 =====
INPUT_DIR="$PROJECT_ROOT/raw"
OUTPUT_DIR="$PROJECT_ROOT/data/processed"

echo ""
echo "[INFO] === DIRECTORY CHECK ==="
echo "[INFO] INPUT_DIR=$INPUT_DIR"
echo "[INFO] OUTPUT_DIR=$OUTPUT_DIR"

if [ ! -d "$INPUT_DIR" ]; then
    echo "[ERROR] 입력 디렉토리가 없습니다: $INPUT_DIR"
    echo "[INFO] 원본 데이터를 raw/에 넣어주세요"
    exit 1
fi

# JSON 파일 수 확인
JSON_COUNT=$(find "$INPUT_DIR" -name "*.json" | wc -l)
echo "[INFO] JSON 파일 수: $JSON_COUNT"

if [ "$JSON_COUNT" -eq 0 ]; then
    echo "[ERROR] raw/ 디렉토리에 JSON 파일이 없습니다"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

# ===== 전처리 실행 =====
echo ""
echo "[INFO] === PREPROCESSING START ==="
echo "[INFO] version=$VERSION"

cd "$PROJECT_ROOT"

python -m src.preprocess.pipeline \
    --input "$INPUT_DIR" \
    --output "$OUTPUT_DIR" \
    --version "$VERSION"

# ===== 결과 확인 =====
echo ""
echo "[INFO] === OUTPUT CHECK ==="
echo "[INFO] 생성된 파일:"
find "$OUTPUT_DIR" -type f -name "*.json" | while read f; do
    echo "[INFO]   $f ($(du -h "$f" | cut -f1))"
done

# ===== 완료 =====
echo ""
echo "=============================================="
echo "[INFO] === PREPROCESS JOB COMPLETE ==="
echo "[INFO] job=$SLURM_JOB_ID"
echo "[INFO] end=$(date)"
echo "=============================================="
