#!/bin/bash
# =============================================================================
# init_server.sh - Seraph 서버에서 프로젝트 초기화
# =============================================================================
# 사용법: bash scripts/init_server.sh
# =============================================================================

set -e

echo "=============================================="
echo "[INFO] NAMS Experiments - 서버 초기화 스크립트"
echo "[INFO] start=$(date)"
echo "=============================================="

# 사용자 ID 자동 감지
MY_ID=$(whoami)
PROJECT_ROOT="/data/${MY_ID}/projects/nams_experiments"

echo "[INFO] user=$MY_ID"
echo "[INFO] project_root=$PROJECT_ROOT"

# 프로젝트 디렉토리 생성
echo ""
echo "[STEP 1] 프로젝트 디렉토리 구조 생성..."
mkdir -p "$PROJECT_ROOT"/{raw,data/{interim,processed},src/{preprocess,train,infer,eval,scenarios,utils},configs,scripts,slurm,logs,outputs/{preds,metrics,reports,artifacts}}

echo "[OK] 디렉토리 구조:"
tree -L 2 "$PROJECT_ROOT" 2>/dev/null || find "$PROJECT_ROOT" -maxdepth 2 -type d | head -30

# HuggingFace 캐시 디렉토리 설정
echo ""
echo "[STEP 2] HuggingFace 캐시 디렉토리 설정..."
HF_CACHE_DIR="/data/${MY_ID}/.cache/huggingface"
mkdir -p "$HF_CACHE_DIR"/{transformers,datasets,hub}

echo "[OK] HF_HOME=$HF_CACHE_DIR"
echo "[OK] 캐시 디렉토리 생성 완료"

# 환경 변수 설정 파일 생성
echo ""
echo "[STEP 3] 환경 변수 설정 파일 생성..."
cat > "$PROJECT_ROOT/scripts/env_vars.sh" << EOF
#!/bin/bash
# 환경 변수 설정 - source scripts/env_vars.sh 로 로드
export PROJECT_ROOT="/data/${MY_ID}/projects/nams_experiments"
export HF_HOME="/data/${MY_ID}/.cache/huggingface"
export TRANSFORMERS_CACHE="\$HF_HOME/transformers"
export HF_DATASETS_CACHE="\$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="\$HF_HOME/hub"

# PyTorch 설정
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export TOKENIZERS_PARALLELISM=false

# 로그 설정
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=0

echo "[ENV] PROJECT_ROOT=\$PROJECT_ROOT"
echo "[ENV] HF_HOME=\$HF_HOME"
echo "[ENV] TRANSFORMERS_CACHE=\$TRANSFORMERS_CACHE"
EOF

chmod +x "$PROJECT_ROOT/scripts/env_vars.sh"
echo "[OK] scripts/env_vars.sh 생성 완료"

# 현재 서버 상태 확인
echo ""
echo "[STEP 4] 서버 환경 확인..."
echo "[INFO] hostname=$(hostname)"
echo "[INFO] pwd=$(pwd)"
echo "[INFO] home=$HOME"
echo "[INFO] data_dir=/data/${MY_ID}"

# 디스크 사용량 확인
echo ""
echo "[INFO] 디스크 사용량:"
df -h /data 2>/dev/null | head -5 || df -h . | head -5

# Slurm 파티션 확인
echo ""
echo "[STEP 5] Slurm 파티션 확인..."
if command -v sinfo &> /dev/null; then
    echo "[INFO] 사용 가능한 파티션:"
    sinfo --format="%P %a %l %D %c %m" | head -20
else
    echo "[WARN] sinfo 명령어를 찾을 수 없습니다. Slurm이 설치되어 있는지 확인하세요."
fi

# conda/python 확인
echo ""
echo "[STEP 6] Python 환경 확인..."
echo "[INFO] python=$(which python 2>/dev/null || echo 'not found')"
echo "[INFO] conda=$(which conda 2>/dev/null || echo 'not found')"

if command -v python &> /dev/null; then
    echo "[INFO] python version=$(python --version 2>&1)"
fi

echo ""
echo "=============================================="
echo "[INFO] 초기화 완료!"
echo "[INFO] end=$(date)"
echo "=============================================="
echo ""
echo "다음 단계:"
echo "  1. conda 환경 생성: bash scripts/setup_env.sh"
echo "  2. 원본 데이터를 raw/에 복사"
echo "  3. 모델 프리페치: sbatch slurm/00_prefetch_models.sbatch"
echo "  4. 전처리 실행: sbatch slurm/01_preprocess.sbatch"
echo ""
