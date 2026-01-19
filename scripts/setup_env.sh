#!/bin/bash
# =============================================================================
# setup_env.sh - Seraph 서버에서 conda 환경 생성
# =============================================================================
# 사용법: bash scripts/setup_env.sh
# =============================================================================

set -e

echo "=============================================="
echo "[INFO] NAMS Experiments - Conda 환경 설정"
echo "[INFO] start=$(date)"
echo "=============================================="

MY_ID=$(whoami)
PROJECT_ROOT="/data/${MY_ID}/projects/nams_experiments"
ENV_NAME="nams"

echo "[INFO] user=$MY_ID"
echo "[INFO] project_root=$PROJECT_ROOT"
echo "[INFO] env_name=$ENV_NAME"

# conda 확인
echo ""
echo "[STEP 1] Conda 확인..."
if ! command -v conda &> /dev/null; then
    echo "[ERROR] conda를 찾을 수 없습니다."
    echo "[INFO] module load anaconda 또는 module load miniconda를 시도하세요."
    echo "[INFO] 사용 가능한 모듈: module avail 2>&1 | grep -i conda"
    exit 1
fi

echo "[OK] conda=$(which conda)"
echo "[OK] conda version=$(conda --version)"

# 기존 환경 확인
echo ""
echo "[STEP 2] 기존 환경 확인..."
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "[WARN] 환경 '$ENV_NAME'이 이미 존재합니다."
    read -p "삭제하고 새로 생성하시겠습니까? (y/N): " confirm
    if [[ "$confirm" == "y" || "$confirm" == "Y" ]]; then
        echo "[INFO] 기존 환경 삭제 중..."
        conda env remove -n "$ENV_NAME" -y
    else
        echo "[INFO] 기존 환경을 유지합니다."
        echo "[INFO] 활성화: conda activate $ENV_NAME"
        exit 0
    fi
fi

# 환경 생성
echo ""
echo "[STEP 3] Conda 환경 생성 (Python 3.10)..."
conda create -n "$ENV_NAME" python=3.10 -y

echo "[OK] 환경 생성 완료"

# 패키지 설치
echo ""
echo "[STEP 4] 패키지 설치..."
echo "[INFO] conda activate $ENV_NAME"

# conda run을 사용하여 패키지 설치
conda run -n "$ENV_NAME" pip install --upgrade pip

echo "[INFO] PyTorch 설치 (CUDA 11.8)..."
conda run -n "$ENV_NAME" pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo "[INFO] Transformers 및 관련 패키지 설치..."
conda run -n "$ENV_NAME" pip install \
    transformers>=4.36.0 \
    datasets>=2.14.0 \
    accelerate>=0.25.0 \
    peft>=0.7.0 \
    bitsandbytes>=0.41.0 \
    sentencepiece \
    protobuf

echo "[INFO] 평가 및 유틸리티 패키지 설치..."
conda run -n "$ENV_NAME" pip install \
    rouge-score \
    bert-score \
    sacrebleu \
    nltk \
    konlpy \
    scikit-learn \
    pandas \
    numpy \
    tqdm \
    pyyaml \
    python-dotenv

echo "[INFO] 추가 도구 설치..."
conda run -n "$ENV_NAME" pip install \
    wandb \
    tensorboard \
    jupyter \
    ipykernel

# requirements.txt 생성
echo ""
echo "[STEP 5] requirements.txt 생성..."
cat > "$PROJECT_ROOT/requirements.txt" << 'EOF'
# Core ML
torch>=2.0.0
transformers>=4.36.0
datasets>=2.14.0
accelerate>=0.25.0
peft>=0.7.0
bitsandbytes>=0.41.0

# Tokenization
sentencepiece
protobuf

# Evaluation
rouge-score
bert-score
sacrebleu
nltk

# Korean NLP
konlpy

# Data processing
pandas
numpy
scikit-learn
tqdm

# Config
pyyaml
python-dotenv

# Logging & Tracking
wandb
tensorboard

# Development
jupyter
ipykernel
EOF

echo "[OK] requirements.txt 생성 완료"

# 환경 확인
echo ""
echo "[STEP 6] 설치 확인..."
conda run -n "$ENV_NAME" python -c "
import sys
print(f'[OK] Python: {sys.version}')

import torch
print(f'[OK] PyTorch: {torch.__version__}')
print(f'[OK] CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'[OK] CUDA version: {torch.version.cuda}')
    print(f'[OK] Device: {torch.cuda.get_device_name(0)}')

import transformers
print(f'[OK] Transformers: {transformers.__version__}')

import datasets
print(f'[OK] Datasets: {datasets.__version__}')

print('[OK] 모든 핵심 패키지 설치 완료!')
"

echo ""
echo "=============================================="
echo "[INFO] 환경 설정 완료!"
echo "[INFO] end=$(date)"
echo "=============================================="
echo ""
echo "사용법:"
echo "  conda activate $ENV_NAME"
echo "  source scripts/env_vars.sh"
echo ""
