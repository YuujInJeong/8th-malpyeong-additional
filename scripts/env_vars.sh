#!/bin/bash
# 환경 변수 설정 - 매 세션마다 source scripts/env_vars.sh 실행

export PROJECT_ROOT="/data/guswns0429/repos/malpyeong_parliament"
export HF_HOME="/data/guswns0429/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export PYTHONUNBUFFERED=1

# 캐시 디렉토리 생성
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE"

echo "[OK] 환경 변수 설정 완료"
echo "  PROJECT_ROOT=$PROJECT_ROOT"
echo "  HF_HOME=$HF_HOME"
