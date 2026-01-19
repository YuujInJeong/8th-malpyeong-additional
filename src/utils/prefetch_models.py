"""
모델 사전 다운로드 유틸리티
서버에서 HuggingFace 모델을 미리 다운로드하여 캐시에 저장

사용법:
    python -m src.utils.prefetch_models --models phi-2 llama-7b
    python -m src.utils.prefetch_models --all
"""

import os
import sys
import argparse
from datetime import datetime
from typing import List, Dict

# 프로젝트 루트 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.logger import print_env_info, print_step, print_step_done, print_error, print_end, TimingContext


# 지원하는 모델 목록
MODEL_REGISTRY: Dict[str, Dict] = {
    # 소형 모델 (테스트용)
    "phi-2": {
        "model_id": "microsoft/phi-2",
        "description": "Microsoft Phi-2 (2.7B)",
        "size_gb": 5.5,
    },
    "phi-3-mini": {
        "model_id": "microsoft/Phi-3-mini-4k-instruct",
        "description": "Microsoft Phi-3 Mini (3.8B)",
        "size_gb": 7.6,
    },

    # 중형 모델
    "mistral-7b": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.2",
        "description": "Mistral 7B Instruct v0.2",
        "size_gb": 14.5,
    },
    "llama-7b": {
        "model_id": "meta-llama/Llama-2-7b-chat-hf",
        "description": "Llama 2 7B Chat",
        "size_gb": 13.5,
        "requires_auth": True,
    },

    # 한국어 모델
    "kullm": {
        "model_id": "nlpai-lab/kullm-polyglot-12.8b-v2",
        "description": "KULLM Polyglot 12.8B v2",
        "size_gb": 25.0,
    },
    "kogpt": {
        "model_id": "kakaobrain/kogpt",
        "description": "KakaoBrain KoGPT",
        "size_gb": 12.0,
    },
    "polyglot-ko": {
        "model_id": "EleutherAI/polyglot-ko-5.8b",
        "description": "Polyglot-Ko 5.8B",
        "size_gb": 11.6,
    },

    # Long-context 모델
    "longchat-7b": {
        "model_id": "lmsys/longchat-7b-16k",
        "description": "LongChat 7B 16K",
        "size_gb": 13.5,
    },
    "yarn-mistral-7b": {
        "model_id": "NousResearch/Yarn-Mistral-7b-128k",
        "description": "Yarn Mistral 7B 128K",
        "size_gb": 14.5,
    },

    # 요약 특화 모델
    "bart-ko": {
        "model_id": "gogamza/kobart-summarization",
        "description": "KoBART Summarization",
        "size_gb": 0.5,
    },
    "t5-ko": {
        "model_id": "paust/pko-t5-base",
        "description": "PKO-T5 Base",
        "size_gb": 0.9,
    },

    # 번역 모델 (피벗 요약용)
    "nllb": {
        "model_id": "facebook/nllb-200-distilled-600M",
        "description": "NLLB-200 Distilled 600M",
        "size_gb": 2.4,
    },
}


def download_model(model_key: str, force: bool = False) -> bool:
    """단일 모델 다운로드"""
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel

    if model_key not in MODEL_REGISTRY:
        print_error(f"알 수 없는 모델: {model_key}")
        print(f"[INFO] 사용 가능한 모델: {', '.join(MODEL_REGISTRY.keys())}")
        return False

    model_info = MODEL_REGISTRY[model_key]
    model_id = model_info["model_id"]
    description = model_info["description"]
    size_gb = model_info["size_gb"]
    requires_auth = model_info.get("requires_auth", False)

    print_step(f"모델 다운로드: {model_key}")
    print(f"[INFO] model_id={model_id}")
    print(f"[INFO] description={description}")
    print(f"[INFO] estimated_size={size_gb}GB")
    print(f"[INFO] requires_auth={requires_auth}")

    if requires_auth:
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            print_error(f"모델 {model_key}는 HuggingFace 인증이 필요합니다.")
            print("[INFO] HF_TOKEN 환경변수를 설정하거나 huggingface-cli login을 실행하세요.")
            return False

    try:
        with TimingContext(f"Tokenizer 다운로드: {model_key}"):
            print(f"[INFO] 토크나이저 다운로드 시작...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True,
                token=os.environ.get("HF_TOKEN") if requires_auth else None,
            )
            print(f"[OK] 토크나이저 다운로드 완료: vocab_size={tokenizer.vocab_size}")

        with TimingContext(f"Model 다운로드: {model_key}"):
            print(f"[INFO] 모델 다운로드 시작 (약 {size_gb}GB)...")
            print(f"[INFO] 다운로드 진행 상황은 transformers 로그를 확인하세요.")

            # 모델 종류에 따라 다른 클래스 사용
            if "bart" in model_key.lower() or "t5" in model_key.lower():
                from transformers import AutoModelForSeq2SeqLM
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_id,
                    trust_remote_code=True,
                    token=os.environ.get("HF_TOKEN") if requires_auth else None,
                )
            elif "nllb" in model_key.lower():
                from transformers import AutoModelForSeq2SeqLM
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_id,
                    token=os.environ.get("HF_TOKEN") if requires_auth else None,
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    trust_remote_code=True,
                    token=os.environ.get("HF_TOKEN") if requires_auth else None,
                    torch_dtype="auto",
                    low_cpu_mem_usage=True,
                )

            # 파라미터 수 계산
            param_count = sum(p.numel() for p in model.parameters())
            print(f"[OK] 모델 다운로드 완료: params={param_count/1e9:.2f}B")

        print_step_done(f"모델 다운로드: {model_key}", {
            "model_id": model_id,
            "params_b": f"{param_count/1e9:.2f}",
            "vocab_size": tokenizer.vocab_size,
        })
        return True

    except Exception as e:
        print_error(f"모델 다운로드 실패: {model_key}", e)
        return False


def list_models():
    """사용 가능한 모델 목록 출력"""
    print("\n[INFO] === 사용 가능한 모델 목록 ===")
    print(f"{'키':<20} {'모델 ID':<45} {'크기':<10} {'설명'}")
    print("-" * 100)
    for key, info in MODEL_REGISTRY.items():
        auth_mark = " (auth)" if info.get("requires_auth") else ""
        print(f"{key:<20} {info['model_id']:<45} {info['size_gb']:<10.1f}GB {info['description']}{auth_mark}")
    print()


def main():
    parser = argparse.ArgumentParser(description="HuggingFace 모델 사전 다운로드")
    parser.add_argument("--models", nargs="+", help="다운로드할 모델 키 목록")
    parser.add_argument("--all", action="store_true", help="모든 모델 다운로드")
    parser.add_argument("--list", action="store_true", help="사용 가능한 모델 목록 출력")
    parser.add_argument("--category", choices=["small", "medium", "korean", "longcontext", "summarization", "translation"],
                       help="카테고리별 모델 다운로드")
    parser.add_argument("--force", action="store_true", help="캐시 무시하고 재다운로드")

    args = parser.parse_args()

    # 환경 정보 출력
    print_env_info()

    # 목록 출력
    if args.list:
        list_models()
        return

    # 카테고리별 모델 선택
    category_models = {
        "small": ["phi-2", "phi-3-mini", "bart-ko", "t5-ko"],
        "medium": ["mistral-7b", "llama-7b"],
        "korean": ["kullm", "kogpt", "polyglot-ko"],
        "longcontext": ["longchat-7b", "yarn-mistral-7b"],
        "summarization": ["bart-ko", "t5-ko"],
        "translation": ["nllb"],
    }

    # 다운로드할 모델 결정
    models_to_download: List[str] = []

    if args.all:
        models_to_download = list(MODEL_REGISTRY.keys())
    elif args.category:
        models_to_download = category_models.get(args.category, [])
    elif args.models:
        models_to_download = args.models
    else:
        print("[ERROR] --models, --all, 또는 --category 중 하나를 지정하세요.")
        print("[INFO] 사용 가능한 모델 목록을 보려면 --list 옵션을 사용하세요.")
        list_models()
        sys.exit(1)

    # 다운로드 시작
    print(f"\n[INFO] 다운로드할 모델 수: {len(models_to_download)}")
    print(f"[INFO] 모델 목록: {', '.join(models_to_download)}")

    total_size = sum(MODEL_REGISTRY.get(m, {}).get("size_gb", 0) for m in models_to_download if m in MODEL_REGISTRY)
    print(f"[INFO] 예상 총 용량: {total_size:.1f}GB")

    results = {"success": [], "failed": []}

    for i, model_key in enumerate(models_to_download, 1):
        print(f"\n{'='*60}")
        print(f"[INFO] 진행: {i}/{len(models_to_download)}")

        if download_model(model_key, args.force):
            results["success"].append(model_key)
        else:
            results["failed"].append(model_key)

    # 결과 요약
    print("\n" + "=" * 60)
    print("[INFO] === 다운로드 결과 요약 ===")
    print(f"[INFO] 성공: {len(results['success'])}/{len(models_to_download)}")
    if results["success"]:
        print(f"[INFO] 성공 목록: {', '.join(results['success'])}")
    if results["failed"]:
        print(f"[WARN] 실패 목록: {', '.join(results['failed'])}")

    print_end()

    # 실패가 있으면 종료 코드 1
    sys.exit(1 if results["failed"] else 0)


if __name__ == "__main__":
    main()
