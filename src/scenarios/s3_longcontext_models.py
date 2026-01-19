"""
시나리오 3: Long-context 모델 비교

목표:
- 긴 회의록에서 long-context 모델의 성능 평가
- 기존 모델과 비교 (truncation vs full context)
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.scenarios.scenario_base import BaseScenario, ScenarioConfig
from src.preprocess.data_loader import load_processed_data, create_prompt_input, filter_by_length
from src.infer.summarizer import get_summarizer, CausalLMSummarizer, LongContextSummarizer
from src.eval.metrics import evaluate_summaries
from src.utils.logger import print_step, print_stats, print_progress, TimingContext


# 비교 모델 목록
MODELS_TO_COMPARE = {
    "baseline_truncate": {
        "type": "seq2seq",
        "name": "gogamza/kobart-summarization",
        "max_input": 1024,
        "description": "KoBART (truncated)",
    },
    "phi2": {
        "type": "causal",
        "name": "microsoft/phi-2",
        "max_input": 2048,
        "description": "Phi-2 2.7B",
    },
    "longchat": {
        "type": "longcontext",
        "name": "lmsys/longchat-7b-16k",
        "max_input": 16384,
        "description": "LongChat 7B 16K",
    },
    "yarn_mistral": {
        "type": "longcontext",
        "name": "NousResearch/Yarn-Mistral-7b-128k",
        "max_input": 32768,
        "description": "Yarn Mistral 7B 128K",
    },
}


class LongContextComparisonScenario(BaseScenario):
    """Long-context 모델 비교 실험"""

    def __init__(
        self,
        config: ScenarioConfig,
        models: List[str] = None,
        min_doc_length: int = 5000,
    ):
        super().__init__(config)
        self.model_keys = models or ["baseline_truncate", "phi2"]
        self.min_doc_length = min_doc_length
        self.data = None
        self.summarizers = {}

    def setup(self):
        """데이터 및 모델 로드"""
        project_root = os.environ.get("PROJECT_ROOT", ".")
        data_dir = f"{project_root}/data/processed"

        # 데이터 로드
        data = load_processed_data(data_dir, self.config.data_version)

        # 긴 문서만 필터링
        self.data = filter_by_length(data, min_length=self.min_doc_length)
        print(f"[INFO] 긴 문서 필터링: {len(data)} -> {len(self.data)}")

        if self.config.max_samples:
            self.data = self.data[:self.config.max_samples]

        # 모델 로드
        for model_key in self.model_keys:
            if model_key not in MODELS_TO_COMPARE:
                print(f"[WARN] 알 수 없는 모델: {model_key}")
                continue

            model_config = MODELS_TO_COMPARE[model_key]
            print_step(f"모델 로드: {model_key}")

            # seq2seq는 load_in_4bit 미지원, causal/longcontext만 지원
            kwargs = {"max_input_length": model_config["max_input"]}
            if model_config["type"] in ["causal", "longcontext"]:
                # 7B 모델은 4bit quantization으로 메모리 절약
                if "7b" in model_config["name"].lower():
                    kwargs["load_in_4bit"] = True

            summarizer = get_summarizer(
                model_config["type"],
                model_config["name"],
                **kwargs,
            )
            summarizer.load_model()
            self.summarizers[model_key] = summarizer

    def run_experiment(self) -> Dict[str, Any]:
        """각 모델별 요약 생성"""
        results = {}

        for model_key, summarizer in self.summarizers.items():
            model_config = MODELS_TO_COMPARE[model_key]
            print_step(f"모델 {model_key} 요약 생성")
            print(f"[INFO] max_input: {model_config['max_input']}")

            model_results = {
                "predictions": [],
                "references": [],
                "inputs": [],
                "metadata": [],
            }

            with TimingContext(f"{model_key} 요약"):
                for i, doc in enumerate(self.data):
                    print_progress(i + 1, len(self.data), f"{model_key} 처리")

                    input_text = create_prompt_input(doc, include_tags=True)
                    reference = doc.get("summary", doc.get("reference", ""))

                    # 실제 입력 길이 (truncation 전)
                    original_length = len(input_text)

                    try:
                        prediction = summarizer.summarize(input_text)
                    except Exception as e:
                        print(f"[WARN] 요약 실패: {e}")
                        prediction = ""

                    model_results["predictions"].append(prediction)
                    model_results["references"].append(reference)
                    model_results["inputs"].append(input_text)
                    model_results["metadata"].append({
                        "doc_id": doc.get("id", str(i)),
                        "original_length": original_length,
                        "max_input": model_config["max_input"],
                        "truncated": original_length > model_config["max_input"],
                    })

            results[model_key] = model_results

            # 중간 저장
            model_file = self.output_dir / f"predictions_{model_key}.json"
            with open(model_file, "w", encoding="utf-8") as f:
                json.dump([
                    {"prediction": p, "reference": r, **m}
                    for p, r, m in zip(
                        model_results["predictions"],
                        model_results["references"],
                        model_results["metadata"],
                    )
                ], f, ensure_ascii=False, indent=2)

        return results

    def evaluate(self, results: Dict) -> Dict[str, Any]:
        """모델별 평가 및 비교"""
        metrics = {"models": {}}

        for model_key, model_results in results.items():
            print_step(f"모델 {model_key} 평가")

            eval_result = evaluate_summaries(
                model_results["predictions"],
                model_results["references"],
                model_results["inputs"],
                compute_all=True,
            )

            # truncation 영향 분석
            truncated = [m for m in model_results["metadata"] if m.get("truncated")]
            not_truncated = [m for m in model_results["metadata"] if not m.get("truncated")]

            metrics["models"][model_key] = {
                **eval_result.to_dict(),
                "truncation_rate": len(truncated) / len(model_results["metadata"]) if model_results["metadata"] else 0,
                "avg_input_length": sum(m["original_length"] for m in model_results["metadata"]) / len(model_results["metadata"]) if model_results["metadata"] else 0,
            }

            print_stats(metrics["models"][model_key], f"{model_key} 결과")

        # 모델 순위
        metrics["ranking"] = self._rank_models(metrics["models"])

        return metrics

    def _rank_models(self, models: Dict) -> Dict[str, List]:
        """모델 순위 계산"""
        ranking = {}

        for metric in ["rouge1", "rouge2", "rougeL", "bert_score_f1"]:
            scores = {k: v.get(metric, 0) for k, v in models.items()}
            sorted_models = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            ranking[metric] = [m for m, _ in sorted_models]

        return ranking


def main():
    import argparse

    parser = argparse.ArgumentParser(description="시나리오 3: Long-context 모델 비교")
    parser.add_argument("--data-version", "-v", default="v2", help="전처리 버전")
    parser.add_argument("--max-samples", "-n", type=int, help="최대 샘플 수")
    parser.add_argument("--models", nargs="+", default=["baseline_truncate", "phi2"],
                       help="비교할 모델 키")
    parser.add_argument("--min-length", type=int, default=5000, help="최소 문서 길이")
    parser.add_argument("--output-dir", "-o", default="outputs", help="출력 디렉토리")

    args = parser.parse_args()

    config = ScenarioConfig(
        scenario_name="s3_longcontext_models",
        description="Long-context 모델 비교 실험",
        data_version=args.data_version,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )

    scenario = LongContextComparisonScenario(
        config,
        models=args.models,
        min_doc_length=args.min_length,
    )

    result = scenario.run()

    print(f"\n[INFO] 실험 완료: {result.status}")


if __name__ == "__main__":
    main()
