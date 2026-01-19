"""
시나리오 6: 모델 규모 비교 (small/mid/7B-LoRA)

목표:
- 모델 크기에 따른 성능 변화 분석
- LoRA 파인튜닝 효과 검증
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.scenarios.scenario_base import BaseScenario, ScenarioConfig
from src.preprocess.data_loader import load_processed_data, create_prompt_input
from src.eval.metrics import evaluate_summaries
from src.utils.logger import print_step, print_stats, print_progress, TimingContext


# 모델 규모별 설정
MODEL_SCALES = {
    "small": {
        "name": "gogamza/kobart-summarization",
        "type": "seq2seq",
        "params": "124M",
        "description": "KoBART (Small)",
    },
    "small_t5": {
        "name": "paust/pko-t5-base",
        "type": "seq2seq",
        "params": "250M",
        "description": "PKO-T5 Base",
    },
    "mid_phi2": {
        "name": "microsoft/phi-2",
        "type": "causal",
        "params": "2.7B",
        "description": "Phi-2 (Medium)",
        "load_4bit": False,
    },
    "mid_phi3": {
        "name": "microsoft/Phi-3-mini-4k-instruct",
        "type": "causal",
        "params": "3.8B",
        "description": "Phi-3 Mini (Medium)",
        "load_4bit": False,
    },
    "large_mistral": {
        "name": "mistralai/Mistral-7B-Instruct-v0.2",
        "type": "causal",
        "params": "7B",
        "description": "Mistral 7B (Large)",
        "load_4bit": True,
    },
    "large_llama": {
        "name": "meta-llama/Llama-2-7b-chat-hf",
        "type": "causal",
        "params": "7B",
        "description": "Llama-2 7B (Large)",
        "load_4bit": True,
        "requires_auth": True,
    },
}


class ModelScaleScenario(BaseScenario):
    """모델 규모별 비교 실험"""

    def __init__(
        self,
        config: ScenarioConfig,
        scales: List[str] = None,
    ):
        super().__init__(config)
        self.scale_keys = scales or ["small", "mid_phi2"]
        self.data = None
        self.summarizers = {}

    def setup(self):
        """데이터 및 모델 로드"""
        from src.infer.summarizer import get_summarizer, Seq2SeqSummarizer, CausalLMSummarizer

        project_root = os.environ.get("PROJECT_ROOT", ".")
        data_dir = f"{project_root}/data/processed"

        # 데이터 로드
        self.data = load_processed_data(data_dir, self.config.data_version)

        if self.config.max_samples:
            self.data = self.data[:self.config.max_samples]

        print(f"[INFO] 데이터 로드: {len(self.data)} 문서")

        # 각 규모별 모델 로드
        for scale_key in self.scale_keys:
            if scale_key not in MODEL_SCALES:
                print(f"[WARN] 알 수 없는 규모: {scale_key}")
                continue

            model_config = MODEL_SCALES[scale_key]

            # 인증 필요 모델 체크
            if model_config.get("requires_auth"):
                if not os.environ.get("HF_TOKEN"):
                    print(f"[WARN] {scale_key}: HF_TOKEN 필요, 스킵")
                    continue

            print_step(f"모델 로드: {scale_key} ({model_config['params']})")

            try:
                if model_config["type"] == "seq2seq":
                    summarizer = Seq2SeqSummarizer(model_config["name"])
                else:
                    summarizer = CausalLMSummarizer(
                        model_config["name"],
                        load_in_4bit=model_config.get("load_4bit", False),
                    )

                summarizer.load_model()
                self.summarizers[scale_key] = summarizer

            except Exception as e:
                print(f"[ERROR] {scale_key} 로드 실패: {e}")

    def run_experiment(self) -> Dict[str, Any]:
        """각 규모별 요약 생성"""
        results = {}

        for scale_key, summarizer in self.summarizers.items():
            model_config = MODEL_SCALES[scale_key]
            print_step(f"규모 {scale_key} ({model_config['params']}) 요약 생성")

            scale_results = {
                "predictions": [],
                "references": [],
                "inputs": [],
                "inference_times": [],
            }

            with TimingContext(f"{scale_key} 전체 요약"):
                for i, doc in enumerate(self.data):
                    print_progress(i + 1, len(self.data), f"{scale_key}")

                    input_text = create_prompt_input(doc, include_tags=True)
                    reference = doc.get("summary", doc.get("reference", ""))

                    import time
                    start = time.time()

                    try:
                        prediction = summarizer.summarize(input_text)
                    except Exception as e:
                        print(f"[WARN] 요약 실패: {e}")
                        prediction = ""

                    elapsed = time.time() - start

                    scale_results["predictions"].append(prediction)
                    scale_results["references"].append(reference)
                    scale_results["inputs"].append(input_text)
                    scale_results["inference_times"].append(elapsed)

            results[scale_key] = scale_results

            # 중간 저장
            scale_file = self.output_dir / f"predictions_{scale_key}.json"
            with open(scale_file, "w", encoding="utf-8") as f:
                json.dump([
                    {"prediction": p, "reference": r, "time": t}
                    for p, r, t in zip(
                        scale_results["predictions"],
                        scale_results["references"],
                        scale_results["inference_times"],
                    )
                ], f, ensure_ascii=False, indent=2)

        return results

    def evaluate(self, results: Dict) -> Dict[str, Any]:
        """규모별 평가 및 비교"""
        metrics = {"scales": {}}

        for scale_key, scale_results in results.items():
            model_config = MODEL_SCALES[scale_key]
            print_step(f"규모 {scale_key} 평가")

            eval_result = evaluate_summaries(
                scale_results["predictions"],
                scale_results["references"],
                scale_results["inputs"],
                compute_all=True,
            )

            # 추론 시간 통계
            times = scale_results["inference_times"]
            avg_time = sum(times) / len(times) if times else 0
            total_time = sum(times)

            metrics["scales"][scale_key] = {
                **eval_result.to_dict(),
                "params": model_config["params"],
                "avg_inference_time": avg_time,
                "total_inference_time": total_time,
            }

            print_stats(metrics["scales"][scale_key], f"{scale_key} 결과")

        # 비용-성능 분석
        metrics["efficiency"] = self._analyze_efficiency(metrics["scales"])

        # 순위
        metrics["ranking"] = self._rank_scales(metrics["scales"])

        return metrics

    def _analyze_efficiency(self, scales: Dict) -> Dict[str, Any]:
        """비용-성능 효율성 분석"""
        efficiency = {}

        for scale_key, scores in scales.items():
            rouge_l = scores.get("rougeL", 0)
            avg_time = scores.get("avg_inference_time", 1)

            # 효율성 = 성능 / 시간
            efficiency[scale_key] = {
                "score_per_second": rouge_l / avg_time if avg_time > 0 else 0,
                "params": scores["params"],
            }

        # 최고 효율
        best_efficiency = max(efficiency.items(), key=lambda x: x[1]["score_per_second"])
        efficiency["best"] = best_efficiency[0]

        return efficiency

    def _rank_scales(self, scales: Dict) -> Dict[str, List]:
        """규모별 순위"""
        ranking = {}

        for metric in ["rouge1", "rouge2", "rougeL", "avg_inference_time"]:
            scores = {k: v.get(metric, 0) for k, v in scales.items()}

            # 시간은 낮을수록 좋음
            reverse = metric != "avg_inference_time"
            sorted_scales = sorted(scores.items(), key=lambda x: x[1], reverse=reverse)
            ranking[metric] = [s for s, _ in sorted_scales]

        return ranking


def main():
    import argparse

    parser = argparse.ArgumentParser(description="시나리오 6: 모델 규모 비교")
    parser.add_argument("--data-version", "-v", default="v2", help="전처리 버전")
    parser.add_argument("--max-samples", "-n", type=int, help="최대 샘플 수")
    parser.add_argument("--scales", nargs="+", default=["small", "mid_phi2"],
                       help="비교할 규모")
    parser.add_argument("--output-dir", "-o", default="outputs", help="출력 디렉토리")

    args = parser.parse_args()

    config = ScenarioConfig(
        scenario_name="s6_model_scale",
        description="모델 규모별 비교 실험",
        data_version=args.data_version,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )

    scenario = ModelScaleScenario(
        config,
        scales=args.scales,
    )

    result = scenario.run()

    print(f"\n[INFO] 실험 완료: {result.status}")


if __name__ == "__main__":
    main()
