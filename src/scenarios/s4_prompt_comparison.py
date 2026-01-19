"""
시나리오 4: 프롬프트 LLM 비교 (로컬 모델)

목표:
- 다양한 프롬프트 전략 비교
- 로컬에서 실행 가능한 LLM 모델 비교
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.scenarios.scenario_base import BaseScenario, ScenarioConfig
from src.preprocess.data_loader import load_processed_data, create_prompt_input
from src.infer.summarizer import CausalLMSummarizer
from src.eval.metrics import evaluate_summaries
from src.utils.logger import print_step, print_stats, print_progress, TimingContext


# 프롬프트 템플릿
PROMPT_TEMPLATES = {
    "simple": """다음 국회 회의록을 요약하세요.

회의록:
{text}

요약:""",

    "structured": """당신은 국회 회의록 요약 전문가입니다.

다음 회의록을 읽고 아래 형식으로 요약해주세요:
1. 주요 안건
2. 핵심 논의 내용
3. 결정 사항

회의록:
{text}

요약:""",

    "extractive_guide": """다음 국회 회의록에서 가장 중요한 정보를 추출하여 요약하세요.

[DECISION] 태그가 있는 부분은 결정사항입니다.
[KEY] 태그가 있는 부분은 핵심 키워드가 포함된 발언입니다.
[IMP] 태그가 있는 부분은 중요한 발언입니다.

회의록:
{text}

요약 (300자 이내):""",

    "few_shot": """국회 회의록 요약 예시:

예시 1:
회의록: "위원장: 제1호 안건을 상정합니다. 홍길동 위원: 이 법안은... 위원장: 가결되었습니다."
요약: 제1호 안건이 상정되어 홍길동 위원의 발언 후 가결됨.

예시 2:
회의록: "김영수 의원: 예산안에 대해 질의합니다... 장관: 답변드리겠습니다..."
요약: 김영수 의원이 예산안 관련 질의를 하고 장관이 답변함.

이제 다음 회의록을 요약하세요:

회의록:
{text}

요약:""",
}

# 비교 모델
MODELS_TO_COMPARE = {
    "phi2": {
        "name": "microsoft/phi-2",
        "max_input": 2048,
        "max_new_tokens": 512,
    },
    "phi3_mini": {
        "name": "microsoft/Phi-3-mini-4k-instruct",
        "max_input": 4096,
        "max_new_tokens": 512,
    },
    "mistral_7b": {
        "name": "mistralai/Mistral-7B-Instruct-v0.2",
        "max_input": 4096,
        "max_new_tokens": 512,
        "load_4bit": True,
    },
}


class PromptComparisonScenario(BaseScenario):
    """프롬프트 및 LLM 비교 실험"""

    def __init__(
        self,
        config: ScenarioConfig,
        models: List[str] = None,
        prompts: List[str] = None,
    ):
        super().__init__(config)
        self.model_keys = models or ["phi2"]
        self.prompt_keys = prompts or ["simple", "structured"]
        self.data = None
        self.summarizers = {}

    def setup(self):
        """데이터 및 모델 로드"""
        project_root = os.environ.get("PROJECT_ROOT", ".")
        data_dir = f"{project_root}/data/processed"

        # 데이터 로드
        self.data = load_processed_data(data_dir, self.config.data_version)

        if self.config.max_samples:
            self.data = self.data[:self.config.max_samples]

        print(f"[INFO] 데이터 로드: {len(self.data)} 문서")

        # 모델 로드
        for model_key in self.model_keys:
            if model_key not in MODELS_TO_COMPARE:
                print(f"[WARN] 알 수 없는 모델: {model_key}")
                continue

            model_config = MODELS_TO_COMPARE[model_key]
            print_step(f"모델 로드: {model_key}")

            summarizer = CausalLMSummarizer(
                model_name=model_config["name"],
                max_input_length=model_config["max_input"],
                max_new_tokens=model_config["max_new_tokens"],
                load_in_4bit=model_config.get("load_4bit", False),
            )
            summarizer.load_model()
            self.summarizers[model_key] = summarizer

    def run_experiment(self) -> Dict[str, Any]:
        """모델 x 프롬프트 조합별 요약 생성"""
        results = {}

        for model_key, summarizer in self.summarizers.items():
            for prompt_key in self.prompt_keys:
                combo_key = f"{model_key}_{prompt_key}"
                print_step(f"조합 {combo_key} 요약 생성")

                prompt_template = PROMPT_TEMPLATES.get(prompt_key)
                if not prompt_template:
                    print(f"[WARN] 알 수 없는 프롬프트: {prompt_key}")
                    continue

                combo_results = {
                    "predictions": [],
                    "references": [],
                    "inputs": [],
                }

                with TimingContext(f"{combo_key} 요약"):
                    for i, doc in enumerate(self.data):
                        print_progress(i + 1, len(self.data), f"{combo_key}")

                        # 태그 포함 여부는 프롬프트에 따라 결정
                        include_tags = prompt_key in ["extractive_guide"]
                        input_text = create_prompt_input(doc, include_tags=include_tags)

                        reference = doc.get("summary", doc.get("reference", ""))

                        try:
                            prediction = summarizer.summarize(
                                input_text,
                                prompt_template=prompt_template,
                            )
                        except Exception as e:
                            print(f"[WARN] 요약 실패: {e}")
                            prediction = ""

                        combo_results["predictions"].append(prediction)
                        combo_results["references"].append(reference)
                        combo_results["inputs"].append(input_text)

                results[combo_key] = combo_results

                # 중간 저장
                combo_file = self.output_dir / f"predictions_{combo_key}.json"
                with open(combo_file, "w", encoding="utf-8") as f:
                    json.dump([
                        {"prediction": p, "reference": r}
                        for p, r in zip(combo_results["predictions"], combo_results["references"])
                    ], f, ensure_ascii=False, indent=2)

        return results

    def evaluate(self, results: Dict) -> Dict[str, Any]:
        """조합별 평가"""
        metrics = {"combinations": {}}

        for combo_key, combo_results in results.items():
            print_step(f"조합 {combo_key} 평가")

            eval_result = evaluate_summaries(
                combo_results["predictions"],
                combo_results["references"],
                combo_results["inputs"],
                compute_all=True,
            )

            metrics["combinations"][combo_key] = eval_result.to_dict()
            print_stats(eval_result.to_dict(), f"{combo_key} 결과")

        # 최고 조합 찾기
        metrics["best"] = self._find_best(metrics["combinations"])

        # 모델별/프롬프트별 평균
        metrics["by_model"] = self._aggregate_by_model(metrics["combinations"])
        metrics["by_prompt"] = self._aggregate_by_prompt(metrics["combinations"])

        return metrics

    def _find_best(self, combinations: Dict) -> Dict[str, str]:
        """각 메트릭별 최고 조합"""
        best = {}
        for metric in ["rouge1", "rouge2", "rougeL"]:
            scores = {k: v.get(metric, 0) for k, v in combinations.items()}
            best[metric] = max(scores, key=scores.get)
        return best

    def _aggregate_by_model(self, combinations: Dict) -> Dict[str, Dict]:
        """모델별 평균 성능"""
        model_scores = {}

        for combo_key, scores in combinations.items():
            model_key = combo_key.split("_")[0]
            if model_key not in model_scores:
                model_scores[model_key] = {"rouge1": [], "rouge2": [], "rougeL": []}

            for metric in ["rouge1", "rouge2", "rougeL"]:
                model_scores[model_key][metric].append(scores.get(metric, 0))

        return {
            model: {metric: sum(vals) / len(vals) for metric, vals in scores.items()}
            for model, scores in model_scores.items()
        }

    def _aggregate_by_prompt(self, combinations: Dict) -> Dict[str, Dict]:
        """프롬프트별 평균 성능"""
        prompt_scores = {}

        for combo_key, scores in combinations.items():
            prompt_key = "_".join(combo_key.split("_")[1:])
            if prompt_key not in prompt_scores:
                prompt_scores[prompt_key] = {"rouge1": [], "rouge2": [], "rougeL": []}

            for metric in ["rouge1", "rouge2", "rougeL"]:
                prompt_scores[prompt_key][metric].append(scores.get(metric, 0))

        return {
            prompt: {metric: sum(vals) / len(vals) for metric, vals in scores.items()}
            for prompt, scores in prompt_scores.items()
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="시나리오 4: 프롬프트/LLM 비교")
    parser.add_argument("--data-version", "-v", default="v2", help="전처리 버전")
    parser.add_argument("--max-samples", "-n", type=int, help="최대 샘플 수")
    parser.add_argument("--models", nargs="+", default=["phi2"], help="비교할 모델")
    parser.add_argument("--prompts", nargs="+", default=["simple", "structured"], help="비교할 프롬프트")
    parser.add_argument("--output-dir", "-o", default="outputs", help="출력 디렉토리")

    args = parser.parse_args()

    config = ScenarioConfig(
        scenario_name="s4_prompt_comparison",
        description="프롬프트 및 LLM 비교 실험",
        data_version=args.data_version,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )

    scenario = PromptComparisonScenario(
        config,
        models=args.models,
        prompts=args.prompts,
    )

    result = scenario.run()

    print(f"\n[INFO] 실험 완료: {result.status}")


if __name__ == "__main__":
    main()
