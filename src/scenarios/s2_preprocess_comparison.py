"""
시나리오 2: 전처리 3종 비교

목표:
- v0 (raw), v1 (불용제거+결정문), v2 (안건분리+태깅) 비교
- 전처리가 요약 품질에 미치는 영향 분석
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.scenarios.scenario_base import BaseScenario, ScenarioConfig
from src.preprocess.data_loader import load_processed_data, create_prompt_input
from src.infer.summarizer import get_summarizer
from src.eval.metrics import evaluate_summaries
from src.utils.logger import print_step, print_stats, print_progress, TimingContext


class PreprocessComparisonScenario(BaseScenario):
    """전처리 버전별 비교 실험"""

    def __init__(
        self,
        config: ScenarioConfig,
        model_type: str = "seq2seq",
        model_name: str = "gogamza/kobart-summarization",
        versions: List[str] = None,
    ):
        super().__init__(config)
        self.model_type = model_type
        self.model_name = model_name
        self.versions = versions or ["v0", "v1", "v2"]
        self.data_by_version = {}
        self.summarizer = None

    def setup(self):
        """데이터 및 모델 로드"""
        project_root = os.environ.get("PROJECT_ROOT", ".")
        data_dir = f"{project_root}/data/processed"

        # 각 버전별 데이터 로드
        for version in self.versions:
            try:
                data = load_processed_data(data_dir, version)
                if self.config.max_samples:
                    data = data[:self.config.max_samples]
                self.data_by_version[version] = data
                print(f"[INFO] {version}: {len(data)} 문서 로드")
            except FileNotFoundError as e:
                print(f"[WARN] {version} 데이터 없음: {e}")

        if not self.data_by_version:
            raise ValueError("로드된 데이터가 없습니다")

        # 모델 로드
        self.summarizer = get_summarizer(self.model_type, self.model_name)
        self.summarizer.load_model()

    def run_experiment(self) -> Dict[str, Any]:
        """각 버전별 요약 생성"""
        results = {}

        for version, data in self.data_by_version.items():
            print_step(f"버전 {version} 요약 생성")

            version_results = {
                "predictions": [],
                "references": [],
                "inputs": [],
            }

            with TimingContext(f"{version} 요약"):
                for i, doc in enumerate(data):
                    print_progress(i + 1, len(data), f"{version} 처리")

                    # v0는 태그 미포함, v1/v2는 태그 포함
                    include_tags = version != "v0"
                    input_text = create_prompt_input(doc, include_tags=include_tags)

                    reference = doc.get("summary", doc.get("reference", ""))

                    try:
                        prediction = self.summarizer.summarize(input_text)
                    except Exception as e:
                        print(f"[WARN] 요약 실패: {e}")
                        prediction = ""

                    version_results["predictions"].append(prediction)
                    version_results["references"].append(reference)
                    version_results["inputs"].append(input_text)

            results[version] = version_results

            # 중간 저장
            version_file = self.output_dir / f"predictions_{version}.json"
            with open(version_file, "w", encoding="utf-8") as f:
                json.dump([
                    {"prediction": p, "reference": r}
                    for p, r in zip(version_results["predictions"], version_results["references"])
                ], f, ensure_ascii=False, indent=2)

        return results

    def evaluate(self, results: Dict) -> Dict[str, Any]:
        """각 버전별 평가 및 비교"""
        metrics = {"comparison": {}}

        for version, version_results in results.items():
            print_step(f"버전 {version} 평가")

            eval_result = evaluate_summaries(
                version_results["predictions"],
                version_results["references"],
                version_results["inputs"],
                compute_all=True,
            )

            metrics["comparison"][version] = eval_result.to_dict()

            print_stats(eval_result.to_dict(), f"{version} 결과")

        # 비교 분석
        metrics["ranking"] = self._compare_versions(metrics["comparison"])
        metrics["improvement"] = self._calculate_improvement(metrics["comparison"])

        return metrics

    def _compare_versions(self, comparison: Dict) -> Dict[str, str]:
        """버전별 순위 계산"""
        ranking = {}

        for metric in ["rouge1", "rouge2", "rougeL", "bert_score_f1"]:
            scores = {
                v: comparison[v].get(metric, 0)
                for v in comparison
            }
            sorted_versions = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            ranking[metric] = [v for v, _ in sorted_versions]

        return ranking

    def _calculate_improvement(self, comparison: Dict) -> Dict[str, Dict]:
        """v0 대비 개선율 계산"""
        if "v0" not in comparison:
            return {}

        improvement = {}
        baseline = comparison["v0"]

        for version in comparison:
            if version == "v0":
                continue

            improvement[version] = {}
            for metric in ["rouge1", "rouge2", "rougeL"]:
                base_score = baseline.get(metric, 0)
                new_score = comparison[version].get(metric, 0)

                if base_score > 0:
                    pct = ((new_score - base_score) / base_score) * 100
                    improvement[version][metric] = f"{pct:+.1f}%"
                else:
                    improvement[version][metric] = "N/A"

        return improvement


def main():
    import argparse

    parser = argparse.ArgumentParser(description="시나리오 2: 전처리 버전 비교")
    parser.add_argument("--max-samples", "-n", type=int, help="최대 샘플 수")
    parser.add_argument("--model-type", "-t", default="seq2seq", help="모델 타입")
    parser.add_argument("--model-name", "-m", default="gogamza/kobart-summarization", help="모델 이름")
    parser.add_argument("--versions", nargs="+", default=["v0", "v1", "v2"], help="비교할 버전")
    parser.add_argument("--output-dir", "-o", default="outputs", help="출력 디렉토리")

    args = parser.parse_args()

    config = ScenarioConfig(
        scenario_name="s2_preprocess_comparison",
        description="전처리 버전별 비교 실험",
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )

    scenario = PreprocessComparisonScenario(
        config,
        model_type=args.model_type,
        model_name=args.model_name,
        versions=args.versions,
    )

    result = scenario.run()

    print(f"\n[INFO] 실험 완료: {result.status}")


if __name__ == "__main__":
    main()
