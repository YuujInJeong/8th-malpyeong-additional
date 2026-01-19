"""
시나리오 1: 베이스라인 실패유형 분석

목표:
- 기본 요약 모델의 성능 평가
- 실패 케이스 패턴 분석
- 개선 방향 도출
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.scenarios.scenario_base import BaseScenario, ScenarioConfig, ScenarioResult
from src.preprocess.data_loader import load_processed_data, create_prompt_input
from src.infer.summarizer import get_summarizer
from src.eval.metrics import evaluate_summaries, analyze_errors
from src.utils.logger import print_step, print_stats, print_progress, TimingContext


class BaselineAnalysisScenario(BaseScenario):
    """베이스라인 모델 실패유형 분석"""

    def __init__(
        self,
        config: ScenarioConfig,
        model_type: str = "seq2seq",
        model_name: str = "gogamza/kobart-summarization",
    ):
        super().__init__(config)
        self.model_type = model_type
        self.model_name = model_name
        self.data = None
        self.summarizer = None
        self.predictions = []
        self.references = []

    def setup(self):
        """데이터 및 모델 로드"""
        # 데이터 로드
        project_root = os.environ.get("PROJECT_ROOT", ".")
        data_dir = f"{project_root}/data/processed"

        self.data = load_processed_data(data_dir, self.config.data_version)

        if self.config.max_samples:
            self.data = self.data[:self.config.max_samples]

        print(f"[INFO] 데이터 로드 완료: {len(self.data)} 문서")

        # 모델 로드
        self.summarizer = get_summarizer(self.model_type, self.model_name)
        self.summarizer.load_model()

    def run_experiment(self) -> Dict[str, Any]:
        """요약 생성 및 결과 수집"""
        results = {
            "predictions": [],
            "references": [],
            "inputs": [],
            "metadata": [],
        }

        with TimingContext("전체 요약 생성"):
            for i, doc in enumerate(self.data):
                print_progress(i + 1, len(self.data), "요약 생성")

                # 입력 텍스트 생성
                input_text = create_prompt_input(doc, include_tags=True)

                # 참조 요약 (데이터에 있다면)
                reference = doc.get("summary", doc.get("reference", ""))

                try:
                    # 요약 생성
                    prediction = self.summarizer.summarize(input_text)

                    results["predictions"].append(prediction)
                    results["references"].append(reference)
                    results["inputs"].append(input_text)
                    results["metadata"].append({
                        "doc_id": doc.get("id", str(i)),
                        "input_length": len(input_text),
                        "pred_length": len(prediction),
                        "ref_length": len(reference),
                    })

                except Exception as e:
                    print(f"[WARN] 문서 {i} 요약 실패: {e}")
                    results["predictions"].append("")
                    results["references"].append(reference)
                    results["inputs"].append(input_text)
                    results["metadata"].append({
                        "doc_id": doc.get("id", str(i)),
                        "error": str(e),
                    })

        # 예측 결과 저장
        preds_file = self.output_dir / "predictions.json"
        with open(preds_file, "w", encoding="utf-8") as f:
            json.dump([
                {"id": m["doc_id"], "prediction": p, "reference": r}
                for m, p, r in zip(results["metadata"], results["predictions"], results["references"])
            ], f, ensure_ascii=False, indent=2)

        self.predictions = results["predictions"]
        self.references = results["references"]

        return results

    def evaluate(self, results: Dict) -> Dict[str, Any]:
        """평가 및 실패 유형 분석"""
        metrics = {}

        # 기본 메트릭
        eval_result = evaluate_summaries(
            results["predictions"],
            results["references"],
            results["inputs"],
        )
        metrics.update(eval_result.to_dict())

        # 에러 분석
        error_analysis = analyze_errors(
            results["predictions"],
            results["references"],
        )
        metrics["error_analysis"] = error_analysis

        # 실패 유형 분류
        failure_types = self._classify_failures(results)
        metrics["failure_types"] = failure_types

        # 길이별 성능 분석
        length_analysis = self._analyze_by_length(results)
        metrics["length_analysis"] = length_analysis

        print_stats(metrics, "평가 결과")

        return metrics

    def _classify_failures(self, results: Dict) -> Dict[str, int]:
        """실패 유형 분류"""
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

        failure_types = Counter()

        for pred, ref, inp, meta in zip(
            results["predictions"],
            results["references"],
            results["inputs"],
            results["metadata"],
        ):
            if not pred:
                failure_types["empty_output"] += 1
                continue

            if not ref:
                failure_types["no_reference"] += 1
                continue

            # ROUGE-L 계산
            result = scorer.score(ref, pred)
            rouge_l = result["rougeL"].fmeasure

            # 유형 분류
            if rouge_l >= 0.5:
                failure_types["good"] += 1
            elif rouge_l >= 0.3:
                failure_types["partial"] += 1
            elif len(pred) < len(ref) * 0.2:
                failure_types["too_short"] += 1
            elif len(pred) > len(ref) * 2:
                failure_types["too_long"] += 1
            elif any(phrase in pred for phrase in ["반복", "...", "다음"]):
                failure_types["repetition"] += 1
            else:
                failure_types["off_topic"] += 1

        return dict(failure_types)

    def _analyze_by_length(self, results: Dict) -> Dict[str, Dict]:
        """입력 길이별 성능 분석"""
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=False)

        # 길이 구간 정의
        buckets = {
            "short": (0, 1000),
            "medium": (1000, 5000),
            "long": (5000, 15000),
            "very_long": (15000, float("inf")),
        }

        analysis = {name: {"count": 0, "rouge1_sum": 0, "rougeL_sum": 0}
                   for name in buckets}

        for pred, ref, inp in zip(
            results["predictions"],
            results["references"],
            results["inputs"],
        ):
            if not pred or not ref:
                continue

            inp_len = len(inp)

            # 구간 찾기
            for bucket_name, (low, high) in buckets.items():
                if low <= inp_len < high:
                    result = scorer.score(ref, pred)
                    analysis[bucket_name]["count"] += 1
                    analysis[bucket_name]["rouge1_sum"] += result["rouge1"].fmeasure
                    analysis[bucket_name]["rougeL_sum"] += result["rougeL"].fmeasure
                    break

        # 평균 계산
        for name in analysis:
            count = analysis[name]["count"]
            if count > 0:
                analysis[name]["rouge1_avg"] = analysis[name]["rouge1_sum"] / count
                analysis[name]["rougeL_avg"] = analysis[name]["rougeL_sum"] / count
            else:
                analysis[name]["rouge1_avg"] = 0
                analysis[name]["rougeL_avg"] = 0

        return analysis


def main():
    import argparse

    parser = argparse.ArgumentParser(description="시나리오 1: 베이스라인 실패유형 분석")
    parser.add_argument("--data-version", "-v", default="v2", help="전처리 버전")
    parser.add_argument("--max-samples", "-n", type=int, help="최대 샘플 수")
    parser.add_argument("--model-type", "-t", default="seq2seq", help="모델 타입")
    parser.add_argument("--model-name", "-m", default="gogamza/kobart-summarization", help="모델 이름")
    parser.add_argument("--output-dir", "-o", default="outputs", help="출력 디렉토리")

    args = parser.parse_args()

    config = ScenarioConfig(
        scenario_name="s1_baseline_analysis",
        description="베이스라인 모델 실패유형 분석",
        data_version=args.data_version,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )

    scenario = BaselineAnalysisScenario(
        config,
        model_type=args.model_type,
        model_name=args.model_name,
    )

    result = scenario.run()

    print(f"\n[INFO] 실험 완료: {result.status}")
    print(f"[INFO] 소요 시간: {result.duration_seconds:.1f}초")


if __name__ == "__main__":
    main()
