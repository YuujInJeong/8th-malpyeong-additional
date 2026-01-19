"""
평가 메트릭 모듈 - ROUGE, BERTScore 등
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.logger import (
    print_step, print_step_done, print_stats, print_error, TimingContext
)


@dataclass
class EvaluationResult:
    """평가 결과"""
    rouge1: float = 0.0
    rouge2: float = 0.0
    rougeL: float = 0.0
    bert_score_p: float = 0.0
    bert_score_r: float = 0.0
    bert_score_f1: float = 0.0
    bleu: float = 0.0
    length_ratio: float = 0.0
    compression_ratio: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_rouge(
    predictions: List[str],
    references: List[str],
    use_stemmer: bool = False,
) -> Dict[str, float]:
    """
    ROUGE 점수 계산

    Returns:
        {"rouge1": ..., "rouge2": ..., "rougeL": ...}
    """
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=use_stemmer,
    )

    scores = {"rouge1": [], "rouge2": [], "rougeL": []}

    for pred, ref in zip(predictions, references):
        if not pred or not ref:
            continue

        result = scorer.score(ref, pred)

        scores["rouge1"].append(result["rouge1"].fmeasure)
        scores["rouge2"].append(result["rouge2"].fmeasure)
        scores["rougeL"].append(result["rougeL"].fmeasure)

    return {
        "rouge1": np.mean(scores["rouge1"]) if scores["rouge1"] else 0.0,
        "rouge2": np.mean(scores["rouge2"]) if scores["rouge2"] else 0.0,
        "rougeL": np.mean(scores["rougeL"]) if scores["rougeL"] else 0.0,
    }


def compute_bert_score(
    predictions: List[str],
    references: List[str],
    lang: str = "ko",
    model_type: str = "bert-base-multilingual-cased",
    batch_size: int = 32,
) -> Dict[str, float]:
    """
    BERTScore 계산

    Returns:
        {"bert_score_p": ..., "bert_score_r": ..., "bert_score_f1": ...}
    """
    try:
        from bert_score import score

        # 빈 문자열 필터링
        valid_pairs = [
            (p, r) for p, r in zip(predictions, references)
            if p and r
        ]

        if not valid_pairs:
            return {
                "bert_score_p": 0.0,
                "bert_score_r": 0.0,
                "bert_score_f1": 0.0,
            }

        valid_preds, valid_refs = zip(*valid_pairs)

        P, R, F1 = score(
            list(valid_preds),
            list(valid_refs),
            lang=lang,
            model_type=model_type,
            batch_size=batch_size,
            verbose=True,
        )

        return {
            "bert_score_p": P.mean().item(),
            "bert_score_r": R.mean().item(),
            "bert_score_f1": F1.mean().item(),
        }

    except Exception as e:
        print_error("BERTScore 계산 실패", e)
        return {
            "bert_score_p": 0.0,
            "bert_score_r": 0.0,
            "bert_score_f1": 0.0,
        }


def compute_bleu(
    predictions: List[str],
    references: List[str],
) -> float:
    """BLEU 점수 계산"""
    try:
        from sacrebleu.metrics import BLEU

        bleu = BLEU()

        # 빈 문자열 필터링
        valid_pairs = [
            (p, r) for p, r in zip(predictions, references)
            if p and r
        ]

        if not valid_pairs:
            return 0.0

        valid_preds, valid_refs = zip(*valid_pairs)

        # sacrebleu는 references가 list of list여야 함
        refs_list = [[r] for r in valid_refs]

        result = bleu.corpus_score(list(valid_preds), list(zip(*refs_list)))

        return result.score / 100  # 0-1 스케일로 변환

    except Exception as e:
        print_error("BLEU 계산 실패", e)
        return 0.0


def compute_length_metrics(
    predictions: List[str],
    references: List[str],
    inputs: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    길이 관련 메트릭 계산

    Returns:
        {"length_ratio": ..., "compression_ratio": ...}
    """
    # 예측/참조 길이 비율
    length_ratios = []
    for pred, ref in zip(predictions, references):
        if ref and pred:
            ratio = len(pred) / len(ref)
            length_ratios.append(ratio)

    # 압축률 (입력 대비)
    compression_ratios = []
    if inputs:
        for pred, inp in zip(predictions, inputs):
            if inp and pred:
                ratio = len(pred) / len(inp)
                compression_ratios.append(ratio)

    return {
        "length_ratio": np.mean(length_ratios) if length_ratios else 0.0,
        "compression_ratio": np.mean(compression_ratios) if compression_ratios else 0.0,
    }


def evaluate_summaries(
    predictions: List[str],
    references: List[str],
    inputs: Optional[List[str]] = None,
    compute_all: bool = True,
) -> EvaluationResult:
    """
    전체 평가 실행

    Args:
        predictions: 생성된 요약 리스트
        references: 정답 요약 리스트
        inputs: 입력 텍스트 리스트 (압축률 계산용)
        compute_all: 모든 메트릭 계산 (False면 ROUGE만)

    Returns:
        EvaluationResult
    """
    result = EvaluationResult()

    # ROUGE
    with TimingContext("ROUGE 계산"):
        rouge_scores = compute_rouge(predictions, references)
        result.rouge1 = rouge_scores["rouge1"]
        result.rouge2 = rouge_scores["rouge2"]
        result.rougeL = rouge_scores["rougeL"]

    if compute_all:
        # BERTScore
        with TimingContext("BERTScore 계산"):
            bert_scores = compute_bert_score(predictions, references)
            result.bert_score_p = bert_scores["bert_score_p"]
            result.bert_score_r = bert_scores["bert_score_r"]
            result.bert_score_f1 = bert_scores["bert_score_f1"]

        # BLEU
        with TimingContext("BLEU 계산"):
            result.bleu = compute_bleu(predictions, references)

    # 길이 메트릭
    length_metrics = compute_length_metrics(predictions, references, inputs)
    result.length_ratio = length_metrics["length_ratio"]
    result.compression_ratio = length_metrics["compression_ratio"]

    return result


def analyze_errors(
    predictions: List[str],
    references: List[str],
    threshold: float = 0.3,
) -> Dict[str, Any]:
    """
    실패 케이스 분석

    Args:
        threshold: ROUGE-L 기준 실패 임계값

    Returns:
        에러 분석 결과
    """
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    errors = {
        "total": len(predictions),
        "low_score_count": 0,
        "empty_pred_count": 0,
        "too_short_count": 0,
        "too_long_count": 0,
        "low_score_examples": [],
    }

    for i, (pred, ref) in enumerate(zip(predictions, references)):
        # 빈 예측
        if not pred:
            errors["empty_pred_count"] += 1
            continue

        # 너무 짧은 예측 (참조의 10% 미만)
        if len(pred) < len(ref) * 0.1:
            errors["too_short_count"] += 1

        # 너무 긴 예측 (참조의 200% 초과)
        if len(pred) > len(ref) * 2:
            errors["too_long_count"] += 1

        # 낮은 점수
        result = scorer.score(ref, pred)
        rouge_l = result["rougeL"].fmeasure

        if rouge_l < threshold:
            errors["low_score_count"] += 1
            if len(errors["low_score_examples"]) < 5:
                errors["low_score_examples"].append({
                    "index": i,
                    "rouge_l": rouge_l,
                    "pred_length": len(pred),
                    "ref_length": len(ref),
                    "pred_preview": pred[:200],
                    "ref_preview": ref[:200],
                })

    errors["low_score_ratio"] = errors["low_score_count"] / errors["total"] if errors["total"] > 0 else 0
    errors["empty_ratio"] = errors["empty_pred_count"] / errors["total"] if errors["total"] > 0 else 0

    return errors


def save_evaluation_results(
    result: EvaluationResult,
    output_dir: str,
    experiment_name: str,
    additional_info: Optional[Dict] = None,
):
    """평가 결과 저장"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # JSON 저장
    result_dict = result.to_dict()
    if additional_info:
        result_dict.update(additional_info)

    json_file = output_path / f"{experiment_name}_metrics.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)

    # CSV 저장 (간단한 형식)
    csv_file = output_path / f"{experiment_name}_metrics.csv"
    with open(csv_file, "w", encoding="utf-8") as f:
        headers = list(result_dict.keys())
        f.write(",".join(headers) + "\n")
        values = [str(result_dict[h]) for h in headers]
        f.write(",".join(values) + "\n")

    print(f"[INFO] 평가 결과 저장: {json_file}")


# ==============================================================================
# CLI
# ==============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="요약 평가")
    parser.add_argument("--predictions", "-p", required=True, help="예측 파일 (JSON)")
    parser.add_argument("--references", "-r", required=True, help="정답 파일 (JSON)")
    parser.add_argument("--output", "-o", required=True, help="출력 디렉토리")
    parser.add_argument("--name", "-n", default="eval", help="실험 이름")
    parser.add_argument("--quick", action="store_true", help="빠른 평가 (ROUGE만)")

    args = parser.parse_args()

    # 데이터 로드
    print_step("데이터 로드")

    with open(args.predictions, "r", encoding="utf-8") as f:
        pred_data = json.load(f)

    with open(args.references, "r", encoding="utf-8") as f:
        ref_data = json.load(f)

    # 예측/정답 추출
    predictions = [item.get("summary", "") for item in pred_data]
    references = [item.get("summary", item.get("reference", "")) for item in ref_data]

    print(f"[INFO] 예측 수: {len(predictions)}")
    print(f"[INFO] 정답 수: {len(references)}")

    # 평가
    print_step("평가 실행")
    result = evaluate_summaries(
        predictions,
        references,
        compute_all=not args.quick,
    )

    # 결과 출력
    print_stats(result.to_dict(), "평가 결과")

    # 에러 분석
    errors = analyze_errors(predictions, references)
    print_stats(errors, "에러 분석")

    # 저장
    save_evaluation_results(result, args.output, args.name, {"errors": errors})


if __name__ == "__main__":
    main()
