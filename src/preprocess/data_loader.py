"""
데이터 로더 - 전처리된 데이터 로드 및 분석
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Generator
from dataclasses import dataclass
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.logger import print_step, print_stats, TimingContext


@dataclass
class DataSplit:
    """데이터 분할"""
    train: List[Dict]
    valid: List[Dict]
    test: List[Dict]


def load_processed_data(
    data_dir: str,
    version: str = "v2"
) -> List[Dict]:
    """
    전처리된 데이터 로드

    Args:
        data_dir: data/processed/ 디렉토리
        version: v0, v1, v2

    Returns:
        문서 리스트
    """
    data_path = Path(data_dir) / version / "processed_data.json"

    if not data_path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {data_path}")

    print(f"[INFO] 데이터 로드: {data_path}")

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"[INFO] 로드된 문서 수: {len(data)}")

    return data


def load_raw_data(raw_dir: str) -> List[Dict]:
    """원본 데이터 로드"""
    raw_path = Path(raw_dir)
    all_data = []

    for json_file in raw_path.glob("*.json"):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            all_data.extend(data)
        else:
            all_data.append(data)

    print(f"[INFO] 원본 문서 수: {len(all_data)}")

    return all_data


def split_data(
    data: List[Dict],
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
) -> DataSplit:
    """데이터 분할 (train/valid/test)"""
    assert abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-6

    random.seed(seed)
    shuffled = data.copy()
    random.shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * train_ratio)
    valid_end = train_end + int(n * valid_ratio)

    return DataSplit(
        train=shuffled[:train_end],
        valid=shuffled[train_end:valid_end],
        test=shuffled[valid_end:],
    )


def analyze_data(data: List[Dict]) -> Dict[str, Any]:
    """데이터 통계 분석"""
    stats = {
        "total_docs": len(data),
        "total_utterances": 0,
        "avg_utterances_per_doc": 0,
        "avg_doc_length": 0,
        "max_doc_length": 0,
        "min_doc_length": float("inf"),
        "decision_count": 0,
        "key_count": 0,
        "imp_count": 0,
        "speakers": set(),
        "versions": set(),
    }

    doc_lengths = []

    for doc in data:
        utterances = doc.get("utterances", doc.get("dialogue", []))
        stats["total_utterances"] += len(utterances)
        stats["versions"].add(doc.get("preprocess_version", "unknown"))

        doc_text = " ".join(
            utt.get("text_raw", utt.get("text", ""))
            for utt in utterances
        )
        doc_len = len(doc_text)
        doc_lengths.append(doc_len)

        for utt in utterances:
            speaker = utt.get("speaker", "Unknown")
            stats["speakers"].add(speaker)

            if utt.get("is_decision"):
                stats["decision_count"] += 1
            if "KEY" in utt.get("tags", []):
                stats["key_count"] += 1
            if "IMP" in utt.get("tags", []):
                stats["imp_count"] += 1

    if doc_lengths:
        stats["avg_doc_length"] = sum(doc_lengths) / len(doc_lengths)
        stats["max_doc_length"] = max(doc_lengths)
        stats["min_doc_length"] = min(doc_lengths)

    if stats["total_docs"] > 0:
        stats["avg_utterances_per_doc"] = stats["total_utterances"] / stats["total_docs"]

    # set을 list로 변환 (JSON 직렬화용)
    stats["speakers"] = len(stats["speakers"])
    stats["versions"] = list(stats["versions"])

    return stats


def create_prompt_input(
    doc: Dict,
    include_tags: bool = True,
    max_utterances: Optional[int] = None
) -> str:
    """
    문서를 프롬프트 입력 형식으로 변환

    Args:
        doc: 문서
        include_tags: 태그 포함 여부 (DECISION, KEY, IMP)
        max_utterances: 최대 발화 수 (None이면 전체)

    Returns:
        프롬프트 입력 문자열
    """
    utterances = doc.get("utterances", doc.get("dialogue", []))

    if max_utterances:
        utterances = utterances[:max_utterances]

    lines = []

    # 메타데이터
    if doc.get("agenda_name"):
        lines.append(f"[안건] {doc['agenda_name']}")

    # 발화
    for utt in utterances:
        if include_tags:
            text = utt.get("text", "")
        else:
            # 태그 제거
            text = utt.get("text", "")
            for tag in ["[DECISION]", "[KEY]", "[IMP]"]:
                text = text.replace(tag, "").strip()

        lines.append(text)

    return "\n".join(lines)


def batch_generator(
    data: List[Dict],
    batch_size: int = 8
) -> Generator[List[Dict], None, None]:
    """배치 제너레이터"""
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]


def get_document_by_id(
    data: List[Dict],
    doc_id: str
) -> Optional[Dict]:
    """ID로 문서 찾기"""
    for doc in data:
        if doc.get("id") == doc_id or doc.get("doc_id") == doc_id:
            return doc
    return None


def filter_by_length(
    data: List[Dict],
    min_length: int = 0,
    max_length: int = float("inf")
) -> List[Dict]:
    """길이로 필터링"""
    result = []

    for doc in data:
        utterances = doc.get("utterances", doc.get("dialogue", []))
        total_len = sum(
            len(utt.get("text_raw", utt.get("text", "")))
            for utt in utterances
        )

        if min_length <= total_len <= max_length:
            result.append(doc)

    return result


# ==============================================================================
# CLI
# ==============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="데이터 분석")
    parser.add_argument("--data-dir", "-d", required=True, help="data/processed/ 디렉토리")
    parser.add_argument("--version", "-v", default="v2", help="전처리 버전")
    parser.add_argument("--analyze", action="store_true", help="통계 분석")

    args = parser.parse_args()

    with TimingContext("데이터 로드"):
        data = load_processed_data(args.data_dir, args.version)

    if args.analyze:
        stats = analyze_data(data)
        print_stats(stats, "데이터 분석 결과")

        # JSON으로 저장
        output_file = Path(args.data_dir) / args.version / "data_analysis.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"[INFO] 분석 결과 저장: {output_file}")


if __name__ == "__main__":
    main()
