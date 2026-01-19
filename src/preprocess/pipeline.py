"""
전처리 파이프라인 - 4단계 전처리 + 버전 관리 (v0, v1, v2)

전처리 버전:
- v0: raw 그대로 (speaker prefix만 부여)
- v1: 불용 제거 + 결정문(DECISION) 태깅
- v2: 안건 split + KEY/IMP 태깅

4단계 전처리:
1. speaker prefix 부여
2. 의례/불용 제거 + 결정문 DECISION 태깅
3. 안건명/키워드 KEY 태깅
4. 안건 단위 TF-IDF 기반 IMP 태깅
"""

import os
import sys
import json
import re
from collections import Counter, defaultdict
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# 프로젝트 루트 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.logger import (
    print_env_info, print_step, print_step_done, print_stats,
    print_progress, print_error, print_end, TimingContext
)


# ==============================================================================
# 상수 정의
# ==============================================================================

# 의례 발화 패턴 (제거 대상)
RITUAL_PATTERNS = [
    r"^(의사진행|개의|산회|휴회|정회|속개).*합니다",
    r"^(좌석|착석).*해.*주.*시.*기.*바랍니다",
    r"^(감사합니다|수고하셨습니다|고맙습니다)[\.\s]*$",
    r"^(네|예|알겠습니다)[\.\s]*$",
    r"^위원.*출석.*정족수",
    r"^의사일정.*상정",
    r"^(찬성|반대).*있으시면",
    r"^박수.*부탁",
]

# 결정문 패턴
DECISION_PATTERNS = [
    r"(가결|부결|채택|의결).*되었습니다",
    r"(원안|수정안).*의결",
    r"(이의|반대).*없.*가결",
    r"만장일치.*통과",
]

# 불용어
STOPWORDS = [
    "그러면", "다음", "아까", "이제", "그래서", "그런데", "그리고",
    "저는", "우리", "이것", "그것", "저것", "여기", "거기", "저기",
]


@dataclass
class PreprocessStats:
    """전처리 통계"""
    total_docs: int = 0
    total_utterances: int = 0
    removed_utterances: int = 0
    decision_tagged: int = 0
    key_tagged: int = 0
    imp_tagged: int = 0
    avg_length: float = 0.0
    max_length: int = 0
    min_length: int = 0
    avg_agenda_count: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# ==============================================================================
# Stage 1: Speaker Prefix 부여
# ==============================================================================

def stage1_add_speaker_prefix(utterances: List[Dict]) -> List[Dict]:
    """
    Stage 1: 발화에 화자 prefix 부여

    입력: [{"speaker": "홍길동", "text": "발언 내용", ...}, ...]
    출력: [{"speaker": "홍길동", "text": "[홍길동] 발언 내용", "text_raw": "발언 내용", ...}, ...]
    """
    result = []
    for utt in utterances:
        speaker = utt.get("speaker", "Unknown")
        text = utt.get("text", "")

        new_utt = utt.copy()
        new_utt["text_raw"] = text
        new_utt["text"] = f"[{speaker}] {text}"
        result.append(new_utt)

    return result


# ==============================================================================
# Stage 2: 의례/불용 제거 + 결정문 태깅
# ==============================================================================

def is_ritual_utterance(text: str) -> bool:
    """의례 발화인지 확인"""
    for pattern in RITUAL_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def is_decision_utterance(text: str) -> bool:
    """결정문인지 확인"""
    for pattern in DECISION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def stage2_filter_and_tag_decision(
    utterances: List[Dict],
    remove_ritual: bool = True
) -> Tuple[List[Dict], Dict]:
    """
    Stage 2: 의례/불용 발화 제거 + 결정문 DECISION 태깅

    출력: utterances에 "is_decision" 필드 추가, 제거 통계 반환
    """
    result = []
    stats = {"removed": 0, "decision_count": 0}

    for utt in utterances:
        text = utt.get("text_raw", utt.get("text", ""))

        # 의례 발화 제거
        if remove_ritual and is_ritual_utterance(text):
            stats["removed"] += 1
            continue

        new_utt = utt.copy()

        # 결정문 태깅
        if is_decision_utterance(text):
            new_utt["is_decision"] = True
            new_utt["tags"] = new_utt.get("tags", []) + ["DECISION"]
            # 텍스트에 태그 추가
            if "[DECISION]" not in new_utt["text"]:
                new_utt["text"] = new_utt["text"] + " [DECISION]"
            stats["decision_count"] += 1
        else:
            new_utt["is_decision"] = False

        result.append(new_utt)

    return result, stats


# ==============================================================================
# Stage 3: 안건명/키워드 KEY 태깅
# ==============================================================================

def extract_agenda_keywords(text: str) -> List[str]:
    """안건명에서 키워드 추출"""
    # 법안명 패턴
    law_pattern = r"([가-힣]+(?:법|안|령|규칙))"
    laws = re.findall(law_pattern, text)

    # 기관명 패턴
    org_pattern = r"([가-힣]+(?:부|처|청|원|위원회|공단|공사))"
    orgs = re.findall(org_pattern, text)

    return list(set(laws + orgs))


def stage3_tag_keywords(
    utterances: List[Dict],
    agenda_name: Optional[str] = None
) -> Tuple[List[Dict], Dict]:
    """
    Stage 3: 안건명/키워드 KEY 태깅

    안건명이 있으면 해당 키워드가 포함된 발화에 KEY 태그 부여
    """
    result = []
    stats = {"key_count": 0}

    # 안건에서 키워드 추출
    keywords = []
    if agenda_name:
        keywords = extract_agenda_keywords(agenda_name)
        print(f"[INFO] 추출된 키워드: {keywords}")

    for utt in utterances:
        new_utt = utt.copy()
        text = utt.get("text_raw", utt.get("text", ""))

        # 키워드 매칭
        matched_keywords = []
        for kw in keywords:
            if kw in text:
                matched_keywords.append(kw)

        if matched_keywords:
            new_utt["keywords"] = matched_keywords
            new_utt["tags"] = new_utt.get("tags", []) + ["KEY"]
            if "[KEY]" not in new_utt["text"]:
                new_utt["text"] = new_utt["text"] + " [KEY]"
            stats["key_count"] += 1

        result.append(new_utt)

    return result, stats


# ==============================================================================
# Stage 4: TF-IDF 기반 IMP (중요도) 태깅
# ==============================================================================

def stage4_tag_importance(
    utterances: List[Dict],
    top_ratio: float = 0.3,
    min_length: int = 20
) -> Tuple[List[Dict], Dict]:
    """
    Stage 4: TF-IDF 기반 중요 발화 IMP 태깅

    상위 top_ratio 비율의 발화에 IMP 태그 부여
    """
    result = []
    stats = {"imp_count": 0}

    # 텍스트 추출
    texts = [utt.get("text_raw", utt.get("text", "")) for utt in utterances]

    # 최소 길이 필터링
    valid_indices = [i for i, t in enumerate(texts) if len(t) >= min_length]

    if len(valid_indices) < 3:
        # 발화가 너무 적으면 태깅 스킵
        return utterances, stats

    valid_texts = [texts[i] for i in valid_indices]

    # TF-IDF 계산
    try:
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words=STOPWORDS,
            ngram_range=(1, 2),
        )
        tfidf_matrix = vectorizer.fit_transform(valid_texts)

        # 각 문서의 TF-IDF 점수 합계
        scores = np.asarray(tfidf_matrix.sum(axis=1)).flatten()

        # 상위 비율 선택
        top_k = max(1, int(len(scores) * top_ratio))
        top_indices = np.argsort(scores)[-top_k:]
        top_global_indices = set(valid_indices[i] for i in top_indices)

    except Exception as e:
        print(f"[WARN] TF-IDF 계산 실패: {e}")
        top_global_indices = set()

    # 태그 부여
    for i, utt in enumerate(utterances):
        new_utt = utt.copy()

        if i in top_global_indices:
            new_utt["is_important"] = True
            new_utt["tags"] = new_utt.get("tags", []) + ["IMP"]
            if "[IMP]" not in new_utt["text"]:
                new_utt["text"] = new_utt["text"] + " [IMP]"
            stats["imp_count"] += 1
        else:
            new_utt["is_important"] = False

        result.append(new_utt)

    return result, stats


# ==============================================================================
# 안건 단위 분리
# ==============================================================================

def split_by_agenda(document: Dict) -> List[Dict]:
    """
    문서를 안건 단위로 분리

    안건 구분 패턴: "제N호 안건", "N. 안건명", "다음은 ... 안건입니다"
    """
    utterances = document.get("utterances", document.get("dialogue", []))

    if not utterances:
        return [document]

    agenda_patterns = [
        r"제\s*(\d+)\s*호\s*안건",
        r"^(\d+)\.\s*[가-힣]",
        r"다음은.*안건",
        r"심사.*상정",
    ]

    agendas = []
    current_agenda = {
        "agenda_id": 0,
        "agenda_name": "",
        "utterances": [],
    }

    for utt in utterances:
        text = utt.get("text", "")

        # 새 안건 시작 확인
        is_new_agenda = False
        for pattern in agenda_patterns:
            if re.search(pattern, text):
                is_new_agenda = True
                break

        if is_new_agenda and current_agenda["utterances"]:
            agendas.append(current_agenda)
            current_agenda = {
                "agenda_id": len(agendas),
                "agenda_name": text[:100],  # 안건명으로 첫 100자 사용
                "utterances": [],
            }

        current_agenda["utterances"].append(utt)

    # 마지막 안건 추가
    if current_agenda["utterances"]:
        agendas.append(current_agenda)

    # 메타데이터 포함
    result = []
    for agenda in agendas:
        doc_copy = document.copy()
        doc_copy.update(agenda)
        doc_copy["original_doc_id"] = document.get("id", document.get("doc_id", ""))
        result.append(doc_copy)

    return result


# ==============================================================================
# 메인 파이프라인
# ==============================================================================

def preprocess_document(
    document: Dict,
    version: str = "v2",
    split_agenda: bool = True
) -> List[Dict]:
    """
    단일 문서 전처리

    Args:
        document: 원본 문서
        version: v0, v1, v2
        split_agenda: 안건 단위 분리 여부 (v2에서만 사용)

    Returns:
        전처리된 문서 리스트 (안건 분리 시 여러 개)
    """
    # 말평 데이터 형식 지원: input.conversation 구조
    if "input" in document and "conversation" in document.get("input", {}):
        raw_conv = document["input"]["conversation"]
        utterances = [
            {
                "id": utt.get("id", ""),
                "speaker": utt.get("speaker", "Unknown"),
                "text": utt.get("utterance", ""),
            }
            for utt in raw_conv
        ]
        # 안건명 추출
        issue = document.get("input", {}).get("issue", "")
        document["agenda_name"] = issue
        # 정답 요약
        document["summary"] = document.get("output", "")
    else:
        # 기존 형식
        utterances = document.get("utterances", document.get("dialogue", []))

    if not utterances:
        print(f"[WARN] 발화가 없는 문서: {document.get('id', 'unknown')}")
        return [document]

    # Stage 1: Speaker prefix (모든 버전)
    utterances = stage1_add_speaker_prefix(utterances)

    if version == "v0":
        # v0: raw 그대로
        result = document.copy()
        result["utterances"] = utterances
        result["preprocess_version"] = "v0"
        return [result]

    # Stage 2: 불용 제거 + 결정문 태깅 (v1, v2)
    utterances, stage2_stats = stage2_filter_and_tag_decision(utterances)

    if version == "v1":
        # v1: 불용 제거 + 결정문 태깅
        result = document.copy()
        result["utterances"] = utterances
        result["preprocess_version"] = "v1"
        result["preprocess_stats"] = stage2_stats
        return [result]

    # v2: 안건 분리 + KEY/IMP 태깅
    if split_agenda:
        docs = split_by_agenda({**document, "utterances": utterances})
    else:
        docs = [{**document, "utterances": utterances}]

    result = []
    for doc in docs:
        utts = doc.get("utterances", [])
        agenda_name = doc.get("agenda_name", "")

        # Stage 3: 키워드 태깅
        utts, stage3_stats = stage3_tag_keywords(utts, agenda_name)

        # Stage 4: 중요도 태깅
        utts, stage4_stats = stage4_tag_importance(utts)

        doc["utterances"] = utts
        doc["preprocess_version"] = "v2"
        doc["preprocess_stats"] = {
            **stage2_stats,
            **stage3_stats,
            **stage4_stats,
        }
        result.append(doc)

    return result


def run_pipeline(
    input_dir: str,
    output_dir: str,
    version: str = "v2",
    split_agenda: bool = True,
) -> PreprocessStats:
    """
    전처리 파이프라인 실행

    Args:
        input_dir: 원본 데이터 디렉토리 (raw/)
        output_dir: 출력 디렉토리 (data/processed/)
        version: v0, v1, v2
        split_agenda: 안건 단위 분리 여부
    """
    print_step(f"전처리 파이프라인 실행 (version={version})", 1)

    input_path = Path(input_dir)
    output_path = Path(output_dir) / version
    output_path.mkdir(parents=True, exist_ok=True)

    stats = PreprocessStats()

    # JSON 파일 찾기
    json_files = list(input_path.glob("*.json"))
    print(f"[INFO] 입력 파일 수: {len(json_files)}")

    if not json_files:
        print("[WARN] JSON 파일을 찾을 수 없습니다.")
        return stats

    all_docs = []
    total_lengths = []

    for i, json_file in enumerate(json_files):
        print_progress(i + 1, len(json_files), "파일 처리")

        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 리스트인지 단일 문서인지 확인
        if isinstance(data, list):
            documents = data
        else:
            documents = [data]

        for doc in documents:
            stats.total_docs += 1
            # 말평 데이터 형식 지원
            if "input" in doc and "conversation" in doc.get("input", {}):
                original_utt_count = len(doc["input"]["conversation"])
            else:
                original_utt_count = len(doc.get("utterances", doc.get("dialogue", [])))
            stats.total_utterances += original_utt_count

            # 전처리 실행
            processed_docs = preprocess_document(doc, version, split_agenda)

            for pdoc in processed_docs:
                all_docs.append(pdoc)

                # 통계 수집
                utts = pdoc.get("utterances", [])
                for utt in utts:
                    text_len = len(utt.get("text_raw", utt.get("text", "")))
                    total_lengths.append(text_len)

                    if utt.get("is_decision"):
                        stats.decision_tagged += 1
                    if "KEY" in utt.get("tags", []):
                        stats.key_tagged += 1
                    if "IMP" in utt.get("tags", []):
                        stats.imp_tagged += 1

    # 통계 계산
    stats.removed_utterances = stats.total_utterances - len(total_lengths)
    if total_lengths:
        stats.avg_length = np.mean(total_lengths)
        stats.max_length = max(total_lengths)
        stats.min_length = min(total_lengths)

    if version == "v2" and split_agenda:
        stats.avg_agenda_count = len(all_docs) / max(stats.total_docs, 1)

    # 출력 저장
    output_file = output_path / "processed_data.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_docs, f, ensure_ascii=False, indent=2)

    # 통계 저장
    stats_file = output_path / "preprocess_stats.json"
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats.to_dict(), f, ensure_ascii=False, indent=2)

    # 통계 출력
    print_stats(stats.to_dict(), f"전처리 통계 ({version})")

    print_step_done("전처리 파이프라인", {
        "version": version,
        "output_file": str(output_file),
        "total_processed_docs": len(all_docs),
    })

    return stats


# ==============================================================================
# CLI
# ==============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="국회 회의록 전처리 파이프라인")
    parser.add_argument("--input", "-i", required=True, help="입력 디렉토리 (raw/)")
    parser.add_argument("--output", "-o", required=True, help="출력 디렉토리 (data/processed/)")
    parser.add_argument("--version", "-v", choices=["v0", "v1", "v2", "all"], default="v2",
                       help="전처리 버전")
    parser.add_argument("--no-split", action="store_true", help="안건 분리 안함")

    args = parser.parse_args()

    print_env_info()

    with TimingContext("전체 전처리"):
        if args.version == "all":
            for v in ["v0", "v1", "v2"]:
                run_pipeline(args.input, args.output, v, not args.no_split)
        else:
            run_pipeline(args.input, args.output, args.version, not args.no_split)

    print_end()


if __name__ == "__main__":
    main()
