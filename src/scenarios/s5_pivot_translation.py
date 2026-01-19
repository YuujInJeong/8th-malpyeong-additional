"""
시나리오 5: 한→영→한 피벗 요약 (옵션)

목표:
- 한국어 → 영어 번역 → 영어 요약 → 한국어 번역 파이프라인 테스트
- 영어 LLM의 요약 능력 활용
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


class PivotTranslationScenario(BaseScenario):
    """한→영→한 피벗 요약 실험"""

    def __init__(
        self,
        config: ScenarioConfig,
        translation_model: str = "facebook/nllb-200-distilled-600M",
        summarization_model: str = "microsoft/phi-2",
    ):
        super().__init__(config)
        self.translation_model = translation_model
        self.summarization_model = summarization_model
        self.data = None
        self.translator = None
        self.summarizer = None

    def setup(self):
        """모델 로드"""
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        project_root = os.environ.get("PROJECT_ROOT", ".")
        data_dir = f"{project_root}/data/processed"

        # 데이터 로드
        self.data = load_processed_data(data_dir, self.config.data_version)

        if self.config.max_samples:
            self.data = self.data[:self.config.max_samples]

        print(f"[INFO] 데이터 로드: {len(self.data)} 문서")

        # 번역 모델 로드
        print_step("번역 모델 로드")
        with TimingContext("NLLB 로드"):
            self.trans_tokenizer = AutoTokenizer.from_pretrained(self.translation_model)
            self.trans_model = AutoModelForSeq2SeqLM.from_pretrained(self.translation_model)

            import torch
            if torch.cuda.is_available():
                self.trans_model = self.trans_model.to("cuda")

        print(f"[INFO] 번역 모델 로드 완료: {self.translation_model}")

        # 요약 모델 로드
        print_step("요약 모델 로드")
        from src.infer.summarizer import CausalLMSummarizer

        self.summarizer = CausalLMSummarizer(
            model_name=self.summarization_model,
            max_input_length=2048,
            max_new_tokens=512,
        )
        self.summarizer.load_model()

    def _translate(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        max_length: int = 1024
    ) -> str:
        """텍스트 번역"""
        import torch

        # NLLB 언어 코드
        lang_codes = {
            "ko": "kor_Hang",
            "en": "eng_Latn",
        }

        src_code = lang_codes.get(src_lang, src_lang)
        tgt_code = lang_codes.get(tgt_lang, tgt_lang)

        self.trans_tokenizer.src_lang = src_code

        # 긴 텍스트는 청크로 분할
        if len(text) > max_length * 2:
            # 간단한 청크 분할
            chunks = [text[i:i+max_length*2] for i in range(0, len(text), max_length*2)]
            translated_chunks = []

            for chunk in chunks:
                inputs = self.trans_tokenizer(
                    chunk,
                    return_tensors="pt",
                    max_length=max_length,
                    truncation=True,
                )

                if torch.cuda.is_available():
                    inputs = {k: v.to("cuda") for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = self.trans_model.generate(
                        **inputs,
                        forced_bos_token_id=self.trans_tokenizer.convert_tokens_to_ids(tgt_code),
                        max_length=max_length,
                    )

                translated = self.trans_tokenizer.decode(outputs[0], skip_special_tokens=True)
                translated_chunks.append(translated)

            return " ".join(translated_chunks)

        else:
            inputs = self.trans_tokenizer(
                text,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
            )

            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.trans_model.generate(
                    **inputs,
                    forced_bos_token_id=self.trans_tokenizer.convert_tokens_to_ids(tgt_code),
                    max_length=max_length,
                )

            return self.trans_tokenizer.decode(outputs[0], skip_special_tokens=True)

    def run_experiment(self) -> Dict[str, Any]:
        """피벗 요약 실행"""
        results = {
            "direct": {  # 직접 한국어 요약
                "predictions": [],
                "references": [],
            },
            "pivot": {  # 피벗 요약
                "predictions": [],
                "references": [],
                "intermediate": [],  # 중간 결과
            },
        }

        # 영어 요약 프롬프트
        en_prompt = """Summarize the following Korean parliament meeting transcript in English:

Transcript:
{text}

Summary:"""

        for i, doc in enumerate(self.data):
            print_progress(i + 1, len(self.data), "문서 처리")

            input_text = create_prompt_input(doc, include_tags=False)
            reference = doc.get("summary", doc.get("reference", ""))

            # 1. 직접 한국어 요약
            try:
                ko_prompt = """다음 국회 회의록을 요약하세요.

회의록:
{text}

요약:"""
                direct_summary = self.summarizer.summarize(input_text, prompt_template=ko_prompt)
            except Exception as e:
                print(f"[WARN] 직접 요약 실패: {e}")
                direct_summary = ""

            results["direct"]["predictions"].append(direct_summary)
            results["direct"]["references"].append(reference)

            # 2. 피벗 요약 (한→영→요약→한)
            try:
                # 한→영 번역
                print(f"[DEBUG] doc {i}: 한→영 번역 중...")
                en_text = self._translate(input_text[:4000], "ko", "en")  # 길이 제한

                # 영어 요약
                print(f"[DEBUG] doc {i}: 영어 요약 중...")
                en_summary = self.summarizer.summarize(en_text, prompt_template=en_prompt)

                # 영→한 번역
                print(f"[DEBUG] doc {i}: 영→한 번역 중...")
                ko_summary = self._translate(en_summary, "en", "ko")

                results["pivot"]["intermediate"].append({
                    "en_text_preview": en_text[:500],
                    "en_summary": en_summary,
                })

            except Exception as e:
                print(f"[WARN] 피벗 요약 실패: {e}")
                ko_summary = ""
                results["pivot"]["intermediate"].append({"error": str(e)})

            results["pivot"]["predictions"].append(ko_summary)
            results["pivot"]["references"].append(reference)

        # 결과 저장
        for method in ["direct", "pivot"]:
            method_file = self.output_dir / f"predictions_{method}.json"
            with open(method_file, "w", encoding="utf-8") as f:
                json.dump([
                    {"prediction": p, "reference": r}
                    for p, r in zip(results[method]["predictions"], results[method]["references"])
                ], f, ensure_ascii=False, indent=2)

        return results

    def evaluate(self, results: Dict) -> Dict[str, Any]:
        """직접 요약 vs 피벗 요약 비교"""
        metrics = {}

        for method in ["direct", "pivot"]:
            print_step(f"{method} 방식 평가")

            eval_result = evaluate_summaries(
                results[method]["predictions"],
                results[method]["references"],
                compute_all=True,
            )

            metrics[method] = eval_result.to_dict()
            print_stats(eval_result.to_dict(), f"{method} 결과")

        # 비교
        metrics["comparison"] = {
            "rouge1_diff": metrics["pivot"]["rouge1"] - metrics["direct"]["rouge1"],
            "rouge2_diff": metrics["pivot"]["rouge2"] - metrics["direct"]["rouge2"],
            "rougeL_diff": metrics["pivot"]["rougeL"] - metrics["direct"]["rougeL"],
            "better_method": "pivot" if metrics["pivot"]["rougeL"] > metrics["direct"]["rougeL"] else "direct",
        }

        return metrics


def main():
    import argparse

    parser = argparse.ArgumentParser(description="시나리오 5: 피벗 번역 요약")
    parser.add_argument("--data-version", "-v", default="v2", help="전처리 버전")
    parser.add_argument("--max-samples", "-n", type=int, default=10, help="최대 샘플 수 (번역이 느림)")
    parser.add_argument("--output-dir", "-o", default="outputs", help="출력 디렉토리")

    args = parser.parse_args()

    config = ScenarioConfig(
        scenario_name="s5_pivot_translation",
        description="한→영→한 피벗 요약 실험",
        data_version=args.data_version,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )

    scenario = PivotTranslationScenario(config)

    result = scenario.run()

    print(f"\n[INFO] 실험 완료: {result.status}")


if __name__ == "__main__":
    main()
