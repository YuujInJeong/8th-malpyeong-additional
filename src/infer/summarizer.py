"""
요약 추론 모듈 - 다양한 모델로 회의록 요약 생성
"""

import os
import sys
import json
import torch
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from abc import ABC, abstractmethod

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.logger import (
    print_env_info, print_step, print_step_done, print_stats,
    print_progress, print_error, print_end, TimingContext
)


class BaseSummarizer(ABC):
    """요약 모델 베이스 클래스"""

    def __init__(self, model_name: str, device: str = "auto"):
        self.model_name = model_name
        self.device = self._setup_device(device)
        self.model = None
        self.tokenizer = None

        print(f"[INFO] Summarizer initialized: {model_name}")
        print(f"[INFO] Device: {self.device}")

    def _setup_device(self, device: str) -> str:
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        return device

    @abstractmethod
    def load_model(self):
        """모델 로드"""
        pass

    @abstractmethod
    def summarize(self, text: str, **kwargs) -> str:
        """요약 생성"""
        pass

    def summarize_batch(
        self,
        texts: List[str],
        batch_size: int = 4,
        **kwargs
    ) -> List[str]:
        """배치 요약"""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            print_progress(i + len(batch), len(texts), "요약 생성")

            for text in batch:
                try:
                    summary = self.summarize(text, **kwargs)
                    results.append(summary)
                except Exception as e:
                    print_error(f"요약 실패", e)
                    results.append("")

        return results


class Seq2SeqSummarizer(BaseSummarizer):
    """Seq2Seq 모델 (BART, T5 등)"""

    def __init__(
        self,
        model_name: str = "gogamza/kobart-summarization",
        device: str = "auto",
        max_input_length: int = 1024,
        max_output_length: int = 256,
    ):
        super().__init__(model_name, device)
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length

    def load_model(self):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        print_step(f"모델 로드: {self.model_name}")

        with TimingContext("Tokenizer 로드"):
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )

        with TimingContext("Model 로드"):
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
            self.model.to(self.device)
            self.model.eval()

        print_step_done("모델 로드", {
            "model": self.model_name,
            "device": self.device,
            "params": f"{sum(p.numel() for p in self.model.parameters())/1e6:.1f}M",
        })

    def summarize(
        self,
        text: str,
        max_length: Optional[int] = None,
        min_length: int = 50,
        num_beams: int = 4,
        **kwargs
    ) -> str:
        if self.model is None:
            self.load_model()

        max_length = max_length or self.max_output_length

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_input_length,
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                min_length=min_length,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
                **kwargs
            )

        summary = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return summary


class CausalLMSummarizer(BaseSummarizer):
    """Causal LM 모델 (GPT 계열, Llama, Mistral 등)"""

    def __init__(
        self,
        model_name: str = "microsoft/phi-2",
        device: str = "auto",
        max_input_length: int = 2048,
        max_new_tokens: int = 512,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
    ):
        super().__init__(model_name, device)
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens
        self.load_in_8bit = load_in_8bit
        self.load_in_4bit = load_in_4bit

    def load_model(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

        print_step(f"모델 로드: {self.model_name}")

        with TimingContext("Tokenizer 로드"):
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        with TimingContext("Model 로드"):
            # 양자화 설정
            quantization_config = None
            if self.load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
            elif self.load_in_8bit:
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                quantization_config=quantization_config,
                low_cpu_mem_usage=True,
            )

            if self.device != "cuda" or quantization_config is None:
                self.model.to(self.device)

            self.model.eval()

        print_step_done("모델 로드", {
            "model": self.model_name,
            "device": self.device,
            "quantization": "4bit" if self.load_in_4bit else ("8bit" if self.load_in_8bit else "none"),
        })

    def summarize(
        self,
        text: str,
        prompt_template: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs
    ) -> str:
        if self.model is None:
            self.load_model()

        max_new_tokens = max_new_tokens or self.max_new_tokens

        # 기본 프롬프트 템플릿
        if prompt_template is None:
            prompt_template = """다음 국회 회의록을 요약해주세요. 주요 논의 사항과 결정 사항을 중심으로 간결하게 작성해주세요.

회의록:
{text}

요약:"""

        prompt = prompt_template.format(text=text[:self.max_input_length])

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=self.max_input_length,
            truncation=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs
            )

        # 입력 제외하고 생성된 부분만 디코딩
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        summary = self.tokenizer.decode(generated, skip_special_tokens=True)

        return summary.strip()


class LongContextSummarizer(CausalLMSummarizer):
    """Long-context 모델"""

    def __init__(
        self,
        model_name: str = "lmsys/longchat-7b-16k",
        device: str = "auto",
        max_input_length: int = 16384,
        max_new_tokens: int = 1024,
        load_in_4bit: bool = True,
    ):
        super().__init__(
            model_name=model_name,
            device=device,
            max_input_length=max_input_length,
            max_new_tokens=max_new_tokens,
            load_in_4bit=load_in_4bit,
        )


def get_summarizer(
    model_type: str,
    model_name: Optional[str] = None,
    **kwargs
) -> BaseSummarizer:
    """
    요약 모델 팩토리

    Args:
        model_type: seq2seq, causal, longcontext
        model_name: 모델 이름/경로

    Returns:
        BaseSummarizer 인스턴스
    """
    default_models = {
        "seq2seq": "gogamza/kobart-summarization",
        "causal": "microsoft/phi-2",
        "longcontext": "lmsys/longchat-7b-16k",
    }

    model_name = model_name or default_models.get(model_type)

    if model_type == "seq2seq":
        return Seq2SeqSummarizer(model_name, **kwargs)
    elif model_type == "causal":
        return CausalLMSummarizer(model_name, **kwargs)
    elif model_type == "longcontext":
        return LongContextSummarizer(model_name, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ==============================================================================
# CLI
# ==============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="요약 추론")
    parser.add_argument("--model-type", "-t", choices=["seq2seq", "causal", "longcontext"],
                       default="seq2seq", help="모델 타입")
    parser.add_argument("--model-name", "-m", help="모델 이름")
    parser.add_argument("--input", "-i", required=True, help="입력 파일 (JSON)")
    parser.add_argument("--output", "-o", required=True, help="출력 파일 (JSON)")
    parser.add_argument("--batch-size", "-b", type=int, default=4, help="배치 크기")
    parser.add_argument("--max-samples", type=int, help="최대 샘플 수")
    parser.add_argument("--4bit", action="store_true", dest="load_4bit", help="4bit 양자화")
    parser.add_argument("--8bit", action="store_true", dest="load_8bit", help="8bit 양자화")

    args = parser.parse_args()

    print_env_info()

    # 데이터 로드
    print_step("데이터 로드")
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.max_samples:
        data = data[:args.max_samples]

    print(f"[INFO] 입력 샘플 수: {len(data)}")

    # 모델 로드
    summarizer = get_summarizer(
        args.model_type,
        args.model_name,
        load_in_4bit=args.load_4bit,
        load_in_8bit=args.load_8bit,
    )
    summarizer.load_model()

    # 요약 생성
    print_step("요약 생성")
    results = []

    with TimingContext("전체 요약"):
        for i, doc in enumerate(data):
            print_progress(i + 1, len(data), "문서 처리")

            # 텍스트 추출
            utterances = doc.get("utterances", doc.get("dialogue", []))
            text = "\n".join(
                utt.get("text", "")
                for utt in utterances
            )

            try:
                summary = summarizer.summarize(text)

                results.append({
                    "id": doc.get("id", doc.get("doc_id", str(i))),
                    "input_length": len(text),
                    "summary": summary,
                    "summary_length": len(summary),
                })
            except Exception as e:
                print_error(f"문서 {i} 요약 실패", e)
                results.append({
                    "id": doc.get("id", doc.get("doc_id", str(i))),
                    "error": str(e),
                })

    # 결과 저장
    print_step("결과 저장")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[INFO] 출력 파일: {output_path}")

    # 통계
    successful = [r for r in results if "summary" in r]
    print_stats({
        "total": len(results),
        "successful": len(successful),
        "failed": len(results) - len(successful),
        "avg_summary_length": sum(r["summary_length"] for r in successful) / len(successful) if successful else 0,
    }, "요약 결과")

    print_end()


if __name__ == "__main__":
    main()
