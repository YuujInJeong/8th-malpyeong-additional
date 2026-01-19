"""
로깅 유틸리티 - Seraph HPC 환경에서 디버깅을 위한 강화된 로깅
"""

import os
import sys
import logging
from datetime import datetime
from typing import Optional
import torch


def setup_logger(
    name: str = "nams",
    log_file: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """로거 설정"""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 포매터
    formatter = logging.Formatter(
        '[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 콘솔 핸들러
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 파일 핸들러
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def print_env_info():
    """환경 정보 출력 - sbatch 시작 시 반드시 호출"""
    print("=" * 60)
    print("[INFO] === NAMS Experiment Environment Info ===")
    print(f"[INFO] timestamp={datetime.now().isoformat()}")
    print(f"[INFO] hostname={os.uname().nodename}")
    print(f"[INFO] pwd={os.getcwd()}")
    print(f"[INFO] python={sys.executable}")
    print(f"[INFO] python_version={sys.version}")

    # Slurm 정보
    slurm_job_id = os.environ.get('SLURM_JOB_ID', 'N/A')
    slurm_job_name = os.environ.get('SLURM_JOB_NAME', 'N/A')
    slurm_partition = os.environ.get('SLURM_JOB_PARTITION', 'N/A')
    slurm_nodelist = os.environ.get('SLURM_NODELIST', 'N/A')

    print(f"[INFO] slurm_job_id={slurm_job_id}")
    print(f"[INFO] slurm_job_name={slurm_job_name}")
    print(f"[INFO] slurm_partition={slurm_partition}")
    print(f"[INFO] slurm_nodelist={slurm_nodelist}")

    # HuggingFace 캐시 경로
    hf_home = os.environ.get('HF_HOME', '~/.cache/huggingface')
    transformers_cache = os.environ.get('TRANSFORMERS_CACHE', 'default')
    print(f"[INFO] HF_HOME={hf_home}")
    print(f"[INFO] TRANSFORMERS_CACHE={transformers_cache}")

    # CUDA 정보
    print(f"[INFO] torch_version={torch.__version__}")
    print(f"[INFO] cuda_available={torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"[INFO] cuda_version={torch.version.cuda}")
        print(f"[INFO] gpu_count={torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"[INFO] gpu_{i}_name={torch.cuda.get_device_name(i)}")
            mem_total = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"[INFO] gpu_{i}_memory={mem_total:.1f}GB")

    print("=" * 60)
    sys.stdout.flush()


def print_step(step_name: str, step_num: Optional[int] = None):
    """단계 시작 표시"""
    if step_num:
        print(f"\n[STEP {step_num}] {step_name}")
    else:
        print(f"\n[STEP] {step_name}")
    print(f"[INFO] step_start={datetime.now().isoformat()}")
    sys.stdout.flush()


def print_step_done(step_name: str, extra_info: Optional[dict] = None):
    """단계 완료 표시"""
    print(f"[DONE] {step_name}")
    print(f"[INFO] step_end={datetime.now().isoformat()}")
    if extra_info:
        for key, value in extra_info.items():
            print(f"[INFO] {key}={value}")
    sys.stdout.flush()


def print_progress(current: int, total: int, prefix: str = "Progress"):
    """진행 상황 출력"""
    percent = 100 * current / total if total > 0 else 0
    print(f"[PROGRESS] {prefix}: {current}/{total} ({percent:.1f}%)")
    sys.stdout.flush()


def print_stats(stats: dict, title: str = "Statistics"):
    """통계 정보 출력"""
    print(f"\n[STATS] === {title} ===")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"[STATS] {key}={value:.4f}")
        else:
            print(f"[STATS] {key}={value}")
    sys.stdout.flush()


def print_error(error_msg: str, exception: Optional[Exception] = None):
    """에러 출력"""
    print(f"[ERROR] {error_msg}")
    if exception:
        print(f"[ERROR] exception_type={type(exception).__name__}")
        print(f"[ERROR] exception_msg={str(exception)}")
    print(f"[ERROR] timestamp={datetime.now().isoformat()}")
    sys.stdout.flush()


def print_end():
    """실행 종료 표시"""
    print("=" * 60)
    print(f"[INFO] === Execution Completed ===")
    print(f"[INFO] end_timestamp={datetime.now().isoformat()}")
    print("=" * 60)
    sys.stdout.flush()


class TimingContext:
    """시간 측정 컨텍스트 매니저"""

    def __init__(self, name: str):
        self.name = name
        self.start_time = None

    def __enter__(self):
        self.start_time = datetime.now()
        print(f"[TIMING] {self.name} started at {self.start_time.isoformat()}")
        sys.stdout.flush()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        print(f"[TIMING] {self.name} completed in {duration:.2f} seconds")
        sys.stdout.flush()
        return False


if __name__ == "__main__":
    # 테스트
    print_env_info()
    print_step("테스트 단계", 1)
    print_progress(50, 100, "처리 중")
    print_stats({"total": 100, "processed": 50, "ratio": 0.5})
    print_step_done("테스트 단계")
    print_end()
