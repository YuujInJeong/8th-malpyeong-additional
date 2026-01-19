"""
시나리오 베이스 클래스 - 모든 실험 시나리오의 공통 구조
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.logger import (
    print_env_info, print_step, print_step_done, print_stats,
    print_progress, print_error, print_end, TimingContext
)


@dataclass
class ScenarioConfig:
    """시나리오 설정"""
    scenario_name: str
    description: str
    data_version: str = "v2"
    max_samples: Optional[int] = None
    output_dir: str = "outputs"
    seed: int = 42


@dataclass
class ScenarioResult:
    """시나리오 결과"""
    scenario_name: str
    timestamp: str
    config: Dict
    metrics: Dict
    duration_seconds: float
    status: str = "success"
    error_message: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class BaseScenario(ABC):
    """실험 시나리오 베이스 클래스"""

    def __init__(self, config: ScenarioConfig):
        self.config = config
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(config.output_dir) / config.scenario_name / self.timestamp
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] Scenario: {config.scenario_name}")
        print(f"[INFO] Timestamp: {self.timestamp}")
        print(f"[INFO] Output dir: {self.output_dir}")

    @abstractmethod
    def setup(self):
        """실험 준비 (데이터 로드, 모델 초기화 등)"""
        pass

    @abstractmethod
    def run_experiment(self) -> Dict[str, Any]:
        """실험 실행"""
        pass

    @abstractmethod
    def evaluate(self, results: Dict) -> Dict[str, Any]:
        """결과 평가"""
        pass

    def save_results(self, result: ScenarioResult):
        """결과 저장"""
        # JSON
        result_file = self.output_dir / "result.json"
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)

        # 메트릭만 별도 저장
        metrics_file = self.output_dir / "metrics.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(result.metrics, f, ensure_ascii=False, indent=2)

        print(f"[INFO] Results saved: {result_file}")

    def run(self) -> ScenarioResult:
        """전체 시나리오 실행"""
        print_env_info()
        print_step(f"시나리오 실행: {self.config.scenario_name}", 1)

        start_time = datetime.now()

        try:
            # 준비
            print_step("Setup", 2)
            self.setup()
            print_step_done("Setup")

            # 실험 실행
            print_step("Experiment", 3)
            exp_results = self.run_experiment()
            print_step_done("Experiment")

            # 평가
            print_step("Evaluation", 4)
            metrics = self.evaluate(exp_results)
            print_step_done("Evaluation")

            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            result = ScenarioResult(
                scenario_name=self.config.scenario_name,
                timestamp=self.timestamp,
                config=asdict(self.config),
                metrics=metrics,
                duration_seconds=duration,
                status="success",
            )

        except Exception as e:
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            print_error("시나리오 실행 실패", e)

            result = ScenarioResult(
                scenario_name=self.config.scenario_name,
                timestamp=self.timestamp,
                config=asdict(self.config),
                metrics={},
                duration_seconds=duration,
                status="failed",
                error_message=str(e),
            )

        # 저장
        self.save_results(result)

        # 최종 출력
        print_stats(result.metrics, "최종 결과")
        print_end()

        return result


def load_scenario_config(config_path: str) -> ScenarioConfig:
    """설정 파일에서 시나리오 설정 로드"""
    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = json.load(f)

    return ScenarioConfig(**config_dict)
