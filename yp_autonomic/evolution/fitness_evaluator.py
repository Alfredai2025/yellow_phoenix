"""
FrankenClaw Fitness Evaluator
Tests variants and calculates fitness scores.

Ported 2026-12-01 from frankenclaw/evolution/fitness_evaluator.py into
yp_autonomic/evolution/ (user word: "port the growth stack"). Logic unchanged;
stdlib-only. The `container_result` argument now receives the result dict of
the server-native SandboxTestbed (evolution/testbed.py), which honors the same
shape the colima simulator produced (status / execution_time_ms /
memory_peak_mb).
"""
import ast
import time
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum


class TestResult(Enum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    TIMEOUT = "timeout"


@dataclass
class FitnessScore:
    """Fitness score for a variant"""
    variant_id: str
    overall_score: float  # 0.0-1.0
    correctness_score: float  # Did tests pass?
    speed_score: float  # Execution time vs baseline
    memory_score: float  # Memory efficiency
    test_results: Dict
    passed: bool
    execution_time_ms: float
    memory_peak_mb: float


class FitnessEvaluator:
    """
    Evaluates variant fitness through multi-layer testing.

    Fitness formula:
    - Correctness: 50% (must work correctly)
    - Speed: 30% (performance improvement)
    - Memory: 20% (efficiency)
    """

    def __init__(self):
        self.baseline_times: Dict[str, float] = {}
        self.baseline_memory: Dict[str, float] = {}

    def set_baseline(self, component: str, execution_time_ms: float,
                    memory_mb: float):
        """Set baseline metrics for comparison"""
        self.baseline_times[component] = execution_time_ms
        self.baseline_memory[component] = memory_mb

    def record_baseline_sample(self, component: str, execution_time_ms: float,
                               memory_mb: float):
        """2026-12-03 (cal-3): min-keeping baseline samples (cold-cache guard).

        A single baseline measured BEFORE the variants pays first-touch
        page-cache/import costs the variants never pay, so the ruler measured
        the cache, not the code (both 'increase timeout' AND 'decrease
        timeout' were promoted on that noise). The cycle now samples the
        baseline before AND after the variant runs; the honest baseline is
        the MIN across samples."""
        if component in self.baseline_times:
            self.baseline_times[component] = min(self.baseline_times[component],
                                                 execution_time_ms)
            self.baseline_memory[component] = min(self.baseline_memory[component],
                                                  memory_mb)
        else:
            self.set_baseline(component, execution_time_ms, memory_mb)

    def evaluate(self, variant_id: str, variant_code: str,
                component: str, container_result: Dict) -> FitnessScore:
        """
        Calculate fitness score from container test results.
        """
        # Layer 1: Syntax check
        syntax_ok = self._check_syntax(variant_code)
        if not syntax_ok:
            return FitnessScore(
                variant_id=variant_id,
                overall_score=0.0,
                correctness_score=0.0,
                speed_score=0.0,
                memory_score=0.0,
                test_results={'syntax': 'failed'},
                passed=False,
                execution_time_ms=0,
                memory_peak_mb=0
            )

        # Layer 2: Test results from container
        container_passed = container_result.get('status') == 'completed'
        execution_time = container_result.get('execution_time_ms', 0)
        memory_usage = container_result.get('memory_peak_mb', 0)

        # Calculate correctness score
        if container_passed:
            correctness = 1.0
        else:
            correctness = 0.0

        # Calculate speed score (capped at 2x improvement)
        baseline_time = self.baseline_times.get(component, execution_time)
        if baseline_time > 0 and execution_time > 0:
            speed_ratio = baseline_time / execution_time
            speed = min(speed_ratio, 2.0) / 2.0  # Cap at 2x, normalize to 0-1
        else:
            speed = 0.5  # Neutral if no baseline

        # Calculate memory score (capped at 2x improvement)
        baseline_mem = self.baseline_memory.get(component, memory_usage)
        if baseline_mem > 0 and memory_usage > 0:
            memory_ratio = baseline_mem / memory_usage
            memory = min(memory_ratio, 2.0) / 2.0
        else:
            memory = 0.5

        # Weighted overall score
        overall = (
            correctness * 0.50 +
            speed * 0.30 +
            memory * 0.20
        )

        return FitnessScore(
            variant_id=variant_id,
            overall_score=overall,
            correctness_score=correctness,
            speed_score=speed,
            memory_score=memory,
            test_results={
                'container_status': container_result.get('status'),
                'tests_passed': container_passed,
                'syntax': 'passed'
            },
            passed=container_passed and correctness > 0.5,
            execution_time_ms=execution_time,
            memory_peak_mb=memory_usage
        )

    def _check_syntax(self, code: str) -> bool:
        """Check Python syntax"""
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def compare_variants(self, scores: List[FitnessScore]) -> List[FitnessScore]:
        """Sort variants by fitness score"""
        return sorted(scores, key=lambda s: s.overall_score, reverse=True)

    def detect_regression(self, new_score: FitnessScore,
                         baseline_score: FitnessScore,
                         threshold: float = 0.1) -> bool:
        """
        Detect if new variant is worse than baseline.

        Returns True if regression detected.
        """
        score_drop = baseline_score.overall_score - new_score.overall_score
        return score_drop > threshold

    def get_recommendation(self, score: FitnessScore) -> str:
        """Get human-readable recommendation"""
        if score.overall_score > 0.9:
            return "Excellent - Approve for production"
        elif score.overall_score > 0.7:
            return "Good - Review and consider approval"
        elif score.overall_score > 0.5:
            return "Marginal - Needs improvement"
        else:
            return "Poor - Reject"

    def generate_report(self, scores: List[FitnessScore]) -> Dict:
        """Generate evaluation report"""
        if not scores:
            return {'error': 'No scores to report'}

        sorted_scores = self.compare_variants(scores)
        best = sorted_scores[0]
        worst = sorted_scores[-1]

        return {
            'total_variants': len(scores),
            'passed': sum(1 for s in scores if s.passed),
            'failed': sum(1 for s in scores if not s.passed),
            'best_fitness': best.overall_score,
            'best_variant': best.variant_id,
            'worst_fitness': worst.overall_score,
            'average_fitness': sum(s.overall_score for s in scores) / len(scores),
            'top_3': [
                {
                    'variant_id': s.variant_id,
                    'score': s.overall_score,
                    'passed': s.passed
                }
                for s in sorted_scores[:3]
            ]
        }


# Singleton instance
_evaluator = None

def get_fitness_evaluator() -> FitnessEvaluator:
    global _evaluator
    if _evaluator is None:
        _evaluator = FitnessEvaluator()
    return _evaluator
