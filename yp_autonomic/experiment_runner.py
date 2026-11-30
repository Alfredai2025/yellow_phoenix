"""
🔬 Experiment Runner
Background worker that executes pending benchmark/threshold experiments.
"""
import os
import time
import logging
import json
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger("yp.autonomic.experiment_runner")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
EXPERIMENT_QUEUE = BASE_DIR / "data" / "experiment_queue.jsonl"
EXPERIMENT_QUEUE.parent.mkdir(parents=True, exist_ok=True)


class ExperimentRunner:
    """Runs pending experiments with circuit breaker protection."""

    def __init__(self):
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._max_failures = 3
        self._cooldown_seconds = 3600

    def add_experiment(self, experiment_type: str, params: Dict[str, Any]) -> int:
        """Queue a new experiment."""
        entry = {
            "id": int(time.time() * 1000),
            "type": experiment_type,
            "params": params,
            "status": "pending",
            "created_at": time.time(),
        }
        try:
            with open(EXPERIMENT_QUEUE, "a") as f:
                f.write(json.dumps(entry) + "\n")
            logger.info(f"🔬 Experiment queued: {experiment_type} (id={entry['id']})")
            return entry["id"]
        except Exception as e:
            logger.error(f"Failed to queue experiment: {e}")
            return -1

    def get_pending(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get pending experiments."""
        if not EXPERIMENT_QUEUE.exists():
            return []
        pending = []
        try:
            with open(EXPERIMENT_QUEUE, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    if entry.get("status") == "pending":
                        pending.append(entry)
                    if len(pending) >= limit:
                        break
        except Exception as e:
            logger.debug(f"Read experiment queue failed: {e}")
        return pending

    def run_pending(self, max_experiments: int = 3) -> List[Dict[str, Any]]:
        """Execute pending experiments."""
        if time.time() < self._circuit_open_until:
            logger.debug(f"Experiment circuit open until {time.ctime(self._circuit_open_until)}")
            return []

        pending = self.get_pending(limit=max_experiments)
        if not pending:
            return []

        results = []
        for exp in pending:
            result = self._run_single(exp)
            results.append(result)
            if result.get("success"):
                self._consecutive_failures = 0
            else:
                self._consecutive_failures += 1

        if self._consecutive_failures >= self._max_failures:
            self._circuit_open_until = time.time() + self._cooldown_seconds
            logger.warning(f"🚫 Experiment circuit breaker tripped. Cooling down for 1 hour.")
            self._consecutive_failures = 0

        return results

    def _run_single(self, exp: Dict[str, Any]) -> Dict[str, Any]:
        exp_type = exp.get("type", "unknown")
        params = exp.get("params", {})
        logger.info(f"🔬 Running experiment: {exp_type} (id={exp.get('id')})")

        try:
            if exp_type == "threshold_sweep":
                return self._run_threshold_sweep(params)
            elif exp_type == "benchmark":
                return self._run_benchmark(params)
            elif exp_type == "cascade_tuning":
                return self._run_cascade_tuning(params)
            elif exp_type == "capability_expansion":
                return self._run_capability_expansion(params)
            else:
                return {"success": False, "error": f"Unknown experiment type: {exp_type}", "id": exp.get("id")}
        except Exception as e:
            logger.exception(f"Experiment {exp.get('id')} failed: {e}")
            return {"success": False, "error": str(e), "id": exp.get("id")}

    def _run_threshold_sweep(self, params: Dict) -> Dict[str, Any]:
        logger.info(f"Threshold sweep: {params}")
        return {"success": True, "type": "threshold_sweep", "result": "placeholder"}

    def _run_benchmark(self, params: Dict) -> Dict[str, Any]:
        logger.info(f"Benchmark: {params}")
        return {"success": True, "type": "benchmark", "result": "placeholder"}

    def _run_cascade_tuning(self, params: Dict) -> Dict[str, Any]:
        logger.info(f"Cascade tuning: {params}")
        return {"success": True, "type": "cascade_tuning", "result": "placeholder"}

    def _run_capability_expansion(self, params: Dict) -> Dict[str, Any]:
        target_type = params.get("target_type", "unknown")
        logger.info(f"🔬 Capability expansion for: {target_type}")
        try:
            from yp_autonomic.sensors.growth import KNOWN
            KNOWN.add(target_type)
            # Persist
            state_path = BASE_DIR / "data" / "growth_state.json"
            state_path.parent.mkdir(parents=True, exist_ok=True)
            if state_path.exists():
                with open(state_path, "r") as f:
                    state = json.load(f)
            else:
                state = {}
            state["learned_types"] = sorted(set(state.get("learned_types", [])) | {target_type})
            state["updated_at"] = time.time()
            with open(state_path, "w") as f:
                json.dump(state, f, indent=2)
            return {"success": True, "type": "capability_expansion", "target_type": target_type}
        except Exception as e:
            return {"success": False, "error": str(e), "id": params.get("id")}
