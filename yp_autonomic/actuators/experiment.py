"""
🔧 Experiment Actuator
Wraps ExperimentRunner to execute queued experiments.
"""
import logging
from typing import Dict, Any

from yp_autonomic.actuators import Actuator
from yp_autonomic.experiment_runner import ExperimentRunner

logger = logging.getLogger("yp.autonomic.actuators.experiment")


class ExperimentActuator(Actuator):
    name = "experiment"

    def __init__(self):
        self._runner = ExperimentRunner()

    def execute(self, target: str, context: Dict[str, Any]) -> Dict[str, Any]:
        action_type = context.get("action_type", "unknown")

        if action_type == "create_experiment":
            return self._create_experiment(target, context)
        elif action_type == "run_experiment":
            return self._run_experiments(target, context)
        else:
            return {"success": False, "error": f"Unknown experiment action: {action_type}"}

    def _create_experiment(self, target: str, context: Dict) -> Dict[str, Any]:
        """Queue a new experiment."""
        try:
            exp_type = context.get("experiment_type", "capability_expansion")
            params = context.get("params", {"target_type": target})
            exp_id = self._runner.add_experiment(exp_type, params)
            return {
                "success": exp_id > 0,
                "message": f"Experiment #{exp_id} queued: {exp_type}",
                "experiment_id": exp_id,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _run_experiments(self, target: str, context: Dict) -> Dict[str, Any]:
        """Run pending experiments."""
        try:
            max_exp = context.get("max_experiments", 3)
            results = self._runner.run_pending(max_experiments=max_exp)
            successful = [r for r in results if r.get("success")]
            return {
                "success": len(successful) > 0,
                "message": f"Ran {len(results)} experiments, {len(successful)} succeeded",
                "results": results,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
