"""Evolution subpackage — the FrankenClaw growth stack, ported into Yellow Phoenix.

Ported 2026-12-01 from frankenclaw/evolution (Mac backup tree) per user word
"port the growth stack". The designed loop:

    mutation_engine generates safe code variants
      -> testbed runs them in isolation
      -> fitness_evaluator scores the survivors
      -> winners go to SelfModificationSandbox.propose() (never bypassed)

Server-native substitution: FrankenClaw's colima/Docker container testbed is
REPLACED by testbed.SandboxTestbed, which reuses the organism's own
SelfModificationSandbox isolation pattern (tempdir copy + syntax/import gates,
dry-run only — no VMs on the server). See testbed.py's docstring.

Stdlib-only, matching the source stack.
"""
from yp_autonomic.evolution.mutation_engine import (
    Mutation,
    MutationEngine,
    MutationType,
    get_mutation_engine,
)
from yp_autonomic.evolution.fitness_evaluator import (
    FitnessEvaluator,
    FitnessScore,
    TestResult,
    get_fitness_evaluator,
)
from yp_autonomic.evolution.testbed import SandboxTestbed

__all__ = [
    "Mutation",
    "MutationEngine",
    "MutationType",
    "get_mutation_engine",
    "FitnessEvaluator",
    "FitnessScore",
    "TestResult",
    "get_fitness_evaluator",
    "SandboxTestbed",
]
