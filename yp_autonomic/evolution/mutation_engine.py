"""
FrankenClaw Mutation Engine
Generates safe code variants for testing.

Ported 2026-12-01 from frankenclaw/evolution/mutation_engine.py into
yp_autonomic/evolution/ (user word: "port the growth stack"). Logic unchanged;
stdlib-only; no sibling imports needed fixing.
"""
import ast
import random
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass
from enum import Enum


class MutationType(Enum):
    """Types of safe mutations"""
    PARAMETER = "parameter"       # Change algorithm parameters
    ALGORITHM = "algorithm"       # Use alternative implementation
    CONCURRENCY = "concurrency"   # Adjust parallelism level
    CACHING = "caching"          # Change caching strategy


# Forbidden mutations (never allowed)
FORBIDDEN_MUTATIONS = [
    'network_access',      # Security risk
    'file_permissions',    # Could break system
    'import_changes',      # Could introduce vulnerabilities
    'infinite_loop',       # Resource exhaustion
    'system_calls',        # Security risk
]


@dataclass
class Mutation:
    """A single mutation specification"""
    mutation_type: MutationType
    description: str
    apply: Callable[[str], str]  # Function to apply mutation
    safety_level: str = "safe"   # 'safe', 'experimental'


class MutationEngine:
    """
    Generates safe code variants.

    Principles:
    - Only safe mutation types
    - No file I/O in mutations
    - No network changes
    - No infinite loops
    """

    def __init__(self):
        self.mutations: Dict[MutationType, List[Mutation]] = {
            MutationType.PARAMETER: self._parameter_mutations(),
            MutationType.ALGORITHM: self._algorithm_mutations(),
            MutationType.CONCURRENCY: self._concurrency_mutations(),
            MutationType.CACHING: self._caching_mutations(),
        }

    def _parameter_mutations(self) -> List[Mutation]:
        """Parameter change mutations"""
        return [
            Mutation(
                mutation_type=MutationType.PARAMETER,
                description="Increase batch size 2x",
                apply=lambda code: self._replace_param(code, 'batch_size',
                                                       lambda x: x * 2),
                safety_level="safe"
            ),
            Mutation(
                mutation_type=MutationType.PARAMETER,
                description="Decrease batch size 2x",
                apply=lambda code: self._replace_param(code, 'batch_size',
                                                       lambda x: max(1, x // 2)),
                safety_level="safe"
            ),
            Mutation(
                mutation_type=MutationType.PARAMETER,
                description="Increase timeout 1.5x",
                apply=lambda code: self._replace_param(code, 'timeout',
                                                       lambda x: int(x * 1.5)),
                safety_level="safe"
            ),
            Mutation(
                mutation_type=MutationType.PARAMETER,
                description="Decrease timeout 0.75x",
                apply=lambda code: self._replace_param(code, 'timeout',
                                                       lambda x: int(x * 0.75)),
                safety_level="safe"
            ),
        ]

    def _algorithm_mutations(self) -> List[Mutation]:
        """Algorithm alternative mutations"""
        return [
            Mutation(
                mutation_type=MutationType.ALGORITHM,
                description="Use list comprehension instead of loop",
                apply=self._list_comprehension_mutate,
                safety_level="safe"
            ),
            Mutation(
                mutation_type=MutationType.ALGORITHM,
                description="Use enumerate instead of range(len())",
                apply=self._enumerate_mutate,
                safety_level="safe"
            ),
            Mutation(
                mutation_type=MutationType.ALGORITHM,
                description="Use dict.get() instead of try/except KeyError",
                apply=self._dict_get_mutate,
                safety_level="safe"
            ),
        ]

    def _concurrency_mutations(self) -> List[Mutation]:
        """Concurrency level mutations"""
        return [
            Mutation(
                mutation_type=MutationType.CONCURRENCY,
                description="Double worker count",
                apply=lambda code: self._replace_param(code, 'worker_count',
                                                       lambda x: x * 2),
                safety_level="safe"
            ),
            Mutation(
                mutation_type=MutationType.CONCURRENCY,
                description="Halve worker count",
                apply=lambda code: self._replace_param(code, 'worker_count',
                                                       lambda x: max(1, x // 2)),
                safety_level="safe"
            ),
        ]

    def _caching_mutations(self) -> List[Mutation]:
        """Caching strategy mutations"""
        return [
            Mutation(
                mutation_type=MutationType.CACHING,
                description="Double cache TTL",
                apply=lambda code: self._replace_param(code, 'cache_ttl',
                                                       lambda x: x * 2),
                safety_level="safe"
            ),
            Mutation(
                mutation_type=MutationType.CACHING,
                description="Halve cache TTL",
                apply=lambda code: self._replace_param(code, 'cache_ttl',
                                                       lambda x: max(1, x // 2)),
                safety_level="safe"
            ),
        ]

    def generate_variants(self, original_code: str, num_variants: int = 10) -> List[Dict]:
        """
        Generate safe code variants.

        Returns list of variant dicts with code and mutation info.
        """
        variants = []

        # Get all available mutations
        all_mutations = []
        for mtype, mutations in self.mutations.items():
            all_mutations.extend(mutations)

        # Filter to safe mutations only
        safe_mutations = [m for m in all_mutations if m.safety_level == "safe"]

        # Generate variants
        for i in range(num_variants):
            mutation = random.choice(safe_mutations)

            try:
                mutated_code = mutation.apply(original_code)

                # Validate syntax
                if self._validate_syntax(mutated_code):
                    variants.append({
                        'id': f"var_{i}",
                        'code': mutated_code,
                        'mutation_type': mutation.mutation_type.value,
                        'description': mutation.description,
                        'original': original_code
                    })
            except Exception:
                # Skip failed mutations
                continue

        return variants

    def _validate_syntax(self, code: str) -> bool:
        """Validate Python syntax"""
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def _replace_param(self, code: str, param_name: str,
                      transform: Callable[[int], int]) -> str:
        """Replace a parameter value in code"""
        # Simple regex-based replacement
        import re

        pattern = rf"({param_name}\s*=\s*)(\d+)"

        def replace_match(match):
            prefix = match.group(1)
            old_value = int(match.group(2))
            new_value = transform(old_value)
            return f"{prefix}{new_value}"

        return re.sub(pattern, replace_match, code)

    def _list_comprehension_mutate(self, code: str) -> str:
        """Convert simple loops to list comprehensions"""
        # This is a simplified example
        # Real implementation would use AST transformation
        return code  # Placeholder

    def _enumerate_mutate(self, code: str) -> str:
        """Convert range(len()) to enumerate()"""
        import re

        # Pattern: for i in range(len(something)):
        pattern = r'for\s+(\w+)\s+in\s+range\s*\(\s*len\s*\(\s*(\w+)\s*\)\s*\)'
        replacement = r'for \1, _ in enumerate(\2)'

        return re.sub(pattern, replacement, code)

    def _dict_get_mutate(self, code: str) -> str:
        """Convert try/except KeyError to dict.get()"""
        # Simplified - real implementation would use AST
        return code

    def get_available_mutations(self) -> Dict[str, int]:
        """Get count of available mutations by type"""
        return {
            mtype.value: len(mutations)
            for mtype, mutations in self.mutations.items()
        }


# Singleton instance
_engine = None

def get_mutation_engine() -> MutationEngine:
    global _engine
    if _engine is None:
        _engine = MutationEngine()
    return _engine
