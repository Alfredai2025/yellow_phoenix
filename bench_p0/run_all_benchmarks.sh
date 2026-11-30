#!/bin/bash
# Yellow Phoenix P0 Benchmark Suite Runner

set -e
mkdir -p benchmark_results

echo ""
echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║     Yellow Phoenix P0 Benchmark Suite                              ║"
echo "║     10 scripts — run in order                                      ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo ""

SCRIPTS=(
    "benchmark_hash_direct.py"
    "benchmark_itq_hash.py"
    "benchmark_flat_array.py"
    "benchmark_ism.py"
    "benchmark_hnsw_build.py"
    "benchmark_hnsw_rerank.py"
    "benchmark_prefix_filter.py"
    "benchmark_minilm_encode.py"
    "benchmark_head_to_head.py"
    "soak_test.py"
)

for script in "${SCRIPTS[@]}"; do
    echo ""
    echo "═══════════════════════════════════════════════════════════════════════"
    echo "  Running: $script"
    echo "═══════════════════════════════════════════════════════════════════════"
    python3 "$script" || echo "  [SKIPPED or FAILED]"
done

echo ""
echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║     All benchmarks complete                                        ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
