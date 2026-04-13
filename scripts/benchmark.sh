#!/usr/bin/env bash
# Run quality and performance benchmarks on a converted model
#
# Usage:
#   ./scripts/benchmark.sh <model-path> [original-model-for-comparison]
#
# Examples:
#   ./scripts/benchmark.sh ./output/Codestral-2-22B-standard-4bit
#   ./scripts/benchmark.sh ./output/Codestral-2-22B-standard-4bit mistralai/Codestral-2-22B
#
# Outputs JSON results to benchmarks/<model-name>/

set -euo pipefail

MODEL_PATH="${1:?Usage: benchmark.sh <model-path> [original-model]}"
ORIGINAL="${2:-}"

MODEL_NAME=$(basename "$MODEL_PATH")
RESULT_DIR="./benchmarks/${MODEL_NAME}"
mkdir -p "$RESULT_DIR"

echo "=== Benchmarking: $MODEL_NAME ==="
echo "Results: $RESULT_DIR"
echo ""

# 1. Performance benchmark
echo ">>> [1/3] Performance (prefill + generation speed)..."
mlx_lm.benchmark --model "$MODEL_PATH" -p 512 -g 128 2>&1 | tee "$RESULT_DIR/performance.txt"
echo ""

# 2. Perplexity
echo ">>> [2/3] Perplexity..."
mlx_lm.perplexity --model "$MODEL_PATH" 2>&1 | tee "$RESULT_DIR/perplexity.txt"
echo ""

# 3. Perplexity of original (for comparison)
if [ -n "$ORIGINAL" ]; then
  echo ">>> [2b/3] Perplexity (original for comparison)..."
  mlx_lm.perplexity --model "$ORIGINAL" 2>&1 | tee "$RESULT_DIR/perplexity-original.txt"
  echo ""
fi

# 4. Memory usage
echo ">>> [3/3] Model size on disk..."
du -sh "$MODEL_PATH" | tee "$RESULT_DIR/disk-size.txt"
echo ""

echo "=== Benchmark complete ==="
echo "Results saved to: $RESULT_DIR/"
echo ""
echo "Next steps:"
echo "  # Optional: run eval tasks"
echo "  mlx_lm.evaluate --model $MODEL_PATH --task mmlu_pro"
echo "  mlx_lm.evaluate --model $MODEL_PATH --task humaneval"
echo ""
echo "  # Generate model card"
echo "  python scripts/gen-model-card.py $MODEL_PATH"
