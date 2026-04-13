#!/usr/bin/env bash
# Convert a HuggingFace model to MLX format with quantization
#
# Usage:
#   ./scripts/convert.sh <hf-model-id> <bits> [method]
#
# Examples:
#   ./scripts/convert.sh mistralai/Codestral-2-22B 4
#   ./scripts/convert.sh mistralai/Codestral-2-22B 4 dwq
#   ./scripts/convert.sh mistralai/Codestral-2-22B 8
#
# Methods: standard (default), awq, dwq, gptq

set -euo pipefail

MODEL="${1:?Usage: convert.sh <hf-model-id> <bits> [method]}"
BITS="${2:?Usage: convert.sh <hf-model-id> <bits> [method]}"
METHOD="${3:-standard}"

# Derive output name from model id
MODEL_NAME=$(echo "$MODEL" | sed 's|/|-|g')
OUTPUT_DIR="./output/${MODEL_NAME}-${METHOD}-${BITS}bit"

echo "=== MLX Conversion ==="
echo "Model:  $MODEL"
echo "Bits:   $BITS"
echo "Method: $METHOD"
echo "Output: $OUTPUT_DIR"
echo ""

case "$METHOD" in
  standard)
    echo ">>> Running standard quantization..."
    mlx_lm.convert \
      --model "$MODEL" \
      --mlx-path "$OUTPUT_DIR" \
      --quantize \
      --q-bits "$BITS" \
      --q-group-size 64
    ;;
  awq)
    echo ">>> Running AWQ quantization..."
    mlx_lm.awq \
      --model "$MODEL" \
      --mlx-path "$OUTPUT_DIR" \
      --bits "$BITS"
    ;;
  dwq)
    echo ">>> Running DWQ quantization..."
    mlx_lm.dwq \
      --model "$MODEL" \
      --mlx-path "$OUTPUT_DIR" \
      --bits "$BITS" \
      --num-samples 1024
    ;;
  gptq)
    echo ">>> Running GPTQ quantization..."
    mlx_lm.gptq \
      --model "$MODEL" \
      --mlx-path "$OUTPUT_DIR" \
      --bits "$BITS"
    ;;
  *)
    echo "Unknown method: $METHOD"
    echo "Available: standard, awq, dwq, gptq"
    exit 1
    ;;
esac

echo ""
echo "=== Conversion complete ==="
echo "Output: $OUTPUT_DIR"
echo "Size:   $(du -sh "$OUTPUT_DIR" | cut -f1)"
echo ""
echo "Next steps:"
echo "  ./scripts/benchmark.sh $OUTPUT_DIR"
