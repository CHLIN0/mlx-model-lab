#!/usr/bin/env bash
# Upload a converted model to HuggingFace
#
# Usage:
#   ./scripts/upload.sh <model-path> <hf-repo>
#
# Examples:
#   ./scripts/upload.sh ./output/Codestral-2-22B-standard-4bit mlx-community/Codestral-2-22B-4bit

set -euo pipefail

MODEL_PATH="${1:?Usage: upload.sh <model-path> <hf-repo>}"
HF_REPO="${2:?Usage: upload.sh <model-path> <hf-repo>}"

echo "=== Upload to HuggingFace ==="
echo "Source: $MODEL_PATH"
echo "Target: $HF_REPO"
echo ""

# Check model card exists
if [ ! -f "$MODEL_PATH/README.md" ]; then
  echo "WARNING: No README.md (model card) found in $MODEL_PATH"
  echo "Run: python scripts/gen-model-card.py $MODEL_PATH"
  echo ""
  read -p "Continue without model card? [y/N] " -n 1 -r
  echo
  if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    exit 1
  fi
fi

# Check config.json exists
if [ ! -f "$MODEL_PATH/config.json" ]; then
  echo "ERROR: No config.json found. Is this a valid model directory?"
  exit 1
fi

echo "Uploading..."
huggingface-cli upload "$HF_REPO" "$MODEL_PATH" --repo-type model

echo ""
echo "=== Upload complete ==="
echo "View: https://huggingface.co/$HF_REPO"
