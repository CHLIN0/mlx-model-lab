#!/usr/bin/env python3
"""Generate a HuggingFace model card from benchmark results.

Usage:
    python scripts/gen-model-card.py <model-path> [--original <hf-model-id>]

Reads benchmark data from benchmarks/<model-name>/ and generates
a README.md in model-cards/<model-name>/.
"""

import argparse
import re
from pathlib import Path


def read_file(path: Path) -> str:
    if path.exists():
        return path.read_text().strip()
    return ""


def parse_performance(text: str) -> dict:
    result = {}
    for line in text.splitlines():
        if "prompt" in line.lower() or "prefill" in line.lower():
            nums = re.findall(r"[\d.]+", line)
            if nums:
                result["prefill_tps"] = nums[-1]
        if "generation" in line.lower() or "gen" in line.lower():
            nums = re.findall(r"[\d.]+", line)
            if nums:
                result["generation_tps"] = nums[-1]
    return result


def parse_perplexity(text: str) -> str:
    for line in text.splitlines():
        if "perplexity" in line.lower():
            nums = re.findall(r"[\d.]+", line)
            if nums:
                return nums[-1]
    return "N/A"


TEMPLATE = """---
license: {license}
base_model: {original}
tags:
  - mlx
  - quantized
  - apple-silicon
---

# {title}

Converted from [`{original}`](https://huggingface.co/{original}) using mlx-lm.

## Quantization Details

- **Method**: {method}
- **Bits**: {bits}
- **Group size**: 64

## Quality

| Metric | Original (bf16) | This ({bits}-bit) |
|--------|-----------------|-------------------|
| Perplexity (wikitext) | {ppl_original} | {ppl_quantized} |

## Performance (Apple M4 Pro 48GB)

| Metric | Value |
|--------|-------|
| Prefill (tok/s) | {prefill_tps} |
| Generation (tok/s) | {generation_tps} |
| Size on disk | {disk_size} |

## Usage

```python
from mlx_lm import load, generate

model, tokenizer = load("{repo_name}")
response = generate(model, tokenizer, prompt="Hello", max_tokens=100)
```

## License

Same as original model: {license}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", help="Path to converted model")
    parser.add_argument("--original", default="", help="Original HF model ID")
    parser.add_argument("--license", default="apache-2.0", help="License identifier")
    parser.add_argument("--repo-name", default="", help="Target HF repo name")
    args = parser.parse_args()

    model_name = Path(args.model_path).name
    bench_dir = Path("benchmarks") / model_name
    output_dir = Path("model-cards") / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse benchmark data
    perf = parse_performance(read_file(bench_dir / "performance.txt"))
    ppl_quantized = parse_perplexity(read_file(bench_dir / "perplexity.txt"))
    ppl_original = parse_perplexity(read_file(bench_dir / "perplexity-original.txt"))
    disk_size = (
        read_file(bench_dir / "disk-size.txt").split("\t")[0]
        if (bench_dir / "disk-size.txt").exists()
        else "N/A"
    )

    # Infer method and bits from dir name
    parts = model_name.rsplit("-", 2)
    bits = "4"
    method = "Standard"
    for p in parts:
        if p.endswith("bit"):
            bits = p.replace("bit", "")
        if p in ("awq", "dwq", "gptq", "optiq"):
            method = p.upper()

    card = TEMPLATE.format(
        title=model_name,
        original=args.original or "unknown",
        method=method,
        bits=bits,
        license=args.license,
        repo_name=args.repo_name or f"mlx-community/{model_name}",
        ppl_original=ppl_original or "N/A",
        ppl_quantized=ppl_quantized or "N/A",
        prefill_tps=perf.get("prefill_tps", "N/A"),
        generation_tps=perf.get("generation_tps", "N/A"),
        disk_size=disk_size,
    )

    output_file = output_dir / "README.md"
    output_file.write_text(card)
    print(f"Model card generated: {output_file}")
    print(f"\nTo upload:")
    print(f"  cp {output_file} {args.model_path}/README.md")
    print(f"  huggingface-cli upload mlx-community/{model_name} {args.model_path}")


if __name__ == "__main__":
    main()
