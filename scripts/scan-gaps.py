#!/usr/bin/env python3
"""Scan HuggingFace for popular models missing MLX conversions.

Usage:
    python scripts/scan-gaps.py [--min-downloads 1000] [--days 14]

Checks trending models and reports which ones lack mlx-community versions.
"""

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    from huggingface_hub import HfApi, ModelFilter
except ImportError:
    print("pip install huggingface_hub")
    sys.exit(1)


def search_mlx_versions(api: HfApi, model_name: str) -> list[str]:
    """Search for existing MLX conversions of a model."""
    short_name = model_name.split("/")[-1].lower()
    results = []

    for org in ["mlx-community", "lmstudio-community", "unsloth"]:
        try:
            models = api.list_models(
                search=short_name,
                author=org,
                sort="downloads",
                direction=-1,
                limit=5,
            )
            for m in models:
                if short_name in m.id.lower():
                    results.append(m.id)
        except Exception:
            pass

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-downloads",
        type=int,
        default=1000,
        help="Minimum downloads to consider (default: 1000)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=14,
        help="Look back N days for new models (default: 14)",
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output JSON file (default: stdout)"
    )
    args = parser.parse_args()

    api = HfApi()
    cutoff = datetime.now() - timedelta(days=args.days)

    print(
        f"Scanning models from last {args.days} days with >{args.min_downloads} downloads...\n"
    )

    # Search trending text-generation models
    trending = api.list_models(
        filter=ModelFilter(task="text-generation"),
        sort="trending_score",
        direction=-1,
        limit=50,
    )

    gaps = []
    covered = []

    for model in trending:
        if model.downloads and model.downloads < args.min_downloads:
            continue

        mlx_versions = search_mlx_versions(api, model.id)

        entry = {
            "model": model.id,
            "downloads": model.downloads,
            "likes": model.likes,
            "mlx_versions": mlx_versions,
        }

        if not mlx_versions:
            gaps.append(entry)
            print(
                f"  GAP: {model.id} ({model.downloads:,} downloads, {model.likes} likes)"
            )
        else:
            covered.append(entry)
            print(f"  OK:  {model.id} → {mlx_versions[0]}")

    print(f"\n--- Summary ---")
    print(f"Checked: {len(gaps) + len(covered)}")
    print(f"Gaps:    {len(gaps)}")
    print(f"Covered: {len(covered)}")

    if args.output:
        Path(args.output).write_text(
            json.dumps(
                {
                    "scan_date": datetime.now().isoformat(),
                    "gaps": gaps,
                    "covered": covered,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        print(f"\nResults saved to {args.output}")

    if gaps:
        print(f"\n--- Top conversion targets ---")
        for g in sorted(gaps, key=lambda x: x["downloads"] or 0, reverse=True)[:10]:
            print(f"  {g['model']} — {g['downloads']:,} downloads")


if __name__ == "__main__":
    main()
