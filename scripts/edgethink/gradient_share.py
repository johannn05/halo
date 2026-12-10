#!/usr/bin/env python3
"""What share of a distillation step's gradient each category of the mix receives, for a given micro-batch size.

    python scripts/edgethink/gradient_share.py --row-stats artifacts/training_mix/mix_75_25_v3/row_stats.jsonl \\
        --batch-sizes 1 2 4 --rows-per-step 8 --max-length 8192 --out logs/gradient_share_v3.json

Halo's distillation loss is one mean over the supervised tokens of a micro-batch
(``halo/trainers/distillation/divergences.py``, ``pooled_token_mean``), and the micro-batches of an optimizer step
are averaged with equal weight. So inside a micro-batch a row weighs as many tokens as it supervises, and between
micro-batches every one weighs the same. At batch size 1 every row weighs the same whatever its length: a mix that
is 75% math by tokens is then math by its share of the rows.

This computes the expected weights by shuffling the rows of the mix into micro-batches, many times, as a trainer
without length bucketing does: per category the mean of (the category's supervised tokens in the micro-batch /
all supervised tokens in it). It also reports the padding a batch costs: the tokens of a padded micro-batch
(batch size times its longest row) against the tokens its rows hold. A simulation of random batching, not a
measurement of a run.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


def simulate(
    rows: Sequence[Mapping[str, Any]], batch_size: int, *, epochs: int = 20, seed: int = 0, max_length: int = 8192
) -> dict[str, Any]:
    """Expected per-category gradient weight and padding for one micro-batch size."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    usable = [row for row in rows if row["rendered_tokens"] <= max_length]
    if len(usable) < batch_size:
        raise ValueError("fewer rows than one micro-batch")
    categories = sorted({row["category"] for row in usable})
    weight: dict[str, float] = defaultdict(float)
    batches = padded = real = 0
    largest = 0
    rng = random.Random(seed)
    order = list(usable)
    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(order) - batch_size + 1, batch_size):
            batch = order[start : start + batch_size]
            total = sum(row["supervised_tokens"] for row in batch)
            if total <= 0:
                continue
            for row in batch:
                weight[row["category"]] += row["supervised_tokens"] / total
            longest = max(row["rendered_tokens"] for row in batch)
            padded += batch_size * longest
            real += sum(row["rendered_tokens"] for row in batch)
            largest = max(largest, batch_size * longest)
            batches += 1
    tokens = {c: sum(row["supervised_tokens"] for row in usable if row["category"] == c) for c in categories}
    counts = {c: sum(1 for row in usable if row["category"] == c) for c in categories}
    return {
        "batch_size": batch_size,
        "micro_batches_simulated": batches,
        "gradient_share": {category: weight[category] / batches for category in categories},
        "share_of_supervised_tokens": {c: tokens[c] / sum(tokens.values()) for c in categories},
        "share_of_rows": {c: counts[c] / len(usable) for c in categories},
        "padded_tokens_per_real_token": padded / real,
        "mean_padded_tokens_per_micro_batch": padded / batches,
        "largest_padded_micro_batch_tokens": largest,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--row-stats", type=Path, required=True, help="row_stats.jsonl of a finalized mix")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    with open(args.row_stats, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    result = {
        "row_stats": str(args.row_stats),
        "rows": len(rows),
        "max_length": args.max_length,
        "note": "expected values under random batching; the trainer's own batches were not recorded",
        "by_batch_size": [
            simulate(rows, size, epochs=args.epochs, seed=args.seed, max_length=args.max_length)
            for size in args.batch_sizes
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for entry in result["by_batch_size"]:
        shares = ", ".join(f"{name} {100 * value:.1f}%" for name, value in entry["gradient_share"].items())
        padding = entry["padded_tokens_per_real_token"]
        print(f"batch {entry['batch_size']}: {shares} | padded/real tokens {padding:.2f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
