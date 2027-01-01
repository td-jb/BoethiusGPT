"""Inspect any Hugging Face dataset schema and sample rows without downloading everything.

Examples:
    python scripts/inspect_data.py --dataset eulogikon/ancient-greek-texts
    python scripts/inspect_data.py --dataset eulogikon/ancient-greek-texts --config works
    python scripts/inspect_data.py --dataset sol-r/ancient-aligned
"""

from __future__ import annotations

import argparse
from itertools import islice

from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset


def truncate(val: object, limit: int = 240) -> str:
    text = repr(val)
    if len(text) <= limit:
        return text
    return text[:limit] + f"... (len={len(str(val))})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a Hugging Face dataset schema.")
    parser.add_argument("--dataset", required=True, help="HF dataset repo id, e.g. sol-r/ancient-aligned")
    parser.add_argument("--config", default=None, help="Dataset config/subset name")
    parser.add_argument("--split", default=None, help="Split name (default: first available)")
    parser.add_argument("--rows", type=int, default=3, help="Number of sample rows to display")
    parser.add_argument("--no-streaming", action="store_true", help="Download instead of streaming")
    args = parser.parse_args()

    print(f"Dataset: {args.dataset}")
    try:
        configs = get_dataset_config_names(args.dataset)
        print(f"Configs: {configs}")
    except Exception as exc:
        configs = []
        print(f"Configs: (could not list: {exc})")

    config = args.config
    if config is None and len(configs) == 1:
        config = configs[0]
    elif config is None and len(configs) > 1:
        print(f"Multiple configs found; defaulting to {configs[0]!r}. Pass --config to choose another.")
        config = configs[0]

    try:
        splits = get_dataset_split_names(args.dataset, config)
        print(f"Splits ({config}): {splits}")
    except Exception as exc:
        splits = []
        print(f"Splits: (could not list: {exc})")

    split = args.split or (splits[0] if splits else "train")
    print(f"Loading config={config!r}, split={split!r}, streaming={not args.no_streaming}...")
    ds = load_dataset(args.dataset, config, split=split, streaming=not args.no_streaming)

    rows = list(islice(ds, args.rows))
    if not rows:
        print("No rows returned.")
        return

    print(f"\nColumns ({len(rows[0])}):")
    for k, v in rows[0].items():
        print(f"  - {k}: {type(v).__name__}")

    for i, row in enumerate(rows):
        print(f"\n--- Row {i} ---")
        for k, v in row.items():
            print(f"  {k}: {truncate(v)}")


if __name__ == "__main__":
    main()
