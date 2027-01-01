"""Apply reflow_paragraphs() to an existing passages JSONL file without re-downloading.

Example:
    python scripts/reflow_corpus.py \
        --in-jsonl data/classical-en/passages_clean.jsonl \
        --out-jsonl data/classical-en/passages_reflowed.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_classical_corpus import reflow_paragraphs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix spurious mid-sentence double newlines in passages JSONL.")
    parser.add_argument("--in-jsonl", required=True)
    parser.add_argument("--out-jsonl", required=True)
    args = parser.parse_args()

    in_path = Path(args.in_jsonl)
    out_path = Path(args.out_jsonl)
    before_breaks = 0
    after_breaks = 0
    count = 0
    sample_before = sample_after = None

    with in_path.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            old_text = rec["text"]
            new_text = reflow_paragraphs(old_text)
            before_breaks += old_text.count("\n\n")
            after_breaks += new_text.count("\n\n")
            if sample_before is None and rec.get("author") == "thucydides" and old_text.count("\n\n") >= 4:
                sample_before = old_text[:320]
                sample_after = new_text[:320]
            rec["text"] = new_text
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1

    pct = 100.0 * (1.0 - after_breaks / max(before_breaks, 1))
    print(f"Reflowed {count:,} passages -> {out_path}")
    print(f"  \\n\\n breaks: {before_breaks:,} -> {after_breaks:,} ({pct:.1f}% removed)")
    if sample_before is not None:
        print(f"\nBefore (Thucydides): {sample_before!r}")
        print(f"After  (Thucydides): {sample_after!r}")


if __name__ == "__main__":
    main()
