"""Prepare a Hugging Face dataset for BoethiusGPT training.

Supports two modes:
- mono:    Single text column (e.g., eulogikon/ancient-greek-texts)
- aligned: Parallel source/target columns formatted with <|src|> / <|tgt|> tokens
           (e.g., sol-r/ancient-aligned)

Outputs to data/<out-name>/:
- train.bin       (np.uint16 memmap-ready token IDs)
- val.bin         (np.uint16 memmap-ready token IDs)
- tokenizer.json  (custom byte-level BPE trained strictly on train texts)
- meta.json       (vocab size, token counts, byte counts, bytes_per_token, split info)

Examples:
    # Monolingual Ancient Greek (inspect first with inspect_data.py!)
    python scripts/prepare_data.py \
        --dataset eulogikon/ancient-greek-texts --config works \
        --mode mono --out-name eulogikon-16k --vocab-size 16384

    # Bilingual Ancient <-> English aligned pairs
    python scripts/prepare_data.py \
        --dataset sol-r/ancient-aligned \
        --mode aligned --out-name ancient-aligned-16k --vocab-size 16384
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|endoftext|>", "<|src|>", "<|tgt|>", "<|pad|>", "<|author|>", "<|genre|>", "<|text|>"]

MONO_TEXT_CANDIDATES = ("text", "content", "body", "greek", "original", "passage", "document")
SRC_CANDIDATES = ("original", "ancient", "src", "source_text", "greek", "latin", "grc", "lat", "source")
TGT_CANDIDATES = ("target", "tgt", "english", "translation", "en", "eng", "target_text", "translated")
GROUP_CANDIDATES = ("author", "author_id", "eul_aid", "author_display_string", "work_id", "work", "title", "urn")

MULTI_BLANK_RE = re.compile(r"\n{3,}")
TRAILING_WS_RE = re.compile(r"[ \t]+\n")
EULOGIKON_TEXT_RE = re.compile(r"^##\s+Text\s*$", re.MULTILINE)
MD_HEADING_RE = re.compile(r"^#{1,6}\s+.*$")


def extract_eulogikon_body(text: str) -> str:
    """Keep only the Ancient Greek body after '## Text' and drop markdown heading lines."""
    match = EULOGIKON_TEXT_RE.search(text)
    body = text[match.end() :] if match else text
    lines = [line for line in body.splitlines() if not MD_HEADING_RE.match(line.strip())]
    return "\n".join(lines)


def strip_diacritics(text: str) -> str:
    """Optional experiment helper: remove combining accents/breathings from polytonic Greek."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def clean_text(text: str, drop_diacritics: bool = False, eulogikon_cleanup: bool = False) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if eulogikon_cleanup:
        text = extract_eulogikon_body(text)
    text = unicodedata.normalize("NFC", text)
    if drop_diacritics:
        text = strip_diacritics(text)
    text = TRAILING_WS_RE.sub("\n", text)
    text = MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def pick_column(columns: list[str], explicit: str | None, candidates: tuple[str, ...], role: str) -> str:
    if explicit is not None:
        if explicit not in columns:
            raise ValueError(f"Requested {role} column {explicit!r} not in dataset columns: {columns}")
        return explicit
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    raise ValueError(
        f"Could not auto-detect {role} column from {columns}. "
        f"Run scripts/inspect_data.py first and pass --{role}-col explicitly."
    )


def pick_optional_group(columns: list[str], explicit: str | None) -> str | None:
    if explicit == "none":
        return None
    if explicit is not None:
        if explicit not in columns:
            raise ValueError(f"Requested group column {explicit!r} not in dataset columns: {columns}")
        return explicit
    lower_map = {c.lower(): c for c in columns}
    for cand in GROUP_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    return None


def is_val_key(key: str, val_frac: float, seed: int) -> bool:
    digest = hashlib.blake2b(f"{seed}:{key}".encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big") / float(1 << 64)
    return value < val_frac


def train_bpe_tokenizer(texts: list[str], vocab_size: int) -> Tokenizer:
    if vocab_size > 65535:
        raise ValueError("vocab_size must be <= 65535 to pack tokens into np.uint16")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def encode_and_write(
    docs: list[str],
    tokenizer: Tokenizer,
    eot_id: int,
    out_path: Path,
    batch_size: int = 256,
) -> tuple[int, int]:
    """Encode docs with trailing <|endoftext|> and stream uint16 IDs to disk.

    Returns (total_tokens, total_utf8_bytes).
    """
    eot_bytes = len("<|endoftext|>".encode("utf-8"))
    total_tokens = 0
    total_bytes = 0

    with out_path.open("wb") as f:
        for i in range(0, len(docs), batch_size):
            chunk = docs[i : i + batch_size]
            encodings = tokenizer.encode_batch(chunk)
            ids_list: list[int] = []
            for doc_text, enc in zip(chunk, encodings):
                ids_list.extend(enc.ids)
                ids_list.append(eot_id)
                total_bytes += len(doc_text.encode("utf-8")) + eot_bytes
            arr = np.asarray(ids_list, dtype=np.uint16)
            arr.tofile(f)
            total_tokens += arr.size

    return total_tokens, total_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare text dataset for BoethiusGPT.")
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset repo id")
    parser.add_argument("--config", default=None, help="Dataset config/subset name")
    parser.add_argument("--split", default=None, help="Dataset split name (default: first available)")
    parser.add_argument("--mode", choices=("mono", "aligned", "tagged"), required=True)
    parser.add_argument("--data-files", default=None, help="Optional local file path(s) when --dataset json")
    parser.add_argument("--out-name", required=True, help="Subdirectory name under data/")
    parser.add_argument("--text-col", default=None, help="Text column name (mono mode)")
    parser.add_argument("--src-col", default=None, help="Source text column (aligned mode)")
    parser.add_argument("--tgt-col", default=None, help="Target text column (aligned mode)")
    parser.add_argument(
        "--group-col",
        default=None,
        help="Column for author/work-level train/val split (pass 'none' to split by row)",
    )
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--max-docs", type=int, default=None, help="Optional cap for quick smoke tests")
    parser.add_argument("--tokenizer-sample", type=int, default=None, help="Cap docs used to fit BPE")
    parser.add_argument("--strip-diacritics", action="store_true", help="Strip combining accents/breathings")
    parser.add_argument(
        "--filter-lang",
        default=None,
        help="Optional case-insensitive filter on the dataset's 'language' column (e.g. 'greek' or 'latin')",
    )
    parser.add_argument(
        "--eulogikon-cleanup",
        choices=("auto", "on", "off"),
        default="auto",
        help="Strip YAML frontmatter, English intro before '## Text', and ### passage headers",
    )
    parser.add_argument(
        "--include-reverse",
        action="store_true",
        help="In aligned mode, also add reversed (<|src|> tgt <|tgt|> src) pairs for bidirectional training",
    )
    args = parser.parse_args()

    config = args.config
    if config is None:
        try:
            configs = get_dataset_config_names(args.dataset)
            if configs:
                config = configs[0]
        except Exception:
            pass

    split = args.split
    if split is None:
        try:
            splits = get_dataset_split_names(args.dataset, config)
            split = splits[0] if splits else "train"
        except Exception:
            split = "train"

    print(f"Loading {args.dataset} (config={config!r}, split={split!r})...")
    load_kwargs = {"split": split}
    if args.data_files:
        load_kwargs["data_files"] = args.data_files
        ds = load_dataset(args.dataset, **load_kwargs)
    else:
        ds = load_dataset(args.dataset, config, **load_kwargs)
    columns = list(ds.column_names)
    print(f"Found {len(ds):,} rows; columns={columns}")

    group_col = pick_optional_group(columns, args.group_col)
    if group_col:
        print(f"Splitting train/val by group column: {group_col!r} (val_frac={args.val_frac})")
    else:
        print(f"No group column selected; splitting train/val by row index (val_frac={args.val_frac})")

    if args.mode == "mono":
        text_col = pick_column(columns, args.text_col, MONO_TEXT_CANDIDATES, "text")
        print(f"Using text column: {text_col!r}")
    elif args.mode == "tagged":
        text_col = pick_column(columns, args.text_col, MONO_TEXT_CANDIDATES, "text")
        print(f"Using tagged mode: text={text_col!r}, author='author', genre='genre'")
    else:
        src_col = pick_column(columns, args.src_col, SRC_CANDIDATES, "src")
        tgt_col = pick_column(columns, args.tgt_col, TGT_CANDIDATES, "tgt")
        print(f"Using aligned columns: src={src_col!r}, tgt={tgt_col!r}")

    if args.eulogikon_cleanup == "auto":
        use_eulogikon_cleanup = "eulogikon" in args.dataset.lower()
    else:
        use_eulogikon_cleanup = args.eulogikon_cleanup == "on"
    if use_eulogikon_cleanup:
        print("Eulogikon cleanup enabled (stripping frontmatter, intro before '## Text', and markdown headings)")

    if args.filter_lang and "language" not in columns:
        raise ValueError(f"--filter-lang specified, but no 'language' column in {columns}")
    filter_lang = args.filter_lang.lower() if args.filter_lang else None
    if filter_lang:
        print(f"Filtering rows to language == {filter_lang!r}")

    train_docs: list[str] = []
    val_docs: list[str] = []
    skipped = 0

    for idx, row in enumerate(ds):
        if args.max_docs is not None and idx >= args.max_docs:
            break

        if filter_lang is not None and str(row.get("language", "")).lower() != filter_lang:
            skipped += 1
            continue

        if args.mode == "mono":
            raw = row[text_col]
            if not isinstance(raw, str):
                skipped += 1
                continue
            doc = clean_text(raw, drop_diacritics=args.strip_diacritics, eulogikon_cleanup=use_eulogikon_cleanup)
            if len(doc) < args.min_chars:
                skipped += 1
                continue
            docs_for_row = [doc]
        elif args.mode == "tagged":
            raw = row[text_col]
            if not isinstance(raw, str):
                skipped += 1
                continue
            body = clean_text(raw, drop_diacritics=args.strip_diacritics)
            if len(body) < args.min_chars:
                skipped += 1
                continue
            author = str(row.get("author") or "unknown").strip()
            genre = str(row.get("genre") or "prose").strip()
            docs_for_row = [f"<|author|>{author}<|genre|>{genre}<|text|>\n{body}"]
        else:
            raw_src = row[src_col]
            raw_tgt = row[tgt_col]
            if not isinstance(raw_src, str) or not isinstance(raw_tgt, str):
                skipped += 1
                continue
            src = clean_text(raw_src, drop_diacritics=args.strip_diacritics)
            tgt = clean_text(raw_tgt, drop_diacritics=False)
            if len(src) < args.min_chars or len(tgt) < args.min_chars:
                skipped += 1
                continue
            docs_for_row = [f"<|src|>\n{src}\n<|tgt|>\n{tgt}"]
            if args.include_reverse:
                docs_for_row.append(f"<|src|>\n{tgt}\n<|tgt|>\n{src}")

        split_key = str(row[group_col]) if group_col else str(idx)
        if is_val_key(split_key, args.val_frac, args.seed):
            val_docs.extend(docs_for_row)
        else:
            train_docs.extend(docs_for_row)

    print(f"Docs kept: train={len(train_docs):,}, val={len(val_docs):,}, skipped={skipped:,}")
    if not train_docs or not val_docs:
        raise RuntimeError("Need non-empty train and val splits. Adjust --val-frac, --min-chars, or --max-docs.")

    out_dir = Path("data") / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_texts = train_docs
    if args.tokenizer_sample is not None and len(train_docs) > args.tokenizer_sample:
        rng = np.random.default_rng(args.seed)
        chosen = rng.choice(len(train_docs), size=args.tokenizer_sample, replace=False)
        tok_texts = [train_docs[int(i)] for i in chosen]

    print(f"Training byte-level BPE tokenizer (vocab_size={args.vocab_size}) on {len(tok_texts):,} train docs...")
    tokenizer = train_bpe_tokenizer(tok_texts, args.vocab_size)
    tok_path = out_dir / "tokenizer.json"
    tokenizer.save(str(tok_path))

    special_ids = {tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS}
    eot_id = special_ids["<|endoftext|>"]
    actual_vocab_size = tokenizer.get_vocab_size()
    print(f"Saved tokenizer to {tok_path} (actual vocab_size={actual_vocab_size}, special_ids={special_ids})")

    print("Encoding train.bin and val.bin...")
    train_tokens, train_bytes = encode_and_write(train_docs, tokenizer, eot_id, out_dir / "train.bin")
    val_tokens, val_bytes = encode_and_write(val_docs, tokenizer, eot_id, out_dir / "val.bin")

    meta = {
        "dataset": args.dataset,
        "config": config,
        "split": split,
        "mode": args.mode,
        "group_col": group_col,
        "val_frac": args.val_frac,
        "seed": args.seed,
        "strip_diacritics": args.strip_diacritics,
        "include_reverse": args.include_reverse,
        "vocab_size": actual_vocab_size,
        "special_tokens": special_ids,
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_utf8_bytes": train_bytes,
        "val_utf8_bytes": val_bytes,
        "train_bytes_per_token": train_bytes / train_tokens,
        "val_bytes_per_token": val_bytes / val_tokens,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"\nDone! Saved dataset to {out_dir}\n"
        f"  train: {train_tokens:,} tokens ({train_bytes / 1e6:.2f} MB, {meta['train_bytes_per_token']:.2f} bytes/tok)\n"
        f"  val:   {val_tokens:,} tokens ({val_bytes / 1e6:.2f} MB, {meta['val_bytes_per_token']:.2f} bytes/tok)"
    )


if __name__ == "__main__":
    main()
