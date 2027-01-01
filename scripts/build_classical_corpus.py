"""Extract a clean classical/ancient English prose corpus from sedthh/gutenberg_english.

Filters by METADATA['authors'] for curated classical antiquity & late-antique /
early-medieval authors (Boethius, Plato, Aristotle, Seneca, Cicero, Epictetus,
Marcus Aurelius, Thucydides, Herodotus, Plutarch, Tacitus, Livy, Augustine, etc.),
strips Gutenberg boilerplate, and saves passage-chunked JSONL tagged with
canonical author + genre for steerable procedural dialog modeling.

Examples:
    # Fast scan of the first 6 shards (~1.8 GB streamed, no full 10.7 GB download)
    python scripts/build_classical_corpus.py --max-shards 6 --out-dir data/classical-en

    # Full scan of all 37 shards
    python scripts/build_classical_corpus.py --out-dir data/classical-en
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq

# (regex pattern matching METADATA['authors'], canonical author tag, default genre)
CLASSICAL_AUTHORS: list[tuple[str, str, str]] = [
    (r"\bboethius\b", "boethius", "dialogue"),
    (r"\bplato\b", "plato", "dialogue"),
    (r"\baristotle\b", "aristotle", "philosophy"),
    (r"\bseneca\b", "seneca", "letters"),
    (r"\bepictetus\b", "epictetus", "philosophy"),
    (r"\bmarcus aurelius\b|\bantoninus, marcus\b", "marcus_aurelius", "philosophy"),
    (r"\bcicero\b", "cicero", "rhetoric"),
    (r"\bherodotus\b", "herodotus", "history"),
    (r"\bthucydides\b", "thucydides", "history"),
    (r"\bxenophon\b", "xenophon", "history"),
    (r"\bplutarch\b", "plutarch", "history"),
    (r"\blivy\b|\blivius\b", "livy", "history"),
    (r"\btacitus\b", "tacitus", "history"),
    (r"\bcaesar, julius\b|\bjulius caesar\b|\bcaesar, caius julius\b", "caesar", "history"),
    (r"\bsuetonius\b", "suetonius", "history"),
    (r"\bsallust\b", "sallust", "history"),
    (r"\bpolybius\b", "polybius", "history"),
    (r"\bjosephus\b", "josephus", "history"),
    (r"\bappian\b", "appian", "history"),
    (r"\barrian\b", "arrian", "history"),
    (r"\bdemosthenes\b", "demosthenes", "rhetoric"),
    (r"\bisocrates\b", "isocrates", "rhetoric"),
    (r"\bquintilian\b", "quintilian", "rhetoric"),
    (r"\bpliny\b", "pliny", "letters"),
    (r"\bpausanias\b", "pausanias", "history"),
    (r"\bstrabo\b", "strabo", "history"),
    (r"\blucian\b", "lucian", "dialogue"),
    (r"\bapuleius\b", "apuleius", "fiction"),
    (r"\blucretius\b", "lucretius", "philosophy"),
    (r"\baugustine\b", "augustine", "philosophy"),
    (r"\btertullian\b", "tertullian", "philosophy"),
    (r"\bbede\b", "bede", "history"),
    (r"\beusebius\b", "eusebius", "history"),
    (r"\bprocopius\b", "procopius", "history"),
    (r"\bammianus marcellinus\b", "ammianus", "history"),
    (r"\bplotinus\b", "plotinus", "philosophy"),
    (r"\bdiogenes laertius\b", "diogenes_laertius", "history"),
    (r"\bgibbon, edward\b", "gibbon", "history"),
    (r"\bmontaigne\b", "montaigne", "essays"),
]
COMPILED_AUTHORS = [(re.compile(pat, re.IGNORECASE), tag, genre) for pat, tag, genre in CLASSICAL_AUTHORS]

SKIP_TITLE_RE = re.compile(
    r"\b(grammar|dictionary|lexicon|workbook|index to|notes on|commentary|"
    r"stories from|for boys|for girls|for children|young folks|juvenile|"
    r"study guide|questions on|annotated|outline of|primer|reader)\b",
    re.IGNORECASE,
)

BOILERPLATE_LINE_RE = re.compile(
    r"^(produced by|transcriber'?s note|e-?text prepared by|http://|https://|"
    r"\[illustration|\[footnote|note:\s+images of|copyright\s+\d|all rights reserved)",
    re.IGNORECASE,
)
BRACKET_NOTE_RE = re.compile(r"\[(?:Footnote|Illustration|Transcriber|Greek|Latin|Sidenote)[^\]]*\]", re.IGNORECASE)
INLINE_FOOTNOTE_NUM_RE = re.compile(r"\[(?:\d{1,4}|[ivxlcdm]{1,6})\]")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
TRAILING_WS_RE = re.compile(r"[ \t]+\n")


def match_author(authors_field: str) -> tuple[str, str] | None:
    if not authors_field:
        return None
    for regex, tag, genre in COMPILED_AUTHORS:
        if regex.search(authors_field):
            return tag, genre
    return None


def infer_genre(title: str, default_genre: str) -> str:
    t = title.lower()
    if any(k in t for k in ("dialogue", "republic", "symposium", "phaedo", "gorgias", "consolation", "meno", "crito")):
        return "dialogue"
    if any(k in t for k in ("epistle", "letter", "correspondence")):
        return "letters"
    if any(k in t for k in ("oration", "speech", "rhetoric", "philippic")):
        return "rhetoric"
    if any(k in t for k in ("history", "annals", "lives", "wars", "chronicle", "decline and fall", "expedition")):
        return "history"
    return default_genre


def reflow_paragraphs(text: str) -> str:
    """Merge spurious double-newline hard wraps while preserving real paragraph/turn breaks."""
    parts = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not parts:
        return ""

    sentence_end = set(".?!\"'”’—):]")
    merged: list[str] = [parts[0]]
    for nxt in parts[1:]:
        prev = merged[-1]
        starts_lower = nxt[0].islower()
        # Handle broken hyphenation across wrap: "con-\n\ntinued" -> "continued"
        if prev.endswith("-") and len(prev) >= 2 and prev[-2].isalpha() and starts_lower:
            merged[-1] = prev[:-1] + nxt
        elif (prev[-1] not in sentence_end) or starts_lower:
            merged[-1] = prev + " " + nxt
        else:
            merged.append(nxt)

    return "\n\n".join(merged)


def clean_book_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    # Remove noisy editorial brackets and footnote markers
    text = BRACKET_NOTE_RE.sub("", text)
    text = INLINE_FOOTNOTE_NUM_RE.sub("", text)

    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if BOILERPLATE_LINE_RE.match(line):
            continue
        # Skip separator bars / decorative rules
        if line and set(line) <= {"-", "_", "=", "*", ".", " "}:
            continue
        lines.append(raw_line.rstrip())

    cleaned = "\n".join(lines)
    # Unwrap hard-wrapped Gutenberg paragraphs (single newline inside prose) while preserving paragraph breaks
    paragraphs = re.split(r"\n\s*\n", cleaned)
    joined_paras: list[str] = []
    for p in paragraphs:
        p_stripped = p.strip()
        if not p_stripped:
            continue
        # Collapse single newlines to spaces so sentences flow naturally for the LM
        lines_in_p = [ln.strip() for ln in p_stripped.splitlines() if ln.strip()]
        # Skip standalone page numbers / tiny Roman numeral headers
        if len(lines_in_p) == 1 and (lines_in_p[0].isdigit() or len(lines_in_p[0]) <= 3):
            continue
        joined = " ".join(lines_in_p)
        joined = re.sub(r"\s{2,}", " ", joined)
        joined_paras.append(joined)

    out = "\n\n".join(joined_paras)
    out = reflow_paragraphs(out)
    out = TRAILING_WS_RE.sub("\n", out)
    out = MULTI_BLANK_RE.sub("\n\n", out)
    return out.strip()


def trim_front_matter(text: str) -> str:
    """Drop leading frontmatter/TOC blocks by starting after the first substantial prose paragraph."""
    paras = text.split("\n\n")
    # Search first 120 paragraphs for a real prose start (skips title pages, TOCs, publisher blurbs)
    for i, p in enumerate(paras[:120]):
        if len(p) >= 240 and ("." in p) and (p.count(" ") >= 35):
            # Ignore obvious metadata/preface notices
            low = p.lower()
            if any(bad in low for bad in ("project gutenberg", "distributed proofreading", "transcriber", "e-text")):
                continue
            return "\n\n".join(paras[i:])
    return text


def chunk_paragraphs(text: str, target_chars: int = 1800, min_chars: int = 250) -> list[str]:
    """Pack paragraphs into coherent passages (~300-450 tokens) tagged with author/genre."""
    paras = text.split("\n\n")
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for p in paras:
        if len(p) < 20:
            continue
        # Drop paragraphs that are mostly non-ASCII (e.g. long embedded Greek/Latin appendix blocks)
        ascii_ratio = sum(1 for ch in p if ord(ch) < 128) / max(len(p), 1)
        if ascii_ratio < 0.85:
            continue
        if cur_len + len(p) > target_chars and cur_len >= min_chars:
            chunks.append("\n\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2

    if cur and cur_len >= min_chars:
        chunks.append("\n\n".join(cur))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build classical English prose corpus from sedthh/gutenberg_english.")
    parser.add_argument("--out-dir", default="data/classical-en")
    parser.add_argument("--max-shards", type=int, default=8, help="Number of parquet shards to scan (0 = all 37)")
    parser.add_argument("--min-book-chars", type=int, default=15000)
    parser.add_argument("--max-words-per-author", type=int, default=4_000_000, help="Balance voices across authors")
    parser.add_argument("--include-gibbon", action="store_true", help="Include Edward Gibbon's Decline and Fall")
    parser.add_argument("--keep-cache", action="store_true", help="Keep downloaded parquet shards in HF cache")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "passages.jsonl"
    manifest_path = out_dir / "manifest.json"

    api = HfApi()
    info = api.dataset_info("sedthh/gutenberg_english")
    shards = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet"))
    if args.max_shards > 0:
        shards = shards[: args.max_shards]
    print(f"Scanning {len(shards)} shards of sedthh/gutenberg_english...")

    seen_hashes: set[str] = set()
    author_words: Counter[str] = Counter()
    genre_words: Counter[str] = Counter()
    kept_books: list[dict] = []
    total_passages = 0

    with jsonl_path.open("w", encoding="utf-8") as out_f:
        for s_idx, rfilename in enumerate(shards):
            print(f"[{s_idx + 1}/{len(shards)}] Downloading {rfilename}...", flush=True)
            local_path = hf_hub_download(
                repo_id="sedthh/gutenberg_english",
                filename=rfilename,
                repo_type="dataset",
            )
            table = pq.read_table(local_path, columns=["TEXT", "METADATA"])
            texts = table.column("TEXT").to_pylist()
            metas = table.column("METADATA").to_pylist()

            shard_matches = 0
            for raw_text, raw_meta in zip(texts, metas):
                if not raw_text or not raw_meta or len(raw_text) < args.min_book_chars:
                    continue
                try:
                    meta = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
                except Exception:
                    continue
                authors_str = str(meta.get("authors") or "")
                title = str(meta.get("title") or "").replace("\r", " ").replace("\n", " ").strip()
                if not title or SKIP_TITLE_RE.search(title):
                    continue

                matched = match_author(authors_str)
                if matched is None:
                    continue
                author_tag, default_genre = matched
                if author_tag == "gibbon" and not args.include_gibbon:
                    continue
                if author_words[author_tag] >= args.max_words_per_author:
                    continue

                # Exact content dedup across Gutenberg duplicate editions
                sig = hashlib.blake2b(f"{author_tag}:{title.lower()}".encode("utf-8"), digest_size=8).hexdigest()
                if sig in seen_hashes:
                    continue

                cleaned = trim_front_matter(clean_book_text(raw_text))
                if len(cleaned) < args.min_book_chars:
                    continue

                # Quick ASCII English check (skip untranslated Greek/Latin editions)
                sample_slice = cleaned[:20000]
                if sum(1 for c in sample_slice if ord(c) < 128) / max(len(sample_slice), 1) < 0.90:
                    continue

                genre = infer_genre(title, default_genre)
                passages = chunk_paragraphs(cleaned)
                if not passages:
                    continue

                seen_hashes.add(sig)
                book_words = 0
                for p_idx, passage in enumerate(passages):
                    w = len(passage.split())
                    if author_words[author_tag] + w > args.max_words_per_author:
                        break
                    author_words[author_tag] += w
                    genre_words[genre] += w
                    book_words += w
                    rec = {
                        "author": author_tag,
                        "genre": genre,
                        "title": title,
                        "text_id": meta.get("text_id"),
                        "passage_idx": p_idx,
                        "text": passage,
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    total_passages += 1

                if book_words > 0:
                    shard_matches += 1
                    kept_books.append({"author": author_tag, "genre": genre, "title": title, "words": book_words})

            print(
                f"  -> matched {shard_matches} books in shard | cumulative: {len(kept_books)} books, "
                f"{sum(author_words.values()):,} words, {total_passages:,} passages",
                flush=True,
            )

            if not args.keep_cache:
                try:
                    real = Path(local_path).resolve()
                    Path(local_path).unlink(missing_ok=True)
                    real.unlink(missing_ok=True)
                except Exception:
                    pass

    manifest = {
        "source": "sedthh/gutenberg_english",
        "shards_scanned": len(shards),
        "total_books": len(kept_books),
        "total_passages": total_passages,
        "total_words": sum(author_words.values()),
        "words_by_author": dict(author_words.most_common()),
        "words_by_genre": dict(genre_words.most_common()),
        "books": kept_books,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\nSaved {total_passages:,} passages ({manifest['total_words']:,} words, {len(kept_books)} books) "
        f"to {jsonl_path}\nTop authors: {author_words.most_common(12)}\nGenres: {genre_words.most_common()}"
    )


if __name__ == "__main__":
    main()
