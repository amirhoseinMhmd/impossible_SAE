"""
Build a non-trivial test set of N sentences per dataset.
Every output sentence (a) is the right length, (b) contains a VBZ or VBP token
so wordHop perturbation actually does something.

Source: full BabyLM test parquet files. Two formats supported per dataset:
  - "sentences": each parquet row is one sentence (e.g. bnc_spoken)
  - "wrapped":   parquet rows are line-wrapped book pages; we join them
                 and segment with spaCy to recover sentences (e.g. gutenberg)

Random sampling with a fixed seed for reproducibility. Saves both the selected
sentences and the source row indices so the sample is auditable.

Note: 'triggers wordHop' uses the exact trigger condition from wordhop()
(via is_3rd_person_present_verb), so we filter to sentences that the
perturbation function will actually modify.
"""

import random
import json
import pandas as pd
import spacy
from pathlib import Path

# ---- config ----
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

TARGET_N = 1000
MIN_WORDS = 3
MAX_WORDS = 300
SPACY_BATCH_SIZE = 64
SEED = 42

# Per-dataset config: how to interpret the parquet rows
DATASETS = {
    "gutenberg": {
        "raw_path": DATA_DIR / "gutenberg_test_full.parquet",
        "format":   "wrapped",   # line-wrapped book pages
    },
    "bnc_spoken": {
        "raw_path": DATA_DIR / "bnc_spoken_test_full.parquet",
        "format":   "sentences", # already one sentence per row
    },
}

# Output paths (sentences + index audit)
def output_paths(name: str):
    return (
        DATA_DIR / f"{TARGET_N}_{name}_wordhop_filtered.test",
        DATA_DIR / f"{TARGET_N}_{name}_wordhop_audit.json",
    )

nlp = spacy.load("en_core_web_trf")


def is_real_sentence(text: str) -> bool:
    """Length filter + at least one alphabetic word."""
    words = text.split()
    if not (MIN_WORDS <= len(words) <= MAX_WORDS):
        return False
    if not any(any(c.isalpha() for c in w) for w in words):
        return False
    return True

def is_3rd_person_present_verb(token) -> bool:
    if token.tag_ in ['VBZ', 'VBP']:
        return True
    if token.pos_ == 'VERB':
        morph = token.morph.to_dict()
        if morph.get('Tense') == 'Pres' and morph.get('VerbForm') == 'Fin':
            return True
    return False

def triggers_wordhop(doc) -> bool:
    """A sentence triggers wordHop iff it contains at least one verb that
    wordhop() would lemmatize and mark."""
    return any(is_3rd_person_present_verb(token) for token in doc)


def load_sentences_from_parquet(raw_path: Path, fmt: str):
    """
    Return a list of sentence strings.
    For 'sentences' format: one parquet row = one sentence (just clean rows).
    For 'wrapped' format: rows are line-wrapped pages; concatenate and segment with spaCy.
    """
    df = pd.read_parquet(raw_path)
    if "text" not in df.columns:
        raise ValueError(f"{raw_path} does not have a 'text' column")

    rows = [str(t).strip() for t in df["text"].tolist() if isinstance(t, str)]
    rows = [r for r in rows if r]  # drop empty
    print(f"  Loaded {len(rows)} non-empty rows ({fmt} format)")

    if fmt == "sentences":
        return rows

    if fmt == "wrapped":
        # Join all rows with spaces; spaCy segments into sentences.
        # We process in chunks because spaCy can struggle with very long input.
        # 100k rows * ~60 chars = ~6MB of text, which we'll feed in chunks of
        # ~5000 rows to keep memory and processing reasonable.
        chunk_rows = 5000
        all_sentences = []
        for start in range(0, len(rows), chunk_rows):
            chunk = " ".join(rows[start:start + chunk_rows])
            doc = nlp(chunk)
            for sent in doc.sents:
                t = sent.text.strip()
                if t:
                    all_sentences.append(t)
            print(f"    segmented {min(start + chunk_rows, len(rows))}/{len(rows)} rows -> {len(all_sentences)} sentences so far")
        return all_sentences

    raise ValueError(f"Unknown format: {fmt}")


def collect_sentences(sentences: list[str], target_n: int, seed: int):
    """
    Shuffle the sentence list with a fixed seed, walk through and filter
    until target_n collected.

    Returns:
        selected_sentences: list of strings
        selected_positions: list of positions in the shuffled sentence list
                            (after the post-load order, not parquet row indices)
    """
    indexed = list(enumerate(sentences))
    rng = random.Random(seed)
    rng.shuffle(indexed)

    # First pass: cheap length filter
    candidate_positions = []
    candidate_texts = []
    for orig_pos, text in indexed:
        if is_real_sentence(text):
            candidate_positions.append(orig_pos)
            candidate_texts.append(text)
    print(f"  {len(candidate_texts)} pass length filter (of {len(indexed)})")

    # Second pass: spaCy POS tagging in batches; stop when we hit target_n
    selected_positions = []
    selected_texts = []

    for orig_pos, text, doc in zip(
        candidate_positions,
        candidate_texts,
        nlp.pipe(candidate_texts, batch_size=SPACY_BATCH_SIZE),
    ):
        if triggers_wordhop(doc):
            selected_positions.append(orig_pos)
            selected_texts.append(text)
            if len(selected_texts) >= target_n:
                break

    return selected_texts, selected_positions


if __name__ == "__main__":
    for name, cfg in DATASETS.items():
        print(f"\n{'=' * 60}")
        print(f"Processing {name} ({cfg['format']} format)")
        print("=" * 60)

        raw_path = cfg["raw_path"]
        if not raw_path.exists():
            print(f"  raw input not found: {raw_path}")
            continue

        sentences = load_sentences_from_parquet(raw_path, cfg["format"])
        selected, positions = collect_sentences(sentences, TARGET_N, SEED)
        print(f"  Collected {len(selected)} non-trivial sentences (seed={SEED})")

        out_path, audit_path = output_paths(name)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(selected) + "\n", encoding="utf-8")
        print(f"  Saved sentences -> {out_path}")

        audit_path.write_text(
            json.dumps({
                "seed": SEED,
                "format": cfg["format"],
                "n_total_sentences_pre_shuffle": len(sentences),
                "positions_in_shuffled_order": positions,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"  Saved audit info -> {audit_path}")