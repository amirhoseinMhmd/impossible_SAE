import spacy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "mark" / "data"

from utils.hop import wordhop

nlp = spacy.load("en_core_web_trf")

MIN_WORDS = 3
MAX_WORDS = 300


def is_valid_sentence(text: str) -> bool:
    words = text.split()
    if not (MIN_WORDS <= len(words) <= MAX_WORDS):
        return False
    return True


def triggers_wordhop(text: str) -> bool:
    doc = nlp(text)
    return any(token.tag_ in ("VBZ", "VBP") for token in doc)


STANDARD_1K = {
    "gutenberg": DATA_DIR / "1k_gutenberg.test",
    "bnc_spoken": DATA_DIR / "1k_bnc_spoken.test",
}

OUTPUT_PATHS = {
    "gutenberg": DATA_DIR / "1k_gutenberg_wordhop_filtered.test",
    "bnc_spoken": DATA_DIR / "1k_bnc_spoken_wordhop_filtered.test",
}

if __name__ == "__main__":
    for dataset in ["gutenberg", "bnc_spoken"]:
        print(f"\n{'=' * 60}")
        print(f"Processing {dataset}")
        print("=" * 60)

        # Load 1K sentences
        raw = Path(STANDARD_1K[dataset]).read_text(encoding="utf-8").splitlines()
        sentences = [s.strip().strip('"') for s in raw if is_valid_sentence(s)]

        print(f"Loaded {len(sentences)} valid sentences")

        # Filter WordHop-triggering sentences
        filtered = []
        for doc, text in zip(nlp.pipe(sentences, batch_size=64), sentences):
            if any(token.tag_ in ("VBZ", "VBP") for token in doc):
                filtered.append(text)

        print(f"{len(filtered)} sentences trigger WordHop")

        # Save output
        out_path = OUTPUT_PATHS[dataset]
        out_path.write_text("\n".join(filtered) + "\n", encoding="utf-8")

        print(f"Saved → {out_path}")