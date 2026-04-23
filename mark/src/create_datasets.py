# create gutenberg and bnc_spoken datasets of 1000 sentences each that trigger wordHop
# first find all sentences in the full raw files that trigger wordHop, then add to the standard 1K until we reach 1000 total

import spacy
import random
from pathlib import Path

nlp = spacy.load("en_core_web_trf")
random.seed(42)

TARGET = 1000 # target N sentences for dataset
MIN_WORDS = 3    
MAX_WORDS = 300   

def is_real_sentence(sent):
    """
    Filter out non-sentence fragments common in Gutenberg/BNC raw files.
    A real sentence should:
    - have a verb 
    - be within word length bounds
    """
    text = sent.text.strip()
    words = text.split()
    if not (MIN_WORDS <= len(words) <= MAX_WORDS):
        return False
    # Must contain at least one verb
    if not any(token.pos_ == "VERB" for token in sent):
        return False
    return True

def triggers_wordhop(sent):
    """wordHop fires on sentences with 3rd-person present finite verbs."""
    return any(token.tag_ in ("VBZ", "VBP") for token in sent)

def extract_sentences(path, needed=None, batch_size=32):
    """
    Read raw text, segment into proper sentences using spaCy,
    return (all_sentences, triggering_sentences) as plain strings.
    """
    print(f"  Reading {path}...")
    text = Path(path).read_text(encoding="utf-8", errors="ignore")

    # Process in chunks to avoid memory issues with very large files
    chunks = [c.strip() for c in text.split("\n\n") if c.strip()]

    all_sents = []
    triggering_sents = []

    print(f"  Segmenting {len(chunks)} paragraphs...")
    for doc in nlp.pipe(chunks, batch_size=batch_size):
        for sent in doc.sents:
            if not is_real_sentence(sent):
                continue
            sent_text = sent.text.strip()
            all_sents.append(sent_text)
            if triggers_wordhop(sent):
                triggering_sents.append(sent_text)

                # stop once enough found (+ buffer)
                if needed is not None and len(triggering_sents) >= needed:
                    print(f"  Reached target of {needed} triggering sentences, stopping early.")
                    return all_sents, triggering_sents

    print(f"  Found {len(all_sents)} valid sentences, "
          f"{len(triggering_sents)} trigger wordHop "
          f"({100*len(triggering_sents)/max(len(all_sents),1):.1f}%)")
    return all_sents, triggering_sents


# Paths — adjust if needed
STANDARD_1K = {
    "gutenberg":  "../data/1k_gutenberg.test",
    "bnc_spoken": "../data/1k_bnc_spoken.test",
}
FULL_RAW = {
    "gutenberg":  "../data/gutenberg.test",
    "bnc_spoken": "../data/bnc_spoken.test",
}
OUT_PATHS = {
    "gutenberg":  "../data/1k_gutenberg_wordhop_nontrivial.test",
    "bnc_spoken": "../data/1k_bnc_spoken_wordhop_nontrivial.test",
}

FILTERED_ONLY_PATHS = {
    "gutenberg": "../data/1k_gutenberg_wordhop_filtered.test",
    "bnc_spoken": "../data/1k_bnc_spoken_wordhop_filtered.test",
}

if __name__ == "__main__":
    for dataset in ["gutenberg", "bnc_spoken"]:
        print(f"\n{'='*60}")
        print(f"Processing {dataset}")
        print('='*60)

        # Step 1: get non-trivial sentences from the standard 1K file
        # These are already single sentences, just check VBZ/VBP
        print("  Processing standard 1K file...")
        standard_raw = Path(STANDARD_1K[dataset]).read_text(encoding="utf-8").splitlines()
        standard_sents = [l.strip().strip('"') for l in standard_raw
                        if MIN_WORDS <= len(l.split()) <= MAX_WORDS]

        # Run through spaCy in one batch for POS tagging
        from_standard = []
        standard_docs = list(nlp.pipe(standard_sents, batch_size=64))
        for text, doc in zip(standard_sents, standard_docs):
            if any(token.tag_ in ("VBZ", "VBP") for token in doc):
                from_standard.append(text)

        print(f"  {len(from_standard)}/{len(standard_sents)} non-trivial in standard 1K")

        # save filtered standard 1K (only sentences where wordHop fires)
        Path(FILTERED_ONLY_PATHS[dataset]).write_text(
            "\n".join(from_standard) + "\n",
            encoding="utf-8"
        )

        print(
            f"  Saved filtered-only set ({len(from_standard)} sentences) "
            f"to {FILTERED_ONLY_PATHS[dataset]}"
        )

        # Step 2: extract proper sentences from full raw file
        needed = TARGET - len(from_standard)
        print(f"  Need {needed} more sentences from full corpus...")

        standard_set = set(standard_sents)  # dedup
        _, full_triggering = extract_sentences(FULL_RAW[dataset], needed=needed * 3)

        # Remove any overlap with standard 1K
        supplementary_pool = [s for s in full_triggering if s not in standard_set]
        print(f"  {len(supplementary_pool)} unique supplementary candidates available")

        if len(supplementary_pool) < needed:
            print(f"  WARNING: only {len(supplementary_pool)} available, need {needed}. "
                f"Final set will have {len(from_standard) + len(supplementary_pool)} sentences.")

        supplementary = random.sample(supplementary_pool, min(needed, len(supplementary_pool)))

        # Step 3: combine, shuffle, save
        final = from_standard + supplementary
        random.shuffle(final)

        Path(OUT_PATHS[dataset]).write_text("\n".join(final) + "\n", encoding="utf-8")

        print(f"\n  DONE: {len(final)} sentences saved to {OUT_PATHS[dataset]}")
        print(f"  Composition: {len(from_standard)} from standard 1K, "
            f"{len(supplementary)} from full corpus")
        print(f"  Sentence length range: "
            f"{min(len(s.split()) for s in final)}–{max(len(s.split()) for s in final)} words")