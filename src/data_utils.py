import sys
from pathlib import Path

# utils/ lives at the repo root, one level above src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.shuffle import local_shuffle, full_shuffle
from utils.reverse import partial_reverse
from utils.hop import wordhop

from config import N_SAMPLES


def load_sentences(path, n=N_SAMPLES):
    sentences = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and len(line.split()) >= 3:
                sentences.append(line)
    return sentences[:n]


def apply_perturbation(text, mode):
    if mode == "localShuffle":
        return local_shuffle(text, window_size=3)  
    if mode == "partialReverse":
        return partial_reverse(text)
    if mode == "wordHop":
        return wordhop(text)
    if mode == "fullShuffle":
        return full_shuffle(text, seed=57)  # seed=57 matches the trained model
    raise ValueError(f"Unknown perturbation mode: {mode!r}")


def wordhop_passthrough_rate(originals, impossibles):
    """Fraction of wordHop outputs that are identical to the original (diagnostic only)."""
    unchanged = sum(1 for o, i in zip(originals, impossibles) if o == i)
    return unchanged / len(originals) if originals else 0.0
