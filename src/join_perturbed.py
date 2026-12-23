"""Build a variant run directory in which the observer reads PartialReverse text with its tokens
joined back into text instead of separated by spaces.

partial_reverse() joins the decoded GPT-2 tokens with ' ', but every decoded token already carries
its own leading space, so re-tokenizing the Perturbed string turns tokens that follow no space in
the Original (punctuation, sentence-initial words) into different tokens (',' -> ' ,'). Only about
63-73% of the Original's exact tokens survive, against 84-89% for the shuffles, and this share
predicts layer-0 J(O,I). partial_reverse_joined() applies the identical perturbation (same seed,
marker position and token order) and joins the tokens back into text.

Only the observer's input changes. The recovery models were trained and run on the space-separated
form, so `recovered` and all text-level metrics are copied unchanged; the space-separated string is
kept as `impossible_spaced`. The other perturbations already produce joined text.

Usage (from the repository root):
    python src/join_perturbed.py                       # writes results/N999_mean_joined/surface.csv
    RESULTS_DIR=results/N999_mean_joined python src/run.py --phase features --layers all
    RESULTS_DIR=results/N999_mean_joined python src/build_dataset.py --layers all
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from keep_mask import _tokenizer, build_keep_mask
from utils.reverse import partial_reverse, partial_reverse_joined


def exact_token_share(original: str, perturbed: str) -> float:
    """Share of the Original's GPT-2 tokens (as a multiset, exact ids) present in the perturbed
    text, ignoring masked marker positions."""
    ids = _tokenizer.encode(perturbed)
    keep = build_keep_mask([_tokenizer.bos_token_id] + ids)[1:].tolist()
    pert = Counter(i for i, k in zip(ids, keep) if k)
    orig = Counter(_tokenizer.encode(original))
    return sum((orig & pert).values()) / max(sum(orig.values()), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/N999_mean")
    ap.add_argument("--out", default="results/N999_mean_joined")
    args = ap.parse_args()

    df = pd.read_csv(Path(args.src) / "surface.csv")
    pr = df["perturbation"] == "partialReverse"

    # the joined text must encode exactly the perturbation the recovery models saw
    repro = df.loc[pr, "original"].map(partial_reverse)
    n_bad = int((repro != df.loc[pr, "impossible"]).sum())
    if n_bad:
        sys.exit(f"partial_reverse no longer reproduces {n_bad} stored strings; aborting")

    df["impossible_spaced"] = df["impossible"]
    df.loc[pr, "impossible"] = df.loc[pr, "original"].map(partial_reverse_joined)

    # every PartialReverse marker must still be masked as one 3-token sequence
    n_masked = df.loc[pr, "impossible"].map(
        lambda t: int((~build_keep_mask([_tokenizer.bos_token_id] + _tokenizer.encode(t))[1:]).sum()))
    if not (n_masked == 3).all():
        sys.exit(f"marker not masked as 3 tokens in {(n_masked != 3).sum()} sentences; aborting")

    before = [exact_token_share(o, i) for o, i in zip(df.loc[pr, "original"], df.loc[pr, "impossible_spaced"])]
    after = [exact_token_share(o, i) for o, i in zip(df.loc[pr, "original"], df.loc[pr, "impossible"])]
    share = pd.DataFrame({"dataset": df.loc[pr, "dataset"], "spaced": before, "joined": after})
    print("PartialReverse exact-token share of the Original (mean):")
    print(share.groupby("dataset")[["spaced", "joined"]].mean().round(3).to_string())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "surface.csv", index=False)
    print(f"wrote {len(df)} rows ({int(pr.sum())} PartialReverse rows changed) -> {out / 'surface.csv'}")


if __name__ == "__main__":
    main()
