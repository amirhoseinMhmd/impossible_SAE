"""Text-level analogues of the SAE lost/noise metrics (reviewer point W1).

Question: do the SAE recovery and contamination rates rank conditions and sentences
differently from simple surface measures? If they do not, the SAE view adds little
beyond text overlap.

Units are GPT-2 tokens with whitespace stripped and lowercased. All perturbations are
permutations of the Original's GPT-2 tokens (WordHop also changes verb forms and adds
markers), and decoding a permutation glues or splits words ("hasThe", "youI."), so
re-tokenizing the Perturbed string would invent differences (only ~44% of reorderings
keep their token bag that way). We therefore recover the Perturbed token sequence exactly
by parsing its string as an ordering of the Original's tokens (whitespace ignored). When
this fails (WordHop, where verbs change), we fall back to re-tokenizing; `aligned` records
which. Markers are removed, mirroring the SAE marker mask.

For n in {1, 2, 3}, per sentence and with *sets* of n-grams (as the SAE metrics use sets
of features):
  lost_n      = set(O) - set(I)
  noise_n     = set(I) - set(O)
  rec_n       = |lost_n & set(R)| / |lost_n|          (NaN if lost_n is empty)
  cont_n      = |noise_n & set(R)| / |noise_n|        (NaN if noise_n is empty)
  J_RO_n, J_RI_n = Jaccard of R with O and with I
Plus:
  novel_frac_n = share of R's n-gram set found in neither O nor I
  copy_input   = R's token sequence equals I's (verbatim copy of the input)
  closer_to_I  = J_RI_2 > J_RO_2

Unigram sets are unchanged by pure reorderings, so rec_1 / cont_1 are mostly NaN for the
shuffles; bigrams and trigrams carry order.

Outputs (results/N999_mean/):
  text_baselines.csv            one row per sentence, text metrics + layer-averaged SAE rates
  text_baselines_summary.csv    medians per condition
  text_baselines_ranking.csv    Spearman correlations: across conditions and within conditions
Run from the repository root:  python src/text_baselines.py
"""
import re
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from transformers import GPT2TokenizerFast

RESULTS = Path(os.environ.get("RESULTS_DIR", "results/N999_mean"))
DATASET_CSV = RESULTS / "dataset.csv"
MARKERS = re.compile(r"[\U0001F13F\U0001F141\U0001F142]")
NS = (1, 2, 3)
PERT_ORDER = ["wordHop", "partialReverse", "localShuffle", "fullShuffle"]

tok = GPT2TokenizerFast.from_pretrained("gpt2")


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", MARKERS.sub(" ", str(text))).strip()


def token_strings(text: str) -> list[str]:
    """GPT-2 tokens of `text`, each decoded on its own, whitespace removed, empty dropped."""
    pieces = [re.sub(r"\s+", "", tok.decode([t])) for t in tok.encode(clean(text))]
    return [p for p in pieces if p]


def units(text: str) -> list[str]:
    return [p.lower() for p in token_strings(text)]


def parse_as_permutation(target: str, bag: list[str], max_steps: int = 200_000):
    """Order the token strings in `bag` so their concatenation equals `target`
    (both without whitespace). Returns the ordered list, or None."""
    from collections import Counter
    target = re.sub(r"\s+", "", MARKERS.sub("", target))
    if sum(map(len, bag)) != len(target):
        return None
    counts = Counter(bag)
    by_first = {}
    for t in counts:
        by_first.setdefault(t[0], []).append(t)
    for c in by_first.values():
        c.sort(key=len, reverse=True)  # try longer tokens first
    out, steps = [], [0]

    def dfs(pos: int) -> bool:
        if pos == len(target):
            return True
        steps[0] += 1
        if steps[0] > max_steps:
            return False
        for t in by_first.get(target[pos], []):
            if counts[t] and target.startswith(t, pos):
                counts[t] -= 1
                out.append(t)
                if dfs(pos + len(t)):
                    return True
                out.pop()
                counts[t] += 1
        return False

    return out if dfs(0) else None


def perturbed_units(original: str, perturbed: str) -> tuple[list[str], bool]:
    seq = parse_as_permutation(perturbed, token_strings(original))
    if seq is None:
        return units(perturbed), False
    return [p.lower() for p in seq], True


def ngrams(seq: list[str], n: int) -> set[tuple]:
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}


def rate(part: set, whole: set) -> float:
    return len(part) / len(whole) if whole else np.nan


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else np.nan


def sentence_metrics(o: str, i: str, r: str) -> dict:
    uo, ur = units(o), units(r)
    ui, aligned = perturbed_units(o, i)
    row = {"aligned": float(aligned), "copy_input": float(ur == ui),
           "same_bag_OI": float(sorted(uo) == sorted(ui))}
    for n in NS:
        go, gi, gr = ngrams(uo, n), ngrams(ui, n), ngrams(ur, n)
        lost, noise = go - gi, gi - go
        row[f"n_lost_{n}"] = len(lost)
        row[f"n_noise_{n}"] = len(noise)
        row[f"rec_{n}"] = rate(lost & gr, lost)
        row[f"cont_{n}"] = rate(noise & gr, noise)
        row[f"J_RO_{n}"] = jaccard(gr, go)
        row[f"J_RI_{n}"] = jaccard(gr, gi)
        row[f"novel_frac_{n}"] = rate(gr - go - gi, gr)
    row["closer_to_I"] = float(row["J_RI_2"] > row["J_RO_2"])
    return row


def main():
    df = pd.read_csv(DATASET_CSV)
    meta = ["sentence_idx", "dataset", "perturbation", "original", "impossible", "recovered",
            "orig_wlen", "is_passthrough", "bleu_rec", "em_rec"]
    # SAE rates averaged over layers per sentence, as in the paper's Experiment 2 figures
    sae = (df.groupby(["sentence_idx", "dataset", "perturbation"])
             [["recovery_rate", "contamination_rate", "J_orig_rec"]].mean().reset_index())
    sent = df[meta].drop_duplicates(["sentence_idx", "dataset", "perturbation"])
    sent = sent.merge(sae, on=["sentence_idx", "dataset", "perturbation"])
    # WordHop is analysed on sentences the perturbation changes, as in the paper
    sent = sent[~((sent.perturbation == "wordHop") & (sent.is_passthrough == 1))]

    text = pd.DataFrame([sentence_metrics(o, i, r) for o, i, r in
                         zip(sent.original, sent.impossible, sent.recovered)], index=sent.index)
    out = pd.concat([sent.drop(columns=["original", "impossible", "recovered"]), text], axis=1)
    out.to_csv(RESULTS / "text_baselines.csv", index=False)

    # ---- per-condition summary (medians; copy/closer/same-bag are proportions)
    med_cols = ["recovery_rate", "contamination_rate", "bleu_rec",
                "rec_1", "rec_2", "rec_3", "cont_1", "cont_2", "cont_3",
                "J_RO_2", "J_RI_2", "novel_frac_1", "novel_frac_2", "n_lost_2", "n_noise_2"]
    prop_cols = ["copy_input", "closer_to_I", "aligned"]
    g = out.groupby(["dataset", "perturbation"])
    summary = pd.concat([g[med_cols].median(), g[prop_cols].mean(),
                         g.size().rename("n")], axis=1).reset_index()
    summary["perturbation"] = pd.Categorical(summary.perturbation, PERT_ORDER, ordered=True)
    summary = summary.sort_values(["dataset", "perturbation"])
    summary.to_csv(RESULTS / "text_baselines_summary.csv", index=False, float_format="%.3f")

    # ---- do text measures rank conditions like the SAE rates?
    rows = []
    pairs = [("recovery_rate", c) for c in ["rec_2", "rec_3", "bleu_rec", "J_RO_2"]] + \
            [("recovery_rate", "novel_frac_1"), ("recovery_rate", "closer_to_I")] + \
            [("contamination_rate", c) for c in ["cont_2", "cont_3", "J_RI_2", "closer_to_I",
                                                 "novel_frac_1"]]
    for sae_col, txt_col in pairs:
        s = summary[[sae_col, txt_col]].dropna()
        rho, p = spearmanr(s[sae_col], s[txt_col]) if len(s) > 2 else (np.nan, np.nan)
        rows.append({"level": "across conditions (medians)", "condition": "all",
                     "sae": sae_col, "text": txt_col, "n": len(s), "rho": rho, "p": p})
    # within each condition: per-sentence agreement
    for (ds, pt), sub in out.groupby(["dataset", "perturbation"]):
        for sae_col, txt_col in [("recovery_rate", "rec_2"), ("recovery_rate", "bleu_rec"),
                                 ("contamination_rate", "cont_2")]:
            s = sub[[sae_col, txt_col]].dropna()
            rho, p = spearmanr(s[sae_col], s[txt_col]) if len(s) > 10 else (np.nan, np.nan)
            rows.append({"level": "within condition (sentences)", "condition": f"{ds}/{pt}",
                         "sae": sae_col, "text": txt_col, "n": len(s), "rho": rho, "p": p})
    rank = pd.DataFrame(rows)
    rank.to_csv(RESULTS / "text_baselines_ranking.csv", index=False, float_format="%.3f")

    pd.set_option("display.width", 220, "display.max_columns", 40)
    print("Share of Perturbed strings parsed exactly as a reordering of the Original's tokens:")
    print(out.groupby(["dataset", "perturbation"]).aligned.mean().round(3).to_string(), "\n")
    print(summary.round(2).to_string(index=False), "\n")
    print(rank.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
