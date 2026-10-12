"""Synonym and position controls for the depth profile of J(O, .) (reviewer point W7, Tier 3).

A single adjacent-word swap produces the same fall of feature overlap with depth as the
perturbations (Section RQ2), which the paper attributes to contextual spreading: under causal
attention a local edit changes the residuals of every later position, increasingly with depth,
and mean pooling collects these changes whether or not the edit is syntactic. Two predictions
separate this account from a syntactic one:

  1. A meaning- and syntax-preserving edit (one noun or adjective replaced by a WordNet synonym)
     should also produce the falling profile once rescaled to the per-layer chance level.
  2. The same edit placed early in the sentence should lower deep-layer overlap more than when
     placed late, because more later positions see it.

Controls per Original sentence (at least six words):
  syn1         one random NN/JJ word replaced by a single-word WordNet synonym
  syn1_early   the same, restricted to the first third of the words
  syn1_late    the same, restricted to the last third
  swap1_early  one adjacent word pair swapped within the first third
  swap1_late   the same within the last third
  swap1        one adjacent word pair swapped anywhere (as in null_baselines.py)
  other        an unrelated Original of the same dataset within two words in length (floor)

Features exactly as in the main pipeline (null_baselines.active_sets). POS tags come from spaCy
(en_core_web_trf, as for Dep-F1); synonyms from the most frequent WordNet sense of the word's lemma
(the second if the first offers none), excluding the word itself, multiword and non-alphabetic lemmas. Both the word and its synonym must be
single GPT-2 tokens, which filters rare lemmas and keeps every later token at its position.

Usage (GPU):  python src/synonym_control.py --n 300
Output: $RESULTS_DIR/synonym_control.csv (one row per sentence, control and layer) and
        $RESULTS_DIR/synonym_control_edits.csv (the edited texts)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from nltk.corpus import wordnet as wn
from transformers import GPT2TokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from null_baselines import active_sets, jaccard, pick_other
from sae_features import load_observer, load_sae
from config import RESULTS_DIR, SAE_LAYERS

POS = {"NN": wn.NOUN, "JJ": wn.ADJ}


_gpt2 = GPT2TokenizerFast.from_pretrained("gpt2")


def single_token(word):
    return len(_gpt2.encode(" " + word)) == 1


def synonym(word, lemma, pos):
    # first synset that offers a candidate, i.e. the word's most frequent sense first
    for syn in wn.synsets(lemma, pos=pos)[:2]:
        cands = [(lem.count(), lem.name()) for lem in syn.lemmas()
                 if lem.name().isalpha() and lem.name().lower() not in (word.lower(), lemma.lower())
                 and single_token(lem.name().lower())]
        if cands:
            best = max(cands)[1]
            return best.capitalize() if word[0].isupper() else best.lower()
    return None


def syn_edit(doc, words, region, rng):
    """Replace one NN/JJ word (as split by whitespace) inside `region` (word indices)."""
    # map spaCy tokens to whitespace words: only words that are a single spaCy token
    idx, pos_of = {}, {}
    char = 0
    starts = []
    for w in words:
        starts.append(char)
        char += len(w) + 1
    by_start = {t.idx: t for t in doc}
    for k, s in enumerate(starts):
        t = by_start.get(s)
        if (t is not None and len(t.text) == len(words[k]) and t.tag_ in POS
                and words[k].isalpha() and not words[k].isupper() and single_token(words[k].lower())):
            idx[k], pos_of[k] = t, POS[t.tag_]
    cands = [k for k in region if k in idx]
    rng.shuffle(cands)
    for k in cands:
        s = synonym(words[k], idx[k].lemma_, pos_of[k])
        if s:
            out = list(words)
            out[k] = s
            return out, k
    return None, None


def swap_in(words, region, rng):
    pos = [i for i in region if i + 1 < len(words) and i + 1 in region and words[i] != words[i + 1]]
    if not pos:
        return None, None
    i = int(rng.choice(pos))
    out = list(words)
    out[i], out[i + 1] = out[i + 1], out[i]
    return out, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="original sentences per dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=f"{RESULTS_DIR}/synonym_control.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    nlp = spacy.load("en_core_web_trf")

    surface = pd.read_csv(f"{RESULTS_DIR}/surface.csv", usecols=["dataset", "original"])
    observer = load_observer()
    saes = {L: load_sae(L) for L in SAE_LAYERS}
    rows, edits = [], []
    for ds, g in surface.groupby("dataset"):
        origs = [o for o in g["original"].drop_duplicates().astype(str) if len(o.split()) >= 6]
        lengths = np.array([len(o.split()) for o in origs])
        sel = rng.choice(len(origs), size=min(args.n, len(origs)), replace=False)
        for k, i in enumerate(sel):
            words = origs[i].split()
            n = len(words)
            third = max(2, n // 3)
            regions = {"all": range(n), "early": range(third), "late": range(n - third, n)}
            doc = nlp(origs[i])
            controls = {}
            for name, reg in regions.items():
                w, pos = syn_edit(doc, words, reg, rng)
                if w:
                    controls["syn1" if name == "all" else f"syn1_{name}"] = (" ".join(w), pos)
                w, pos = swap_in(words, reg, rng)
                if w:
                    controls["swap1" if name == "all" else f"swap1_{name}"] = (" ".join(w), pos)
            j = pick_other(rng, lengths, i)
            if j is not None:
                controls["other"] = (origs[j], -1)
            O = active_sets(observer, saes, origs[i])
            if O is None:
                continue
            for name, (text, pos) in controls.items():
                edits.append((ds, int(i), name, pos, n, origs[i], text))
                C = active_sets(observer, saes, text)
                if C is None:
                    continue
                for L in saes:
                    rows.append((ds, int(i), L, name, jaccard(O[L], C[L]), pos, n))
            if (k + 1) % 50 == 0:
                print(f"[{ds}] {k + 1}/{len(sel)}", flush=True)
                pd.DataFrame(rows, columns=COLS).to_csv(args.out, index=False)
    pd.DataFrame(rows, columns=COLS).to_csv(args.out, index=False)
    pd.DataFrame(edits, columns=["dataset", "orig_id", "control", "edit_pos", "orig_wlen", "original", "edited"]
                 ).to_csv(args.out.replace(".csv", "_edits.csv"), index=False)
    summarize(args.out)


COLS = ["dataset", "orig_id", "layer", "control", "J", "edit_pos", "orig_wlen"]


def summarize(path):
    df = pd.read_csv(path)
    j0 = df[df.control == "other"].groupby(["dataset", "layer"]).J.mean().rename("J0")
    m = df[df.control != "other"].groupby(["dataset", "control", "layer"]).J.mean().reset_index()
    m = m.join(j0, on=["dataset", "layer"])
    m["J_resc"] = (m.J - m.J0) / (1 - m.J0)
    m.to_csv(path.replace(".csv", "_summary.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    print(m.pivot_table(index=["dataset", "control"], columns="layer", values="J_resc").round(2).to_string())
    print("\nsentences per control:", df[df.layer == 0].groupby(["dataset", "control"]).size().to_dict())
    paired(df.join(j0, on=["dataset", "layer"]), path)


def paired(df, path, B=2000):
    """Paired contrasts on rescaled J with bootstrap intervals over sentences: the fall from the
    first to the last layer, early vs late edits, and swaps vs synonyms."""
    rng = np.random.default_rng(0)
    df["R"] = (df.J - df.J0) / (1 - df.J0)
    p = df.pivot_table(index=["dataset", "orig_id", "control"], columns="layer", values="R")
    first, last = p.columns.min(), p.columns.max()
    p["drop"] = p[first] - p[last]
    rows = []

    def add(ds, name, x):
        x = np.asarray(x, dtype=float)
        bs = [rng.choice(x, len(x)).mean() for _ in range(B)]
        rows.append({"dataset": ds, "contrast": name, "mean": x.mean(), "ci_lo": np.percentile(bs, 2.5),
                     "ci_hi": np.percentile(bs, 97.5), "n": len(x)})

    for ds, q in p.groupby(level="dataset"):
        q = q.droplevel("dataset")
        get = lambda c: q.xs(c, level="control")
        for c in ("swap1", "syn1"):
            add(ds, f"{c}: first minus last layer", get(c)["drop"])
            e, l = get(f"{c}_early"), get(f"{c}_late")
            ids = e.index.intersection(l.index)
            add(ds, f"{c}: late minus early, last layer", l.loc[ids, last] - e.loc[ids, last])
            add(ds, f"{c}: late minus early, first layer", l.loc[ids, first] - e.loc[ids, first])
        s, y = get("swap1"), get("syn1")
        ids = s.index.intersection(y.index)
        add(ds, "fall of swap1 minus fall of syn1", s.loc[ids, "drop"] - y.loc[ids, "drop"])
    out = pd.DataFrame(rows)
    out.to_csv(path.replace(".csv", "_paired.csv"), index=False, float_format="%.4f")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--summarize":
        summarize(sys.argv[2] if len(sys.argv) > 2 else f"{RESULTS_DIR}/synonym_control.csv")
    else:
        main()
