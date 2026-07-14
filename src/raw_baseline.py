"""Raw residual-stream cosine baseline (checkpointed).

Forwards GPT-2 small (no SAE) over Original / Perturbed / Recovered sentences,
mean-pools hidden states per layer (hidden_states[0..11] = resid_pre analogue),
computes cos(O,I) and cos(O,R) per sentence per layer. Markers are stripped,
mirroring the SAE pipeline's marker masking.

Checkpoints per chunk so it can resume across short runs.
"""
import os
import re
import glob
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, GPT2Model

CSV = "results/N999_mean/surface.csv"
DIR = "results/N999_mean"
CHUNKDIR = f"{DIR}/chunks_s250"
OUT = f"{DIR}/raw_cosine_baseline.csv"
BATCH = 32
MAXLEN = 96
CHUNK = 96
SAMPLE = 250  # stratified sample per (dataset, perturbation)

os.makedirs(CHUNKDIR, exist_ok=True)
MARKERS = re.compile(r"[\U0001F13F\U0001F141\U0001F142]")

def clean(t):
    return re.sub(r"\s+", " ", MARKERS.sub(" ", str(t))).strip()

torch.set_num_threads(8)
tok = AutoTokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token
model = GPT2Model.from_pretrained("gpt2").eval()

@torch.no_grad()
def embed(texts):
    out = np.zeros((len(texts), 12, 768), dtype=np.float32)
    for i in range(0, len(texts), BATCH):
        batch = [t if t else "." for t in texts[i:i + BATCH]]
        enc = tok(batch, return_tensors="pt", padding=True,
                  truncation=True, max_length=MAXLEN)
        hs = model(**enc, output_hidden_states=True).hidden_states
        mask = enc["attention_mask"].unsqueeze(-1).float()
        denom = mask.sum(1).clamp(min=1)
        for L in range(12):
            out[i:i + len(batch), L] = ((hs[L] * mask).sum(1) / denom).numpy()
    return out

def cos(a, b):
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return num / np.clip(den, 1e-8, None)

df = pd.read_csv(CSV)
# stratified sample, sorted by length to minimize padding waste
df = (df.groupby(["dataset", "perturbation"], group_keys=False)
        .apply(lambda g: g.sample(min(SAMPLE, len(g)), random_state=0)))
df["_len"] = df["original"].astype(str).str.len()
df = df.sort_values("_len")
done = set(os.path.basename(p)[:-4] for p in glob.glob(f"{CHUNKDIR}/*.npz"))

for (ds, pert), g in df.groupby(["dataset", "perturbation"]):
    g = g.reset_index()  # 'index' = original row id
    for start in range(0, len(g), CHUNK):
        key = f"{ds}_{pert}_{start:05d}"
        if key in done:
            continue
        sub = g.iloc[start:start + CHUNK]
        O = embed([clean(t) for t in sub["original"]])
        I = embed([clean(t) for t in sub["impossible"]])
        R = embed([clean(t) for t in sub["recovered"]])
        np.savez(f"{CHUNKDIR}/{key}.npz",
                 idx=sub["index"].values,
                 cOI=cos(O, I), cOR=cos(O, R),
                 bleu=sub["bleu_rec"].values)
        print("done", key, flush=True)

# if everything is finished, assemble the CSV
expected = sum((len(g) + CHUNK - 1) // CHUNK
               for _, g in df.groupby(["dataset", "perturbation"]))
have = len(glob.glob(f"{CHUNKDIR}/*.npz"))
print(f"chunks: {have}/{expected}", flush=True)
if have == expected:
    rows = []
    for p in sorted(glob.glob(f"{CHUNKDIR}/*.npz")):
        base = os.path.basename(p)[:-4]
        ds, pert, _ = base.rsplit("_", 2)
        z = np.load(p)
        for k in range(len(z["idx"])):
            for L in range(12):
                rows.append((ds, pert, int(z["idx"][k]), L,
                             float(z["cOI"][k, L]), float(z["cOR"][k, L]),
                             float(z["bleu"][k])))
    pd.DataFrame(rows, columns=["dataset", "perturbation", "sentence_idx",
                                "layer", "cos_OI", "cos_OR", "bleu_rec"]
                 ).to_csv(OUT, index=False)
    print("saved", OUT, flush=True)
