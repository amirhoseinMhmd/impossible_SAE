"""Summaries and figure for the cross-lingual re-analysis (src/crosslingual_overlap.py).

Per model, language pair, pooling and layer: mean overlap of translations (J_T), of unrelated
cross-lingual pairs (J_Ux, the original baseline), of unrelated English pairs (J_Uen), of a
one-swap edit (J_S), and the rescaled translation overlap (J_T - J_Ux) / (1 - J_Ux). We report
where each profile peaks (relative depth), with a bootstrap over sentence pairs, and compare the
two models at matched relative depth (the scaling claim).

Run:  python src/crosslingual_summary.py
Outputs: results/crosslingual/summary.csv, peaks.csv, figure crosslingual_profiles.png
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/crosslingual")
MODELS = {"gemma-2-2b": 26, "gemma-2-9b": 42}
B = 1000


def load():
    frames = []
    for m, n in MODELS.items():
        p = OUT / f"overlap_{m}.csv"
        if p.exists():
            d = pd.read_csv(p)
            d["model"], d["depth"] = m, d.layer / (n - 1)
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def profile(d):
    g = d.groupby(["model", "pair", "pool", "layer", "depth"])
    s = g[["n_en", "J_T", "J_Ux", "J_Uen", "J_S", "J_T_rand", "cos_T", "cos_Ux"]].mean().reset_index()
    s["diff"] = s.J_T - s.J_Ux
    s["resc"] = s["diff"] / (1 - s.J_Ux)
    s["resc_S"] = (s.J_S - s.J_Uen) / (1 - s.J_Uen)
    s["cos_diff"] = s.cos_T - s.cos_Ux
    return s


def peaks(d, rng):
    rows = []
    for (m, pair, pool), g in d.groupby(["model", "pair", "pool"]):
        piv = {c: g.pivot_table(index="k", columns="layer", values=c) for c in ["J_T", "J_Ux"]}
        ks = piv["J_T"].index.to_numpy()
        n_l = MODELS[m]
        for name, f in [("raw J_T", lambda t, u: t),
                        ("J_T - J_Ux", lambda t, u: t - u),
                        ("rescaled", lambda t, u: (t - u) / (1 - u))]:
            def peak(sel):
                t, u = piv["J_T"].loc[sel].mean(), piv["J_Ux"].loc[sel].mean()
                return int(np.nanargmax(f(t, u).to_numpy()))
            p = peak(ks)
            bs = [peak(rng.choice(ks, len(ks))) for _ in range(B)]
            rows.append({"model": m, "pair": pair, "pool": pool, "profile": name, "peak_layer": p,
                         "peak_depth": p / (n_l - 1), "ci_lo": np.percentile(bs, 2.5) / (n_l - 1),
                         "ci_hi": np.percentile(bs, 97.5) / (n_l - 1)})
    return pd.DataFrame(rows)


def figure(s, pool="mean"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = s[s.pool == pool]
    cols = [("J_T", "J_Ux", "raw overlap (solid: translation, dotted: unrelated)"),
            ("diff", None, "translation minus unrelated"),
            ("resc", None, "rescaled: (J_T - J_U) / (1 - J_U)")]
    colors = {"en-de": "#4C72B0", "en-ru": "#55A868", "en-zh": "#C44E52"}
    styles = {"gemma-2-2b": "-", "gemma-2-9b": "--"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (c, base, title) in zip(axes, cols):
        for (m, pair), g in s.groupby(["model", "pair"]):
            ax.plot(g.depth, g[c], styles[m], color=colors[pair], label=f"{pair}, {m[-2:]}")
            if base:
                ax.plot(g.depth, g[base], ":", color=colors[pair], alpha=0.6)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("relative depth")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"crosslingual_profiles_{pool}.png", dpi=200)


def main():
    pd.set_option("display.width", 220, "display.max_columns", 30)
    d = load()
    s = profile(d)
    s.to_csv(OUT / "summary.csv", index=False, float_format="%.4f")
    pk = peaks(d, np.random.default_rng(0))
    pk.to_csv(OUT / "peaks.csv", index=False, float_format="%.3f")
    print(pk.round(2).to_string(index=False))
    for pool in ("mean", "any"):
        figure(s, pool)
    show = s[s.layer.isin([0]) | (s.depth.sub(0.5).abs() < 0.03) | (s.depth == 1)]
    print(show[["model", "pair", "pool", "layer", "n_en", "J_T", "J_Ux", "J_Uen", "J_S", "J_T_rand", "diff", "resc",
                "cos_diff"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
