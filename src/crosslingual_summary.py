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

if __package__:
    from .figure_style import STYLE
else:
    from figure_style import STYLE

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
    rng_cos = np.random.default_rng(1)  # separate stream: the SAE intervals do not depend on the cosine rows
    for (m, pair, pool), g in d.groupby(["model", "pair", "pool"]):
        piv = {c: g.pivot_table(index="k", columns="layer", values=c) for c in ["J_T", "J_Ux", "cos_T", "cos_Ux"]}
        ks = piv["J_T"].index.to_numpy()
        n_l = MODELS[m]
        raw, diff, resc = (lambda t, u: t), (lambda t, u: t - u), (lambda t, u: (t - u) / (1 - u))
        for name, m_, f in [("raw J_T", "J", raw), ("J_T - J_Ux", "J", diff), ("rescaled", "J", resc),
                            ("cos_T", "cos", raw), ("cos_T - cos_Ux", "cos", diff), ("cos rescaled", "cos", resc)]:
            if m_ == "cos" and piv["cos_T"].empty:  # raw cosines exist for the mean pool only
                continue
            gen = rng_cos if m_ == "cos" else rng
            def peak(sel):
                t, u = piv[f"{m_}_T"].loc[sel].mean(), piv[f"{m_}_Ux"].loc[sel].mean()
                return int(np.nanargmax(f(t, u).to_numpy()))
            p = peak(ks)
            bs = [peak(gen.choice(ks, len(ks))) for _ in range(B)]
            rows.append({"model": m, "pair": pair, "pool": pool, "profile": name, "peak_layer": p,
                         "peak_depth": p / (n_l - 1), "ci_lo": np.percentile(bs, 2.5) / (n_l - 1),
                         "ci_hi": np.percentile(bs, 97.5) / (n_l - 1)})
    return pd.DataFrame(rows)


def scaling(d, rng):
    """Paired bootstrap (same sentence pairs in both models) of the 9B minus 2B peak of the
    rescaled translation overlap."""
    rows = []
    d = d[d.pool == "mean"]
    piv = {(m, c): d[d.model == m].pivot_table(index=["pair", "k"], columns="layer", values=c)
           for m in MODELS for c in ["J_T", "J_Ux"]}
    if not all(m in d.model.unique() for m in MODELS):
        return pd.DataFrame()

    def peak(m, pair, ks):
        t, u = piv[(m, "J_T")].loc[pair].loc[ks].mean(), piv[(m, "J_Ux")].loc[pair].loc[ks].mean()
        return ((t - u) / (1 - u)).max()

    m2, m9 = list(MODELS)
    for pair in sorted(d.pair.unique()):
        ks = np.intersect1d(piv[(m2, "J_T")].loc[pair].index, piv[(m9, "J_T")].loc[pair].index)
        bs = []
        for _ in range(B):
            sel = rng.choice(ks, len(ks))
            bs.append(peak(m9, pair, sel) - peak(m2, pair, sel))
        rows.append({"pair": pair, "peak_2b": peak(m2, pair, ks), "peak_9b": peak(m9, pair, ks),
                     "diff": peak(m9, pair, ks) - peak(m2, pair, ks),
                     "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5)})
    return pd.DataFrame(rows)


def figure(s, pool="mean"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = s[s.pool == pool]
    plt.rcParams.update(STYLE)
    cols = [("J_T", "J_Ux", "Raw overlap"),
            ("diff", None, "Translation minus unrelated"),
            ("resc", None, "Rescaled overlap")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.35))
    for ax, (c, base, title) in zip(axes, cols):
        for (m, pair), g in s.groupby(["model", "pair"]):
            ax.plot(g.depth, g[c], STYLES[m], color=COLORS[pair])
            if base:
                ax.plot(g.depth, g[base], ":", color=COLORS[pair], alpha=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Relative depth")
        ax.grid(alpha=0.25)
    fig.legend(handles=pair_handles(), loc="lower center", ncol=3, fontsize=10)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.savefig(OUT / f"crosslingual_profiles_{pool}.png", dpi=250)
    fig.savefig(OUT / f"crosslingual_profiles_{pool}.pdf")
    plt.close(fig)


COLORS = {"en-de": "#4C72B0", "en-ru": "#33815C", "en-zh": "#C44E52"}
STYLES = {"gemma-2-2b": "-", "gemma-2-9b": "--"}


def pair_handles():
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="o", linestyle="none", color=color, label=pair)
            for pair, color in COLORS.items()]


def figure_rescaled(s, pool="mean"):
    """Single panel for the main text: rescaled translation overlap by relative depth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    s = s[s.pool == pool]
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(3.55, 2.50))
    markers = {"en-de": "o", "en-ru": "^", "en-zh": "s"}
    for (m, pair), g in s.groupby(["model", "pair"]):
        # Stagger the symbols for the two models where their curves overlap.
        step = (len(g) - 1) // 5
        start = step // 2 if STYLES[m] == "-" else step
        ax.plot(g.depth, g.resc, STYLES[m], color=COLORS[pair], lw=1.4,
                marker=markers[pair], markevery=(start, step), markersize=4,
                markeredgecolor="white", markeredgewidth=.4)
    ax.set_xlabel("Relative depth", fontsize=10)
    ax.set_ylabel("Rescaled overlap", fontsize=10)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.25)
    pairs = [Line2D([], [], marker=markers[p], linestyle="none", color=c, label=p)
             for p, c in COLORS.items()]
    models = [Line2D([], [], color="0.2", linestyle=style, label=name)
              for style, name in [("-", "Gemma-2-2B"), ("--", "Gemma-2-9B")]]
    fig.legend(handles=models, fontsize=9, ncol=2, loc="upper center",
               handletextpad=.45, columnspacing=1.3, borderaxespad=.1)
    ax.legend(handles=pairs, fontsize=9, ncol=3, loc="lower center",
              handletextpad=.3, columnspacing=1.1, handlelength=.85, borderaxespad=.15)
    fig.tight_layout(rect=(0, 0, 1, .91), pad=.45)
    fig.savefig(OUT / "crosslingual_rescaled_only.png", dpi=300)
    fig.savefig(OUT / "crosslingual_rescaled_only.pdf")
    plt.close(fig)


def main():
    pd.set_option("display.width", 220, "display.max_columns", 30)
    d = load()
    s = profile(d)
    s.to_csv(OUT / "summary.csv", index=False, float_format="%.4f")
    pk = peaks(d, np.random.default_rng(0))
    pk.to_csv(OUT / "peaks.csv", index=False, float_format="%.3f")
    print(pk.round(2).to_string(index=False))
    sc = scaling(d, np.random.default_rng(0))
    sc.to_csv(OUT / "scaling.csv", index=False, float_format="%.4f")
    print(sc.round(3).to_string(index=False))
    for pool in ("mean", "any"):
        figure(s, pool)
    figure_rescaled(s)
    show = s[s.layer.isin([0]) | (s.depth.sub(0.5).abs() < 0.03) | (s.depth == 1)]
    print(show[["model", "pair", "pool", "layer", "n_en", "J_T", "J_Ux", "J_Uen", "J_S", "J_T_rand", "diff", "resc",
                "cos_diff"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
