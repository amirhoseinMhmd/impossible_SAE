"""Stage 3 — Inter-annotator agreement between human and model categorizations."""
import argparse, json, logging, sys
from datetime import date
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd, yaml
from sklearn.metrics import cohen_kappa_score, confusion_matrix

_HERE = Path(__file__).resolve().parent
if __package__:
    from .config import MODELS, OUTPUT_DIR, load_annotations
else:
    from config import MODELS, OUTPUT_DIR, load_annotations

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)
logging.getLogger("fontTools").setLevel(logging.WARNING)

CODEBOOK = _HERE / "codebook.yaml"
KAPPA_BANDS = [(0.80, "almost perfect"), (0.60, "substantial"), (0.40, "moderate"),
               (0.20, "fair"), (0.00, "slight"), (float("-inf"), "poor / negative")]


def _load_codebook_labels():
    with open(CODEBOOK, encoding="utf-8") as f:
        cb = yaml.safe_load(f)
    return [c["label"].lower().strip() for c in cb.get("categories", [])]


def _key(row) -> str:
    return f"{row['dataset']}|{row['perturbation']}|{row['layer']}|{row['feature_index']}"


def _band(k) -> str:
    if k is None: return "n/a"
    for t, l in KAPPA_BANDS:
        if k >= t: return l
    return "poor / negative"


def _fleiss(aligned: dict, labels: list) -> float:
    from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss
    idx   = {l: i for i, l in enumerate(labels)}
    table = np.zeros((len(next(iter(aligned.values()))), len(labels)), dtype=int)
    for label_list in aligned.values():
        for i, lbl in enumerate(label_list):
            if lbl in idx: table[i, idx[lbl]] += 1
    if np.all(table.max(axis=1) == len(aligned)): return 1.0
    return float(sm_fleiss(table, method="fleiss"))



def _plot_per_model(aligned, human_key, model_slugs, label_order, out_path):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(model_slugs), figsize=(11, 4.9), squeeze=False)
    matrices = [confusion_matrix(aligned[human_key], aligned[slug], labels=label_order)
                for slug in model_slugs]
    vmax = max(cm.max() for cm in matrices)
    categories = [name.capitalize() for name in label_order]
    for ax, slug, cm in zip(axes[0], model_slugs, matrices):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        ax.set(xticks=range(len(categories)), yticks=range(len(categories)),
               xticklabels=categories, yticklabels=categories,
               xlabel="Model", ylabel="Human",
               title=slug.removeprefix("meta_").replace("llama-", "Llama-"))
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        for (i, j), count in np.ndenumerate(cm):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=12,
                    color="white" if count > vmax / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    fig.savefig(Path(out_path).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    log.info(f"Confusion matrices -> {out_path.name}")


def main(allow_missing=False, split=None, candidates=None, output_dir=OUTPUT_DIR):
    label_order = _load_codebook_labels()
    output_dir.mkdir(parents=True, exist_ok=True)
    ann = load_annotations(candidates, split)
    feature_keys = [_key(r) for _, r in ann.iterrows()]
    annotators   = {"human": {_key(r): r["category"] for _, r in ann.iterrows()}}
    log.info(f"Human: {len(feature_keys)} features")

    model_slugs = []
    for model in MODELS:
        slug = model.replace("/", "_").replace(":", "_")
        path = OUTPUT_DIR / f"labels_{slug}.csv"
        if not path.exists():
            log.warning(f"  {slug}: not found, skipping"); continue
        df = pd.read_csv(path)
        df["label"] = df["label"].str.lower().str.strip()
        annotators[slug] = {_key(r): r["label"] for _, r in df.iterrows()}
        model_slugs.append(slug)
        log.info(f"  {slug}: {len(annotators[slug])} labels")

    if not model_slugs:
        log.error("No model label files found — run stage2_fewshot.py first"); sys.exit(1)

    gaps    = {name: [k for k in feature_keys if k not in labels]
               for name, labels in annotators.items()}
    missing = {n: g for n, g in gaps.items() if g}
    if missing:
        msg = "\n".join(f"  {n}: {len(g)} missing" for n, g in missing.items())
        if not allow_missing:
            log.error(f"Coverage gaps:\n{msg}\n  Use --allow-missing to inner-join."); sys.exit(1)
        log.warning(f"Coverage gaps (inner-joining):\n{msg}")
        common = set(feature_keys)
        for labels in annotators.values(): common &= set(labels)
        feature_keys = [k for k in feature_keys if k in common]

    aligned = {name: [labels[k] for k in feature_keys] for name, labels in annotators.items()}
    n = len(feature_keys)
    log.info(f"Computing agreement on {n} features across {len(annotators)} annotators")

    report = {
        "generated": str(date.today()), "n_features": n,
        "annotators": list(annotators), "label_set": label_order,
        "cohen_kappa": {}, "pairwise_kappa": {}, "fleiss_kappa": None,
        "n_disagreements": 0, "per_feature_disagreements": [],
    }

    for slug in model_slugs:
        k = float(cohen_kappa_score(aligned["human"], aligned[slug], labels=label_order))
        report["cohen_kappa"][f"human_vs_{slug}"] = round(k, 4)
        log.info(f"  human vs {slug}: κ={k:.4f}  [{_band(k)}]")

    for a, b in combinations(model_slugs, 2):
        k = float(cohen_kappa_score(aligned[a], aligned[b], labels=label_order))
        report["pairwise_kappa"][f"{a}_vs_{b}"] = round(k, 4)
        log.info(f"  {a} vs {b}: κ={k:.4f}")

    fk = _fleiss(aligned, label_order)
    report["fleiss_kappa"] = round(fk, 4)
    log.info(f"  Fleiss' κ: {fk:.4f}")

    disagreements = [{"key": feature_keys[i],
                      "labels": {name: aligned[name][i] for name in aligned}}
                     for i in range(n)
                     if len({aligned[name][i] for name in aligned}) > 1]
    report["n_disagreements"] = len(disagreements)
    report["per_feature_disagreements"] = disagreements

    out = output_dir / "agreement_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(f"Report -> {out}")

    kappa_rows = (
        [{"perturbation": "all", "pair": k, "kappa": v, "interpretation": _band(v)}
         for k, v in {**report["cohen_kappa"], **report["pairwise_kappa"]}.items()]
        + [{"perturbation": "all", "pair": "fleiss_all", "kappa": round(fk, 4), "interpretation": _band(fk)}]
    )

    # Per-perturbation Cohen's κ (human vs each model)
    pert_col = ann["perturbation"] if "perturbation" in ann.columns else None
    if pert_col is not None:
        ann_test = ann if split is None else ann  # already filtered above
        for pert in sorted(ann_test["perturbation"].unique()):
            pert_keys = [
                _key(r) for _, r in ann_test[ann_test["perturbation"] == pert].iterrows()
            ]
            pert_keys = [k for k in pert_keys if k in set(feature_keys)]
            if not pert_keys:
                continue
            h_pert = [aligned["human"][feature_keys.index(k)] for k in pert_keys]
            for slug in model_slugs:
                m_pert = [aligned[slug][feature_keys.index(k)] for k in pert_keys]
                k_pert = float(cohen_kappa_score(h_pert, m_pert, labels=label_order))
                kappa_rows.append({
                    "perturbation": pert,
                    "pair": f"human_vs_{slug}",
                    "kappa": round(k_pert, 4),
                    "interpretation": _band(k_pert),
                })
                log.info(f"  [{pert}] human vs {slug}: κ={k_pert:.4f}  [{_band(k_pert)}]")

    kappa_csv = output_dir / "kappa_scores.csv"
    pd.DataFrame(kappa_rows).to_csv(kappa_csv, index=False)
    log.info(f"Kappa scores -> {kappa_csv}")

    _plot_per_model(aligned, "human", model_slugs, label_order,
                    output_dir / "confusion_matrix.png")

    print("\n" + "=" * 60)
    for k, v in {**report["cohen_kappa"], **report["pairwise_kappa"]}.items():
        print(f"  {k:<52} {v:.4f}  [{_band(v)}]")
    print(f"  {'fleiss (all)':<52} {fk:.4f}  [{_band(fk)}]")
    print(f"  Disagreements: {len(disagreements)}/{n}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--split", default=None,
                        help="Restrict evaluation to a split (e.g. 'test')")
    parser.add_argument("--candidates", type=Path, help="Restrict annotations to this feature selection")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    main(**vars(parser.parse_args()))
