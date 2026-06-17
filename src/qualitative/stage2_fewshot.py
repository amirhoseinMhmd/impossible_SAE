"""Stage 3 (few-shot) — categorize test features using labeled shot examples.

Reads the shot/test split from the 'split' column in human_annotations.csv.
Builds a static few-shot prefix from the shot features (raw activation examples
+ human label), then classifies each test feature using that prefix.

Only test features are written to labels_{slug}.csv.
Run stage 4 with --split test to restrict κ computation to the test set.

Usage (from repo root):
    python src/qualitative/stage3_fewshot.py
    python src/qualitative/stage3_fewshot.py --model meta/llama-3.3-70b-instruct
"""
import argparse, json, logging, sys, time
from pathlib import Path
import pandas as pd, yaml

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from config import ANNOTATIONS, MODELS, N_EXAMPLES, OUTPUT_DIR, CACHE_DIR, MAX_LABEL_RETRIES
from _llm import model_slug, parse_template, call_llm, make_client, load_existing, append_rows

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

PROMPT   = _HERE / "assign_fewshot.txt"
CODEBOOK = _HERE / "codebook.yaml"
FALLBACK = "artifact"
N_SHOT_EXAMPLES = 5   # activation examples shown per shot (keeps prompt manageable)


def _load_codebook():
    with open(CODEBOOK, encoding="utf-8") as f:
        cb = yaml.safe_load(f)
    cats = cb.get("categories", [])
    for c in cats:
        c["label"] = c["label"].lower().strip()
    return cats


def _format_examples(examples: list[dict], n: int) -> str:
    lines = []
    for i, ex in enumerate(examples[:n], 1):
        parts = [f"<<{t.replace(chr(10), ' ')}>>" if j == ex["max_token_index"]
                 else t.replace("\n", " ")
                 for j, t in enumerate(ex["tokens"])]
        lines += [f"[{i}] (peak {ex['max_value']:.2f})", "".join(parts).strip(), ""]
    return "\n".join(lines).strip()


def _parse_label(text: str, valid_labels: set) -> str | None:
    cleaned = text.strip().rstrip(".,:;").lower()
    if cleaned in valid_labels:
        return cleaned
    for lbl in sorted(valid_labels, key=len, reverse=True):
        if lbl in cleaned:
            return lbl
    return None


def _build_shot_block(ann: pd.DataFrame, entries: dict, n_ex: int) -> str:
    """Build labeled shot examples block sorted by category.

    Uses one representative entry per unique (layer, feature_index) pair.
    """
    shots = (ann[ann["split"] == "shot"]
             .drop_duplicates(["layer", "feature_index"])
             .sort_values("category"))

    lines = []
    for _, row in shots.iterrows():
        layer, feat = int(row["layer"]), int(row["feature_index"])
        cat = row["category"].lower().strip()

        # Find any entry for this (layer, feat) in the examples dict
        entry = next(
            (e for e in entries.values()
             if e["layer"] == layer and e["feature_index"] == feat
             and e.get("examples")),
            None,
        )
        if entry is None:
            log.warning(f"  Shot L{layer}/F{feat} — no examples found, skipping")
            continue

        block = _format_examples(entry["examples"], n_ex)
        lines.append(f"[Shot — category: {cat}]")
        lines.append(block)
        lines.append("")

    return "\n".join(lines).strip()


def main(single_model=None):
    if hasattr(sys.stdout, "reconfigure"):
        try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass

    models = [single_model] if single_model else MODELS

    codebook     = _load_codebook()
    valid_labels = {c["label"] for c in codebook}
    scheme_block = "\n".join(
        f"{c['label']}: {c['definition']}  [e.g. {c['example']}]"
        for c in codebook
    )
    log.info(f"Codebook: {sorted(valid_labels)}")

    examples_path = OUTPUT_DIR / "feature_examples.json"
    if not examples_path.exists():
        log.error("feature_examples.json not found — run stage1_fetch.py first")
        sys.exit(1)

    entries = json.loads(examples_path.read_text(encoding="utf-8"))
    ann     = pd.read_csv(ANNOTATIONS)

    if "split" not in ann.columns:
        log.error("No 'split' column in human_annotations.csv — add shot/test labels first")
        sys.exit(1)

    n_shots = (ann["split"] == "shot").sum()
    n_test  = (ann["split"] == "test").sum()
    log.info(f"Split: {n_shots} shot rows | {n_test} test rows")

    # Build shot block — identical prefix for every model call
    shot_block = _build_shot_block(ann, entries, N_SHOT_EXAMPLES)
    n_shots_found = shot_block.count("[Shot")
    log.info(f"Shot block: {n_shots_found} shots | {len(shot_block)} chars")

    system, user_tmpl = parse_template(PROMPT)

    # Bake scheme + shots into system prompt once
    system_filled = (system
                     .replace("{{scheme_block}}", scheme_block)
                     .replace("{{shot_block}}", shot_block))

    client = make_client()

    # Restrict to test keys only
    test_keys = {
        f"{r['dataset']}|{r['perturbation']}|{r['layer']}|{r['feature_index']}"
        for _, r in ann[ann["split"] == "test"].iterrows()
    }
    test_entries = {k: v for k, v in entries.items() if k in test_keys}
    log.info(f"{len(test_entries)} test features to classify")

    for model in models:
        slug     = model_slug(model)
        out_path = OUTPUT_DIR / f"labels_{slug}.csv"
        done     = load_existing(out_path)
        pending  = [(k, e) for k, e in test_entries.items() if k not in done]
        log.info(
            f"\n{model}  |  total={len(test_entries)}  done={len(done)}  pending={len(pending)}"
        )

        new_calls = cache_hits = 0
        batch: list[dict] = []

        for i, (key, entry) in enumerate(pending, 1):
            if not entry.get("n_examples_fetched"):
                log.warning(f"  [{i}/{len(pending)}] {key} — no examples, skipping")
                continue

            block = _format_examples(entry["examples"], N_EXAMPLES)
            user  = user_tmpl.replace("{{examples_block}}", block)

            label: str | None = None
            for attempt in range(MAX_LABEL_RETRIES):
                msg = user if attempt == 0 else (
                    f"{user}\n\n"
                    f"[Attempt {attempt + 1}: must be exactly one of: "
                    f"{', '.join(sorted(valid_labels))}]"
                )
                try:
                    content, cached = call_llm(
                        client, model, system_filled, msg, CACHE_DIR, max_tokens=64
                    )
                except RuntimeError as e:
                    log.error(f"  [{i}/{len(pending)}] {key} — {e}")
                    break
                label = _parse_label(content, valid_labels)
                if label:
                    if cached: cache_hits += 1
                    else: new_calls += 1; time.sleep(0.1)
                    break

            if not label:
                log.warning(f"  {key} — no valid label, falling back to '{FALLBACK}'")
                label = FALLBACK

            batch.append({
                "dataset":       entry["dataset"],
                "perturbation":  entry["perturbation"],
                "layer":         entry["layer"],
                "feature_index": entry["feature_index"],
                "layer_group":   entry.get("layer_group", ""),
                "set":           entry.get("set", ""),
                "model":         model,
                "label":         label,
            })

            if len(batch) >= 10:
                append_rows(out_path, batch)
                log.info(f"  [{i}/{len(pending)}] checkpoint")
                batch = []

            log.info(
                f"  [{i:>3}/{len(pending)}] {key} -> {label}  "
                f"[{'cache' if cached else 'live '}]"
            )

        if batch:
            append_rows(out_path, batch)
        log.info(f"  Done — {new_calls} new, {cache_hits} cached  ->  {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Run a single model only.")
    main(single_model=parser.parse_args().model)
