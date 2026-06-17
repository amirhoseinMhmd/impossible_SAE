"""Stage 1 — Fetch Neuronpedia max-activating examples for each feature."""
import hashlib, json, logging, sys, time
from pathlib import Path
import pandas as pd, requests

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from config import ANNOTATIONS, SAE_SOURCE, N_EXAMPLES, OUTPUT_DIR, CACHE_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

API  = "https://www.neuronpedia.org/api/feature"
VIEW = "https://www.neuronpedia.org"


def _sae_parts(s):
    """'gpt2-small-res-jb' -> ('gpt2-small', 'res-jb')"""
    i = s.find("-res-")
    return s[:i], s[i + 1:]


def _fetch(url: str, cache_dir: Path, max_retries=6, base_delay=1.0):
    """Fetch with disk cache and backoff. Returns (data, from_cache). 404 → empty stub."""
    cp = cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()[:24]}.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8")), True
    delay = base_delay
    for attempt in range(max_retries):
        try:
            r = requests.get(url, timeout=20, headers={"User-Agent": "SAE-thesis/1.0"})
        except requests.RequestException as e:
            log.warning(f"Network error: {e}"); time.sleep(delay); delay *= 2; continue
        if r.status_code == 200:
            data = r.json()
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            return data, False
        if r.status_code == 429:
            w = float(r.headers.get("Retry-After", delay))
            log.warning(f"Rate limited — waiting {w:.0f}s"); time.sleep(w); delay = max(delay * 2, w); continue
        if r.status_code == 404:
            stub = {"activations": [], "_stub": "404"}
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(stub), encoding="utf-8")
            return stub, False
        time.sleep(delay); delay *= 2
    log.error(f"Failed after {max_retries} attempts: {url}"); return None, False


def _parse_examples(raw: dict, n: int) -> list[dict]:
    """Extract top-n activation examples."""
    out = []
    for act in raw.get("activations", [])[:n]:
        tokens, values = act.get("tokens", []), act.get("values", [])
        if not tokens or not values:
            continue
        fv = [float(v) for v in values]
        mv = float(act.get("maxValue", max(fv, default=0)))
        mi = int(act.get("maxValueTokenIndex", fv.index(mv) if fv else 0))
        out.append({"tokens": tokens, "values": [round(v, 5) for v in fv],
                    "max_value": round(mv, 5), "max_token_index": mi,
                    "max_token": tokens[mi] if mi < len(tokens) else ""})
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ANNOTATIONS)
    model, sae_suffix = _sae_parts(SAE_SOURCE)
    log.info(f"{len(df)} features | {model}/{sae_suffix} | n_examples={N_EXAMPLES}")

    # Load existing output so we only fetch what's genuinely new
    out = OUTPUT_DIR / "feature_examples.json"
    output: dict = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    existing_keys = set(output)
    log.info(f"Already fetched: {len(existing_keys)}")

    # Collect unique (layer, feature_index) pairs not yet in output
    need: dict[tuple, list] = {}
    for _, row in df.iterrows():
        layer, feat = int(row["layer"]), int(row["feature_index"])
        key = f"{row['dataset']}|{row['perturbation']}|{layer}|{feat}"
        if key not in existing_keys:
            need.setdefault((layer, feat), []).append(row)

    new_calls = cache_hits = 0
    fetched: dict[tuple, list] = {}

    for i, (layer, feat) in enumerate(sorted(need), 1):
        url = f"{API}/{model}/{layer}-{sae_suffix}/{feat}"
        data, cached = _fetch(url, CACHE_DIR)
        if data is None:
            fetched[(layer, feat)] = []; continue
        if cached: cache_hits += 1
        else: new_calls += 1; time.sleep(0.3)
        fetched[(layer, feat)] = _parse_examples(data, N_EXAMPLES)
        log.info(f"  [{i:>3}/{len(need)}] L{layer}/F{feat}  "
                 f"[{'cache' if cached else 'live '}]  {len(fetched[(layer, feat)])} ex")

    for _, row in df.iterrows():
        layer, feat = int(row["layer"]), int(row["feature_index"])
        key = f"{row['dataset']}|{row['perturbation']}|{layer}|{feat}"
        if key in existing_keys:
            continue
        exs = fetched.get((layer, feat), [])
        output[key] = {
            "dataset": str(row["dataset"]), "perturbation": str(row["perturbation"]),
            "layer": layer, "feature_index": feat,
            "layer_group": str(row["layer_group"]), "set": str(row["set"]),
            "neuronpedia_url": f"{VIEW}/{model}/{layer}-{sae_suffix}/{feat}",
            "n_examples_fetched": len(exs),
            "examples": exs,
        }

    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(f"Total {len(output)} entries -> {out}  "
             f"({len(need)} new: {new_calls} live, {cache_hits} cached)")


if __name__ == "__main__":
    main()
