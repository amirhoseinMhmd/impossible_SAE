"""
qualitative_ai.py — AI-generated descriptions and categories for SAE features.

Reads qualitative.csv, fetches max-activating token examples from the Neuronpedia
API for each feature, then asks Gemini to provide a description and assign one of
6 linguistic categories. Results are written back to qualitative.csv as
ai_description and ai_category columns.

Neuronpedia responses are cached locally to avoid redundant API calls on re-runs.
The script skips features that already have ai_description filled unless --rerun
is passed.

Requirements:
    pip install google-genai python-dotenv requests
    GEMINI_API_KEY set in .env  (see .env.example)

Usage (from project root):
    python src/qualitative/qualitative_ai.py                              # annotate un-filled rows only
    python src/qualitative/qualitative_ai.py --rerun                     # re-annotate all rows
    python src/qualitative/qualitative_ai.py --top-n 5                   # fewer Neuronpedia examples per feature
    python src/qualitative/qualitative_ai.py --dry-run                   # print prompt for first feature, no API call
    python src/qualitative/qualitative_ai.py --run-dir results/N999_mean   # explicit results folder
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

# ── allow running from repo root (this file lives in src/qualitative/) ────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import N_SAMPLES, POOLING

# ── load .env before importing google package ─────────────────────────────────
try:
    from dotenv import load_dotenv
except ImportError:
    print("Error: python-dotenv not installed.  pip install python-dotenv")
    sys.exit(1)

load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not GEMINI_API_KEY or GEMINI_API_KEY == "your_key_here":
    print("Error: GEMINI_API_KEY not set.")
    print("  1. Go to https://aistudio.google.com and create a free API key.")
    print("  2. Add it to .env:  GEMINI_API_KEY=AIza...")
    sys.exit(1)

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    print("Error: google-genai not installed.  pip install google-genai")
    sys.exit(1)

_client = genai.Client(api_key=GEMINI_API_KEY)

# ── constants ─────────────────────────────────────────────────────────────────

GEMINI_MODEL        = "models/gemini-2.0-flash-lite"   # lite variant; proper free-tier quota unlike gemini-2.0-flash
NEURONPEDIA_URL     = "https://www.neuronpedia.org/api/feature/gpt2-small/{layer}-res-jb/{feature_id}"
GEMINI_RPM          = 8            # conservative; free tier is 15 RPM but lite model may differ
SLEEP_GEMINI        = 60 / GEMINI_RPM   # ~7.5 s between Gemini calls
SLEEP_NEURONPEDIA   = 0.3          # polite gap between Neuronpedia requests

CATEGORIES = [
    "Syntactic",
    "Positional",
    "Punctuation",
    "Topical",
    "Lexical-semantic",
    "Artifact",
]

SYSTEM_PROMPT = """\
You are a linguistics researcher analysing GPT-2 SAE (Sparse Autoencoder) features.
You will be shown the top max-activating token examples for a single feature.
Tokens with activation above 20% of the peak value are marked as [token|value].

Your task:
1. Write a concise description (1-2 sentences) of the linguistic pattern this feature detects.
2. Assign exactly one category from the list below:
   - Syntactic: grammatical roles or construction types (e.g. verb in complement clause, subject NP, passive construction)
   - Positional: token position in sentence or text structure (e.g. first token of sentence, sentence-final position)
   - Punctuation: specific punctuation characters (e.g. periods, commas, colons, quotation marks)
   - Topical: content domain or register (e.g. legal language, sports coverage, financial terms, news headlines)
   - Lexical-semantic: shared meaning property across tokens regardless of topic (e.g. approximation words, negation, time expressions)
   - Artifact: tokenization noise, sub-word fragments, or no interpretable linguistic pattern

Respond ONLY with valid JSON — no markdown fences, no extra text:
{"description": "...", "category": "..."}
"""


# ── Neuronpedia ───────────────────────────────────────────────────────────────

def fetch_neuronpedia(layer: int, feature_id: int, cache_dir: Path) -> dict | None:
    """Fetch activations from Neuronpedia, using a local JSON cache."""
    cache_file = cache_dir / f"L{layer}_{feature_id}.json"
    if cache_file.exists():
        with open(cache_file) as f:
            return json.load(f)

    url = NEURONPEDIA_URL.format(layer=layer, feature_id=feature_id)
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        cache_file.write_text(json.dumps(data))
        time.sleep(SLEEP_NEURONPEDIA)
        return data
    except requests.HTTPError as e:
        print(f"    [Neuronpedia] HTTP {e.response.status_code} for L{layer}/{feature_id}")
        return None
    except Exception as e:
        print(f"    [Neuronpedia] Error for L{layer}/{feature_id}: {e}")
        return None


def format_examples(activations: list, top_n: int) -> str:
    """Format the top_n highest-activating examples for the Gemini prompt."""
    # Neuronpedia already sorts descending by maxValue; sort again to be safe
    sorted_acts = sorted(
        activations, key=lambda x: x.get("maxValue", 0), reverse=True
    )
    examples = sorted_acts[:top_n]

    lines = []
    for i, ex in enumerate(examples, 1):
        tokens = ex.get("tokens", [])
        values = ex.get("values", [])
        peak   = ex.get("maxValue", max(values, default=0))
        threshold = 0.20 * peak

        parts = []
        for tok, val in zip(tokens, values):
            tok_display = tok.replace("\n", "↵")
            if val >= threshold:
                parts.append(f"[{tok_display}|{val:.2f}]")
            else:
                parts.append(tok_display)

        lines.append(f"Example {i} (peak: {peak:.2f}):\n{''.join(parts)}")

    return "\n\n".join(lines)


# ── Gemini ────────────────────────────────────────────────────────────────────

def _parse_retry_delay(exc: Exception, fallback: float = 30.0) -> float:
    """Extract the suggested retry delay (seconds) from a 429 exception, or use fallback."""
    import re
    msg = str(exc)
    # The API embeds e.g. 'retryDelay': '27s' or 'Please retry in 27.7s'
    m = re.search(r"retryDelay['\"]:\s*['\"](\d+(?:\.\d+)?)s", msg)
    if m:
        return float(m.group(1)) + 2   # add a small buffer
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1)) + 2
    return fallback


def ask_gemini(prompt: str, retries: int = 3) -> dict | None:
    """Call Gemini and return parsed {description, category} or None on failure."""
    text = ""
    for attempt in range(retries):
        try:
            response = _client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                ),
            )
            text = response.text.strip()

            # Strip markdown fences if the model adds them despite instructions
            if text.startswith("```"):
                text = "\n".join(text.split("\n")[1:])
            if text.endswith("```"):
                text = "\n".join(text.split("\n")[:-1])

            result = json.loads(text.strip())

            # Ensure category is valid
            if result.get("category") not in CATEGORIES:
                print(f"    [Gemini] Unknown category {result.get('category')!r} → Artifact")
                result["category"] = "Artifact"

            return result

        except json.JSONDecodeError:
            print(f"    [Gemini] JSON parse error (attempt {attempt + 1}): {text[:120]!r}")
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                wait = _parse_retry_delay(e)
                print(f"    [Gemini] Rate limited — waiting {wait:.0f}s (attempt {attempt + 1})")
                time.sleep(wait)
            else:
                print(f"    [Gemini] Error (attempt {attempt + 1}): {err_str[:200]}")
                time.sleep(5)

    return None


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AI-annotate SAE features in qualitative.csv using Gemini.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--rerun", action="store_true",
        help="Re-annotate rows that already have ai_description filled.",
    )
    parser.add_argument(
        "--top-n", type=int, default=10,
        help="Max Neuronpedia examples to show per feature (default: 10).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the formatted prompt for the first feature and exit.",
    )
    parser.add_argument(
        "--n", type=int, default=N_SAMPLES,
        help=f"N_SAMPLES used when running the pipeline (default: {N_SAMPLES})",
    )
    parser.add_argument(
        "--pooling", type=str, default=POOLING,
        help=f"Pooling strategy (default: {POOLING})",
    )
    args = parser.parse_args()

    run_dir   = Path(f"results/N{args.n}_{args.pooling}")
    csv_path  = run_dir / "qualitative.csv"
    cache_dir = run_dir / ".neuronpedia_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        print(f"Error: {csv_path} not found. Run qualitative_manual.py first.")
        sys.exit(1)

    df = pd.read_csv(csv_path)

    # Ensure AI columns exist
    for col in ("ai_description", "ai_category"):
        if col not in df.columns:
            df[col] = ""

    # Rows that need annotation
    needs_annotation = df["ai_description"].isna() | (df["ai_description"].astype(str) == "")
    if args.rerun:
        needs_annotation = pd.Series(True, index=df.index)

    todo_idx = df.index[needs_annotation].tolist()
    print(f"Rows to annotate : {len(todo_idx)} / {len(df)}")

    if not todo_idx:
        print("Nothing to do. Use --rerun to re-annotate all rows.")
        return

    # Unique (feature_id, peak_layer) pairs — call Neuronpedia + Gemini once each
    todo_df      = df.loc[todo_idx]
    unique_feats = (
        todo_df[["feature_id", "peak_layer"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print(f"Unique features  : {len(unique_feats)}")
    if not args.dry_run:
        est_min = len(unique_feats) * SLEEP_GEMINI / 60
        print(f"Estimated time   : ~{est_min:.1f} min  "
              f"(Gemini free tier ≤ {GEMINI_RPM} RPM)\n")

    # (feature_id, peak_layer) → {ai_description, ai_category}
    results_cache: dict[tuple[int, int], dict] = {}

    for i, feat_row in unique_feats.iterrows():
        fid   = int(feat_row["feature_id"])
        layer = int(feat_row["peak_layer"])
        key   = (fid, layer)
        rank  = i + 1

        print(f"[{rank}/{len(unique_feats)}] Feature {fid} @ L{layer}")

        # ── Neuronpedia ──────────────────────────────────────────────────
        data = fetch_neuronpedia(layer, fid, cache_dir)
        if not data or not data.get("activations"):
            print("    No activations found — skipping.")
            results_cache[key] = {"ai_description": "", "ai_category": ""}
            continue

        prompt_body = format_examples(data["activations"], args.top_n)

        if args.dry_run:
            print("\n── DRY RUN: prompt for first feature ───────────────────")
            print(f"[System]: {SYSTEM_PROMPT.strip()}\n")
            print(f"[User]:\n{prompt_body}")
            print("────────────────────────────────────────────────────────\n")
            return

        # ── Gemini ───────────────────────────────────────────────────────
        result = ask_gemini(prompt_body)
        if result:
            desc = result.get("description", "")
            cat  = result.get("category", "Artifact")
            short_desc = desc[:80] + "…" if len(desc) > 80 else desc
            print(f"    → [{cat}] {short_desc}")
            results_cache[key] = {"ai_description": desc, "ai_category": cat}
        else:
            print("    Gemini failed after retries — leaving blank.")
            results_cache[key] = {"ai_description": "", "ai_category": ""}

        # Rate limiting: pause between Gemini calls (not after the last one)
        if rank < len(unique_feats):
            time.sleep(SLEEP_GEMINI)

    # ── Write results back to all matching rows ───────────────────────────────
    for idx in todo_idx:
        fid   = int(df.at[idx, "feature_id"])
        layer = int(df.at[idx, "peak_layer"])
        key   = (fid, layer)
        if key in results_cache:
            df.at[idx, "ai_description"] = results_cache[key]["ai_description"]
            df.at[idx, "ai_category"]    = results_cache[key]["ai_category"]

    df.to_csv(csv_path, index=False)

    filled = (df["ai_description"].astype(str).str.strip() != "").sum()
    print(f"\nDone. {filled}/{len(df)} rows have ai_description.")
    print(f"Saved to {csv_path}")


if __name__ == "__main__":
    main()
