"""Configuration for the qualitative inter-annotator pipeline."""
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent

# ── NVIDIA / OpenAI-compatible API ────────────────────────────────────────────
BASE_URL    = "https://integrate.api.nvidia.com/v1"
API_KEY_ENV = "NVIDIA_API_KEY"   # env-var name — key is NEVER hardcoded here
MODELS = [
    "meta/llama-3.3-70b-instruct",
    "meta/llama-4-maverick-17b-128e-instruct",
]

# ── Neuronpedia ────────────────────────────────────────────────────────────────
SAE_SOURCE = "gpt2-small-res-jb"
N_EXAMPLES = 10

# ── Annotation ─────────────────────────────────────────────────────────────────
MAX_LABEL_RETRIES = 3

# ── Paths ──────────────────────────────────────────────────────────────────────
ANNOTATIONS = _ROOT / "data" / "human_annotations.csv"
OUTPUT_DIR  = _ROOT / "results" / "qualitative_annotator"
CACHE_DIR   = OUTPUT_DIR / ".cache"
