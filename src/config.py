import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass   # settings can also be exported in the shell

N_SAMPLES  = 999
BATCH_SIZE = 4

OBSERVER_MODEL = "gpt2"
SAE_RELEASE    = "gpt2-small-res-jb"
POOLING        = "mean"   # "mean" | "max" | "sum"

# Layers to run feature extraction on.
# Single layer:  SAE_LAYERS = [6]
# Specific set:  SAE_LAYERS = [3, 6, 9, 11]
# All layers:    SAE_LAYERS = list(range(0, 12))
SAE_LAYERS = list(range(0, 12))

# Analysis thresholds 
THRESHOLD_VALUE = 0.01
ACTIVE_MODE     = "threshold"   # "threshold" or "topk"
TOPK            = 100

DATASETS = {
    "gutenberg":  "data/1k_gutenberg.test",
    "bnc_spoken": "data/1k_bnc_spoken.test",
}
PERTURBATIONS = ["partialReverse", "localShuffle", "wordHop", "fullShuffle"]
# Names of the recovery models. Their location is set in .env (see recovery_model below).
MODELS = {
    ("gutenberg",  "partialReverse"): "gutenberg-partialReverse",
    ("gutenberg",  "localShuffle"):   "gutenberg-localShuffle-w3",
    ("gutenberg",  "wordHop"):        "gutenberg-wordHop",
    ("gutenberg",  "fullShuffle"):    "gutenberg-fullshuffle-s57",
    ("bnc_spoken", "partialReverse"): "bnc_spoken-partialReverse",
    ("bnc_spoken", "localShuffle"):   "bnc_spoken-localShuffle-w3",
    ("bnc_spoken", "wordHop"):        "bnc_spoken-wordHop",
    ("bnc_spoken", "fullShuffle"):    "bnc_spoken-fullShuffle-s57",
}


def recovery_model(dataset, perturbation):
    """Full model path: <Hugging Face account or local folder>/<name in MODELS>.

    RECOVERY_MODEL_SOURCE sets the account or folder, and RECOVERY_MODEL_SOURCE_FULLSHUFFLE
    overrides it for fullShuffle.
    """
    source = os.environ.get("RECOVERY_MODEL_SOURCE", "")
    if perturbation == "fullShuffle":
        source = os.environ.get("RECOVERY_MODEL_SOURCE_FULLSHUFFLE", "") or source
    if not source:
        raise SystemExit("RECOVERY_MODEL_SOURCE is not set. Add it to .env (see .env.example).")
    return f"{source.rstrip('/')}/{MODELS[(dataset, perturbation)]}"


RESULTS_BASE = "results"   
# Per-run subfolder: results/N{n}_{pooling}/
RESULTS_DIR  = f"{RESULTS_BASE}/N{N_SAMPLES}_{POOLING}"
# Override for variant runs, e.g. RESULTS_DIR=results/N999_mean_joined (see src/join_perturbed.py)
RESULTS_DIR  = os.environ.get("RESULTS_DIR", RESULTS_DIR)
