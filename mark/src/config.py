N_SAMPLES = 10
BATCH_SIZE = 16
OBSERVER_MODEL = "gpt2"
SAE_RELEASE = "gpt2-small-res-jb"
SAE_LAYER = 6
SAE_HOOK = f"blocks.{SAE_LAYER}.hook_resid_pre"
POOLING = "mean"          # "mean" | "max" | "sum"
THRESHOLD_VALUE = 0.01
ACTIVE_MODE = "threshold" # "threshold" | "topk"
TOPK = 100
HF_FILTER_PCT = None
RUN_TAG = f"L{SAE_LAYER}_{POOLING}"

DATASETS = {
    "gutenberg":  "data/1k_gutenberg.test",
    "bnc_spoken": "data/1k_bnc_spoken.test",
}
PERTURBATIONS = ["partialReverse", "localShuffle", "wordHop"]
MODELS = {
    ("gutenberg",  "partialReverse"): "the-amirhosein/gutenberg-partialReverse",
    ("gutenberg",  "localShuffle"):   "the-amirhosein/gutenberg-localShuffle-w3",
    ("gutenberg",  "wordHop"):        "the-amirhosein/gutenberg-wordHop",
    ("bnc_spoken", "partialReverse"): "the-amirhosein/bnc_spoken-partialReverse",
    ("bnc_spoken", "localShuffle"):   "the-amirhosein/bnc_spoken-localShuffle-w3",
    ("bnc_spoken", "wordHop"):        "the-amirhosein/bnc_spoken-wordHop",
}
RESULTS_DIR = "results"
