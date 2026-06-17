"""Shared LLM helpers used by the describe and categorize stages."""
import hashlib, json, logging, os, re, sys, time
from pathlib import Path
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent

# Ensure src/qualitative/ is on sys.path so `config` resolves to our config.py
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from config import BASE_URL, API_KEY_ENV

log = logging.getLogger(__name__)


def model_slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def parse_template(path: Path) -> tuple[str, str]:
    """Split SYSTEM:/USER: prompt file; strips trailing # comments from placeholders."""
    raw = path.read_text(encoding="utf-8")
    if "\nUSER:\n" not in raw:
        raise ValueError(f"No USER: section in {path}")
    sp, up = raw.split("\nUSER:\n", 1)
    up = re.sub(r"\{\{(\w+)\}\}\s+#[^\n]*", r"{{\1}}", up)
    return sp.replace("SYSTEM:\n", "").strip(), up.strip()


def llm_cache_path(cache_dir: Path, model: str, system: str, user: str) -> Path:
    key = hashlib.sha256(
        json.dumps({"model": model, "system": system, "user": user, "temperature": 0},
                   sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()[:24]
    return cache_dir / f"llm_{key}.json"


def call_llm(client, model: str, system: str, user: str, cache_dir: Path,
             max_retries: int = 5, base_delay: float = 2.0,
             max_tokens: int = 512) -> tuple[str, bool]:
    """Call LLM at temperature 0; returns (content, from_cache) with exponential backoff."""
    cp = llm_cache_path(cache_dir, model, system, user)
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))["content"], True
    delay = base_delay
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model, temperature=0, max_tokens=max_tokens, timeout=60,
                messages=[{"role": "system", "content": system},
                           {"role": "user",   "content": user}])
            content = resp.choices[0].message.content or ""
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps({"model": model, "content": content},
                                     ensure_ascii=False, indent=2), encoding="utf-8")
            return content, False
        except Exception as exc:
            msg = str(exc).lower()
            log.warning(f"API error ({attempt+1}/{max_retries}): {exc}")
            if "rate" in msg or "429" in msg:
                delay = min(delay * 2, 60)
            elif "timeout" in msg or "timed out" in msg:
                delay = min(delay + 10, 60)
            else:
                delay *= 2
            time.sleep(delay)
    raise RuntimeError(f"Failed after {max_retries} attempts")


def make_client():
    """Load .env, verify API key, return OpenAI client (SDK retries disabled)."""
    try:
        from dotenv import load_dotenv
        load_dotenv(_ROOT / ".env")
    except ImportError:
        pass
    import openai
    key = os.environ.get(API_KEY_ENV, "")
    if not key:
        raise SystemExit(f"Env var {API_KEY_ENV!r} not set — add to .env")
    return openai.OpenAI(api_key=key, base_url=BASE_URL, max_retries=0)


def load_existing(path: Path) -> set[str]:
    """Return canonical keys (dataset|perturbation|layer|feature_index) already in a CSV."""
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if df.empty or "feature_index" not in df.columns:
        return set()
    return {f"{r.dataset}|{r.perturbation}|{r.layer}|{r.feature_index}"
            for r in df.itertuples()}


def append_rows(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, mode="a", index=False,
                               header=not path.exists(), encoding="utf-8")
