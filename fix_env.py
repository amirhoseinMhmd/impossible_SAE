"""
Post-install compatibility fix.

Run this once after `pip install -r requirements.txt`:
    python fix_env.py

What it does
------------
transformer_lens >=3.0 passes `dtype=` to HuggingFace from_pretrained(),
but transformers 4.53.x (required for correct GPT-2 recovery generation)
only accepts `torch_dtype=`. This script patches the installed
transformer_lens file in-place so both packages work together.
"""

import importlib.util
import re
import sys


def find_file() -> str:
    spec = importlib.util.find_spec("transformer_lens")
    if spec is None:
        print("ERROR: transformer_lens is not installed.")
        sys.exit(1)
    import pathlib
    pkg_dir = pathlib.Path(spec.origin).parent
    target = pkg_dir / "loading_from_pretrained.py"
    if not target.exists():
        print(f"ERROR: could not find {target}")
        sys.exit(1)
    return str(target)


def apply_patch(path: str) -> None:
    with open(path, "r", encoding="utf-8") as f:
        original = f.read()

    # Count occurrences of the pattern we're replacing
    # We only want to replace dtype= inside from_pretrained() calls,
    # not the local variable assignments like `cfg_dict = {"dtype": ...}`
    # The pattern: dtype=dtype followed by a newline+spaces+token= or **kwargs
    patched = re.sub(
        r'\b(from_pretrained\([^)]*?)(\bdtype\b)(=dtype\b)',
        lambda m: m.group(1) + "torch_dtype" + m.group(3),
        original,
    )

    # Simpler targeted replacement: any `dtype=dtype,` line inside a
    # from_pretrained call block. We use a line-by-line pass to be safe.
    lines = original.splitlines(keepends=True)
    new_lines = []
    changed = 0
    inside_from_pretrained = False

    for line in lines:
        stripped = line.lstrip()
        # Detect entry into a from_pretrained( call block
        if "from_pretrained(" in line:
            inside_from_pretrained = True
        # Detect closing paren of the call block
        if inside_from_pretrained and stripped.startswith(")"):
            inside_from_pretrained = False

        if inside_from_pretrained and re.match(r'\s+dtype=dtype,?\s*$', line):
            new_line = line.replace("dtype=dtype", "torch_dtype=dtype")
            new_lines.append(new_line)
            changed += 1
        else:
            new_lines.append(line)

    if changed == 0:
        print("No changes needed — patch may already be applied, or file structure changed.")
        return

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)

    print(f"Patched {changed} occurrence(s) of `dtype=dtype` → `torch_dtype=dtype`")
    print(f"File: {path}")


def check_tensorflow() -> None:
    try:
        import tensorflow  # noqa: F401
        print(
            "\nWARNING: tensorflow is installed. It conflicts with the protobuf version\n"
            "used by this project and will crash transformer_lens on import.\n"
            "Fix with:  pip uninstall tensorflow tensorflow-estimator keras tensorboard -y"
        )
    except ImportError:
        pass  # Good — not installed


if __name__ == "__main__":
    print("Applying transformer_lens compatibility patch...")
    path = find_file()
    apply_patch(path)
    check_tensorflow()
    print("\nDone. You can now run src/run.py normally.")
