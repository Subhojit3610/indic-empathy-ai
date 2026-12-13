"""Download quantized Xenova/multilingual-e5-small ONNX int8 + tokenizer files.

Uses Python standard library only (`urllib.request`) so it works cleanly inside the
Docker builder stage without requiring `huggingface_hub` or `torch`.

Usage:
    .venv\\Scripts\\python.exe scripts/download_encoder.py
"""

from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENCODER_DIR = ROOT_DIR / "artifacts" / "encoder"

ENCODER_FILES: dict[str, str] = {
    "model_int8.onnx": (
        "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_int8.onnx"
    ),
    "tokenizer.json": (
        "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/tokenizer.json"
    ),
}


def download_encoder_artifacts(output_dir: Path = DEFAULT_ENCODER_DIR) -> Path:
    """Download model_int8.onnx and tokenizer.json if missing or empty."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in ENCODER_FILES.items():
        dest = output_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Already present: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
            continue
        tmp = output_dir / f"{filename}.part"
        print(f"Downloading {url} -> {dest} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "indic-empathy-ai/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        os.replace(tmp, dest)
        print(f"Saved {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
    return output_dir


if __name__ == "__main__":
    download_encoder_artifacts()
