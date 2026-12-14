"""Build pruned per-language frequency lexicons from AI4Bharat IndicXlit word_prob_dicts.

Downloads `word_prob_dicts.zip` once into `data/indicxlit_raw/` (gitignored), streams
`word_prob_dicts/{lang}_word_prob_dict.json` line-by-line without loading multi-GB JSONs
into memory, keeps the top `--top-k` highest-probability entries, and writes compact
`artifacts/xlit_lexicon/{lang}.tsv.gz` files + `artifacts/xlit_lexicon/metadata.json`.

Usage:
    .venv\\Scripts\\python.exe scripts/build_xlit_lexicon.py --top-k 100000
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

SOURCE_URL = "https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/word_prob_dicts.zip"
RAW_ZIP_PATH = ROOT_DIR / "data" / "indicxlit_raw" / "word_prob_dicts.zip"
OUT_DIR = ROOT_DIR / "artifacts" / "xlit_lexicon"
LANGS: tuple[str, ...] = ("hi", "bn", "ta", "te", "mr")
LICENSE_NOTE = "derived from AI4Bharat IndicXlit v1.0 word_prob_dicts (MIT); see the IndicXlit repo"


def download_word_prob_dicts(dest: Path = RAW_ZIP_PATH) -> Path:
    """Download word_prob_dicts.zip into data/indicxlit_raw/ if not already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"Using cached {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    print(f"Downloading {SOURCE_URL} -> {dest} ...")
    tmp = dest.with_suffix(".zip.tmp")
    t0 = time.perf_counter()

    def _reporthook(blocks: int, block_size: int, total_size: int) -> None:
        if blocks % 2500 == 0 and total_size > 0:
            pct = min(100.0, (blocks * block_size * 100.0) / total_size)
            print(f"  {pct:.1f}% ({blocks * block_size / 1e6:.1f} / {total_size / 1e6:.1f} MB)")

    urllib.request.urlretrieve(SOURCE_URL, tmp, reporthook=_reporthook)
    tmp.replace(dest)
    print(f"Downloaded {dest.stat().st_size / 1e6:.1f} MB in {time.perf_counter() - t0:.1f}s")
    return dest


def _find_member_name(zf: zipfile.ZipFile, lang: str) -> str:
    expected = f"word_prob_dicts/{lang}_word_prob_dict.json"
    names = zf.namelist()
    if expected in names:
        return expected
    suffix = f"{lang}_word_prob_dict.json"
    for name in names:
        if name.endswith(suffix):
            return name
    raise FileNotFoundError(f"Could not locate {suffix} inside {RAW_ZIP_PATH}")


def build_lexicons(
    *,
    zip_path: Path = RAW_ZIP_PATH,
    out_dir: Path = OUT_DIR,
    top_k: int = 100_000,
    langs: tuple[str, ...] = LANGS,
) -> dict[str, Any]:
    """Stream top-k entries per language into gzipped TSVs and write metadata.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    languages_meta: dict[str, dict[str, Any]] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for lang in langs:
            member = _find_member_name(zf, lang)
            out_path = out_dir / f"{lang}.tsv.gz"
            count = 0
            lang_t0 = time.perf_counter()

            with (
                zf.open(member, "r") as raw_stream,
                gzip.open(out_path, "wt", encoding="utf-8", compresslevel=9) as gz_out,
            ):
                for raw_line in raw_stream:
                    line = raw_line.decode("utf-8").strip()
                    if not line or line in {"{", "}"}:
                        continue
                    item = json.loads("{" + line.rstrip(",") + "}")
                    for word, prob in item.items():
                        gz_out.write(f"{word}\t{float(prob):.4e}\n")
                        count += 1
                    if count >= top_k:
                        break

            size_bytes = out_path.stat().st_size
            elapsed = round(time.perf_counter() - lang_t0, 2)
            languages_meta[lang] = {
                "member": member,
                "entries": count,
                "file": out_path.name,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / 1e6, 3),
                "build_seconds": elapsed,
            }
            print(
                f"  [{lang}] wrote {count} entries -> {out_path.name} "
                f"({size_bytes / 1e6:.3f} MB) in {elapsed}s"
            )

    total_seconds = round(time.perf_counter() - started, 2)
    metadata = {
        "source_url": SOURCE_URL,
        "top_k": top_k,
        "built_at_utc": datetime.now(UTC).isoformat(),
        "total_build_seconds": total_seconds,
        "license": LICENSE_NOTE,
        "languages": languages_meta,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved lexicon metadata -> {meta_path} ({total_seconds}s total)")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Build pruned IndicXlit frequency lexicons.")
    parser.add_argument("--top-k", type=int, default=100_000)
    args = parser.parse_args()

    zip_path = download_word_prob_dicts(RAW_ZIP_PATH)
    build_lexicons(zip_path=zip_path, out_dir=OUT_DIR, top_k=args.top_k)


if __name__ == "__main__":
    main()
