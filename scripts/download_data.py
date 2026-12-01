"""Download the AI4I 2020 Predictive Maintenance dataset from the UCI repository.

Usage:
    python scripts/download_data.py           # skips if the file already exists
    python scripts/download_data.py --force   # re-download

Dataset: S. Matzka, "AI4I 2020 Predictive Maintenance Dataset",
UCI Machine Learning Repository, 2020. https://doi.org/10.24432/C5HS5C
License: CC BY 4.0
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "data" / "ai4i2020.csv"

ZIP_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
CSV_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "machine-failure-predictor"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def download(force: bool = False) -> Path:
    if TARGET.exists() and not force:
        print(f"[data] {TARGET.relative_to(ROOT)} already exists - skipping download")
        return TARGET
    TARGET.parent.mkdir(parents=True, exist_ok=True)

    errors = []
    try:
        print(f"[data] downloading {ZIP_URL}")
        with zipfile.ZipFile(io.BytesIO(_fetch(ZIP_URL))) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            TARGET.write_bytes(zf.read(name))
    except Exception as exc:  # noqa: BLE001 - try the fallback URL
        errors.append(f"{ZIP_URL}: {exc}")
        try:
            print(f"[data] zip failed, trying {CSV_URL}")
            TARGET.write_bytes(_fetch(CSV_URL))
        except Exception as exc2:  # noqa: BLE001
            errors.append(f"{CSV_URL}: {exc2}")
            print("[data] download failed:\n  " + "\n  ".join(errors), file=sys.stderr)
            print(
                "[data] Download manually from "
                "https://archive.ics.uci.edu/dataset/601 (or Kaggle: "
                "'AI4I 2020 Predictive Maintenance Dataset') and save it as data/ai4i2020.csv",
                file=sys.stderr,
            )
            sys.exit(1)

    rows = TARGET.read_text().count("\n") - 1
    print(f"[data] saved {TARGET.relative_to(ROOT)} ({rows:,} rows)")
    return TARGET


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the AI4I 2020 dataset")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    download(parser.parse_args().force)
