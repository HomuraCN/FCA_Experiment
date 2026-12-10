#!/usr/bin/env python3
"""Download raw UCI datasets into data/raw_data/{dataset}/."""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "data" / "raw_data"

DATASET_FILES: dict[str, dict[str, str]] = {
    "german_credit": {
        "german.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data",
        "german.doc": "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.doc",
    },
    "adult": {
        "adult.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
        "adult.test": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
        "adult.names": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.names",
    },
    "chess_kr_vs_kp": {
        "kr-vs-kp.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/chess/king-rook-vs-king-pawn/kr-vs-kp.data",
        "kr-vs-kp.names": "https://archive.ics.uci.edu/ml/machine-learning-databases/chess/king-rook-vs-king-pawn/kr-vs-kp.names",
    },
    "bank_marketing": {
        "bank.zip": "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip",
    },
    "cmc": {
        "cmc.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/cmc/cmc.data",
        "cmc.names": "https://archive.ics.uci.edu/ml/machine-learning-databases/cmc/cmc.names",
    },
    "credit_approval": {
        "crx.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/credit-screening/crx.data",
        "crx.names": "https://archive.ics.uci.edu/ml/machine-learning-databases/credit-screening/crx.names",
    },
    "heart_cleveland": {
        "processed.cleveland.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        "heart-disease.names": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/heart-disease.names",
    },
    "balance_scale": {
        "balance-scale.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/balance-scale/balance-scale.data",
        "balance-scale.names": "https://archive.ics.uci.edu/ml/machine-learning-databases/balance-scale/balance-scale.names",
    },
    "house_votes_84": {
        "house-votes-84.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/voting-records/house-votes-84.data",
        "house-votes-84.names": "https://archive.ics.uci.edu/ml/machine-learning-databases/voting-records/house-votes-84.names",
    },
}


def download_file(url: str, dest: Path, *, overwrite: bool = False) -> None:
    if dest.exists() and not overwrite:
        print(f"[skip] {dest} already exists ({dest.stat().st_size} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        content = resp.read()
    dest.write_bytes(content)
    print(f"[ok]   {dest} ({len(content)} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download raw UCI datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASET_FILES.keys()),
        default=list(DATASET_FILES.keys()),
        help="Datasets to download.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    for dataset in args.datasets:
        for filename, url in DATASET_FILES[dataset].items():
            dest = RAW_ROOT / dataset / filename
            download_file(url, dest, overwrite=args.overwrite)
            if filename.endswith(".zip"):
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(dest.parent)
                print(f"[unzip] {dest} -> {dest.parent}")


if __name__ == "__main__":
    main()
