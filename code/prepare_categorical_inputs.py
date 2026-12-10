#!/usr/bin/env python3
"""Preprocess raw UCI datasets into standardized FCA categorical inputs.

Each processed dataset is written to data/fca_categorical_inputs/{dataset}/ as:
- {dataset}.csv: headerless, comma-delimited, no empty cells, label in final column
- {dataset}_col.csv: single-row header of matching column names

Continuous numeric attributes are discretized using fixed, domain-meaningful
prior intervals (conceptual scaling) so there is zero train/test leakage across
any random seed split.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "data" / "raw_data"
OUT_ROOT = REPO_ROOT / "data" / "fca_categorical_inputs"


def bin_with_cutoffs(series: pd.Series, cutoffs: list[tuple[float, str]], fallback: str) -> pd.Series:
    """Map numeric values into ordered interval labels using upper-inclusive cutoffs."""
    numeric = pd.to_numeric(series, errors="raise")

    def _label(val: float) -> str:
        for upper, name in cutoffs:
            if val <= upper:
                return name
        return fallback

    return numeric.map(_label)


def write_standard_dataset(
    dataset: str,
    df: pd.DataFrame,
    columns: list[str],
    out_root: Path,
) -> dict[str, str | int]:
    """Validate and export {dataset}.csv + {dataset}_col.csv, returning summary metadata."""
    if len(columns) != df.shape[1]:
        raise ValueError(f"{dataset}: column count mismatch ({len(columns)} vs {df.shape[1]})")

    cleaned = df.copy()
    for col in cleaned.columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()
        if (cleaned[col] == "").any():
            raise ValueError(f"{dataset}: empty cell found in column {col}")
        if cleaned[col].str.contains(",", regex=False).any():
            raise ValueError(f"{dataset}: comma found inside value of column {col}")

    ds_dir = out_root / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)
    data_path = ds_dir / f"{dataset}.csv"
    col_path = ds_dir / f"{dataset}_col.csv"

    cleaned.to_csv(data_path, header=False, index=False, lineterminator="\n")
    col_path.write_text(",".join(columns) + "\n", encoding="utf-8")

    feature_cols = cleaned.iloc[:, :-1]
    onehot_dims = [int(feature_cols[c].nunique()) for c in feature_cols.columns]
    label_counts = cleaned.iloc[:, -1].value_counts()
    label_str = ";".join(f"{k}:{v}" for k, v in label_counts.items())

    return {
        "dataset": dataset,
        "rows": int(cleaned.shape[0]),
        "columns_including_label": int(cleaned.shape[1]),
        "feature_columns": int(feature_cols.shape[1]),
        "onehot_feature_columns": sum(onehot_dims),
        "max_feature_value_count": max(onehot_dims),
        "label_counts": label_str,
    }


def prepare_german_credit(raw_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """Statlog German Credit: 1000 rows, 13 categorical + 4 discrete + 3 binned numeric."""
    path = raw_root / "german_credit" / "german.data"
    columns = [
        "checking_status",
        "duration_months",
        "credit_history",
        "purpose",
        "credit_amount",
        "savings_status",
        "employment_since",
        "installment_rate",
        "personal_status_sex",
        "other_debtors",
        "present_residence",
        "property",
        "age_years",
        "other_installment_plans",
        "housing",
        "existing_credits",
        "job",
        "liable_people",
        "telephone",
        "foreign_worker",
        "class",
    ]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=columns)

    df["duration_months"] = bin_with_cutoffs(
        df["duration_months"],
        [(12, "le_12m"), (24, "13_24m"), (36, "25_36m")],
        "gt_36m",
    )
    df["credit_amount"] = bin_with_cutoffs(
        df["credit_amount"],
        [(1499, "lt_1500"), (2499, "1500_2499"), (3999, "2500_3999")],
        "ge_4000",
    )
    df["age_years"] = bin_with_cutoffs(
        df["age_years"],
        [(24, "lt_25"), (34, "25_34"), (44, "35_44")],
        "ge_45",
    )
    df["class"] = df["class"].map({1: "good", 2: "bad"})
    return df, columns


def prepare_adult(raw_root: Path, *, sample_size: int = 10000, seed: int = 42) -> tuple[pd.DataFrame, list[str]]:
    """UCI Adult Census Income: stratified sample (default 10000 rows), drop fnlwgt & education_num, bin 4 continuous cols."""
    raw_cols = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education_num",
        "marital_status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
        "native_country",
        "class",
    ]
    train_df = pd.read_csv(
        raw_root / "adult" / "adult.data",
        header=None,
        names=raw_cols,
        skipinitialspace=True,
    )
    test_df = pd.read_csv(
        raw_root / "adult" / "adult.test",
        header=None,
        names=raw_cols,
        skiprows=1,
        skipinitialspace=True,
    )
    test_df["class"] = test_df["class"].astype(str).str.rstrip(".")
    df = pd.concat([train_df, test_df], ignore_index=True)

    # Drop CPS sampling weight (fnlwgt) and education_num (1:1 duplicate of education).
    df = df.drop(columns=["fnlwgt", "education_num"])

    for col in ["workclass", "occupation", "native_country"]:
        df[col] = df[col].replace("?", "unknown")

    df["age"] = bin_with_cutoffs(
        df["age"],
        [(24, "lt_25"), (34, "25_34"), (44, "35_44"), (54, "45_54")],
        "ge_55",
    )
    df["capital_gain"] = bin_with_cutoffs(
        df["capital_gain"],
        [(0, "zero"), (4999, "1_4999")],
        "ge_5000",
    )
    df["capital_loss"] = bin_with_cutoffs(
        df["capital_loss"],
        [(0, "zero"), (1999, "1_1999")],
        "ge_2000",
    )
    df["hours_per_week"] = bin_with_cutoffs(
        df["hours_per_week"],
        [(34, "lt_35"), (40, "35_40"), (49, "41_49")],
        "ge_50",
    )
    df["class"] = df["class"].map({"<=50K": "le_50k", ">50K": "gt_50k"})

    if sample_size > 0 and sample_size < len(df):
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=seed)
        sample_idx, _ = next(splitter.split(df, df["class"]))
        df = df.iloc[sorted(sample_idx)].reset_index(drop=True)

    kept_columns = [c for c in raw_cols if c not in {"fnlwgt", "education_num"}]
    return df, kept_columns


def prepare_chess_kr_vs_kp(raw_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """UCI Chess (KR-vs-KP): 3196 rows, 36 categorical attributes, 0 missing values."""
    columns = [
        "bkblk", "bknwy", "bkon8", "bkona", "bkspr", "bkxbq", "bkxcr", "bkxwp", "blxwp",
        "bxqsq", "cntxt", "dsopp", "dwipd", "hdchk", "katri", "mulch", "qxmsq", "r2ar8",
        "reskd", "reskr", "rimmx", "rkxwp", "rxmsq", "simpl", "skach", "skewr", "skrxp",
        "spcop", "stlmt", "thrsk", "wkcti", "wkna8", "wknck", "wkovl", "wkpos", "wtoeg",
        "class",
    ]
    df = pd.read_csv(
        raw_root / "chess_kr_vs_kp" / "kr-vs-kp.data",
        header=None,
        names=columns,
    )
    return df, columns


PREPARERS: dict[str, Callable[[Path], tuple[pd.DataFrame, list[str]]]] = {
    "german_credit": prepare_german_credit,
    "adult": prepare_adult,
    "chess_kr_vs_kp": prepare_chess_kr_vs_kp,
}


def update_dataset_summary(summary_path: Path, new_records: list[dict[str, str | int]]) -> None:
    existing: dict[str, dict[str, str | int]] = {}
    if summary_path.exists():
        with summary_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing[row["dataset"]] = row
    for rec in new_records:
        existing[str(rec["dataset"])] = rec

    fieldnames = [
        "dataset",
        "rows",
        "columns_including_label",
        "feature_columns",
        "onehot_feature_columns",
        "max_feature_value_count",
        "label_counts",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in existing.values():
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare standardized FCA categorical inputs.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(PREPARERS.keys()),
        default=list(PREPARERS.keys()),
        help="Datasets to preprocess.",
    )
    parser.add_argument(
        "--adult-sample-size",
        type=int,
        default=10000,
        help="Stratified sample size for Adult dataset (<=0 keeps all 48842 rows).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified sampling.",
    )
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, str | int]] = []
    for dataset in args.datasets:
        if dataset == "adult":
            df, columns = prepare_adult(RAW_ROOT, sample_size=args.adult_sample_size, seed=args.seed)
        else:
            df, columns = PREPARERS[dataset](RAW_ROOT)
        summary = write_standard_dataset(dataset, df, columns, OUT_ROOT)
        summaries.append(summary)
        print(
            f"[ok] {dataset}: rows={summary['rows']}, "
            f"features={summary['feature_columns']}, "
            f"onehot={summary['onehot_feature_columns']}, "
            f"labels=({summary['label_counts']})"
        )

    summary_path = OUT_ROOT / "dataset_summary.csv"
    update_dataset_summary(summary_path, summaries)
    print(f"Updated summary: {summary_path}")


if __name__ == "__main__":
    main()
