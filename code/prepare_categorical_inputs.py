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


def bin_with_cutoffs(
    series: pd.Series,
    cutoffs: list[tuple[float, str]],
    fallback: str,
    *,
    unknown_label: str = "unknown",
) -> pd.Series:
    """Map numeric values into ordered interval labels using upper-inclusive cutoffs."""
    numeric = pd.to_numeric(series, errors="coerce")

    def _label(val: float) -> str:
        if pd.isna(val):
            return unknown_label
        for upper, name in cutoffs:
            if val <= upper:
                return name
        return fallback

    return numeric.map(_label)


def stratified_sample(df: pd.DataFrame, label_col: str, sample_size: int, seed: int) -> pd.DataFrame:
    if sample_size <= 0 or sample_size >= len(df):
        return df
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=seed)
    sample_idx, _ = next(splitter.split(df, df[label_col]))
    return df.iloc[sorted(sample_idx)].reset_index(drop=True)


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


def prepare_adult(raw_root: Path, *, sample_size: int = 20000, seed: int = 42) -> tuple[pd.DataFrame, list[str]]:
    """UCI Adult Census Income: stratified sample (default 20000 rows), drop fnlwgt & education_num, bin 4 continuous cols."""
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
    df = stratified_sample(df, "class", sample_size, seed)

    kept_columns = [c for c in raw_cols if c not in {"fnlwgt", "education_num"}]
    return df, kept_columns


def prepare_bank_marketing(raw_root: Path, *, sample_size: int = 15000, seed: int = 42) -> tuple[pd.DataFrame, list[str]]:
    """UCI Bank Marketing (bank-full.csv): stratified sample (default 15000 rows), 9 categorical + 7 binned numeric."""
    path = raw_root / "bank_marketing" / "bank-full.csv"
    df = pd.read_csv(path, sep=";")
    df = df.rename(columns={"y": "class"})

    df["age"] = bin_with_cutoffs(df["age"], [(29, "lt_30"), (39, "30_39"), (49, "40_49")], "ge_50")
    df["balance"] = bin_with_cutoffs(df["balance"], [(0, "le_0"), (499, "1_499"), (1499, "500_1499")], "ge_1500")
    df["day"] = bin_with_cutoffs(df["day"], [(10, "early"), (20, "mid")], "late")
    df["duration"] = bin_with_cutoffs(df["duration"], [(100, "le_100s"), (180, "101_180s"), (320, "181_320s")], "gt_320s")
    df["campaign"] = bin_with_cutoffs(df["campaign"], [(1, "1"), (2, "2"), (4, "3_4")], "ge_5")
    df["pdays"] = bin_with_cutoffs(df["pdays"], [(-1, "never"), (90, "le_90d"), (180, "91_180d")], "gt_180d")
    df["previous"] = bin_with_cutoffs(df["previous"], [(0, "zero"), (2, "1_2")], "ge_3")

    df = stratified_sample(df, "class", sample_size, seed)
    return df, list(df.columns)


def prepare_cmc(raw_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """UCI Contraceptive Method Choice: 1473 rows, 3 classes, 7 discrete + 2 binned numeric."""
    columns = [
        "wife_age",
        "wife_edu",
        "husband_edu",
        "num_children",
        "wife_religion",
        "wife_working",
        "husband_occ",
        "living_index",
        "media_exposure",
        "class",
    ]
    df = pd.read_csv(raw_root / "cmc" / "cmc.data", header=None, names=columns)
    df["wife_age"] = bin_with_cutoffs(df["wife_age"], [(25, "le_25"), (32, "26_32"), (39, "33_39")], "ge_40")
    df["num_children"] = bin_with_cutoffs(df["num_children"], [(0, "0"), (2, "1_2"), (4, "3_4")], "ge_5")
    df["class"] = df["class"].map({1: "no_use", 2: "long_term", 3: "short_term"})
    return df, columns


def prepare_credit_approval(raw_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """UCI Credit Approval (crx.data): 690 rows, 9 categorical + 6 binned numeric."""
    columns = [f"A{i}" for i in range(1, 16)] + ["class"]
    df = pd.read_csv(raw_root / "credit_approval" / "crx.data", header=None, names=columns, na_values="?")

    for cat_col in ["A1", "A4", "A5", "A6", "A7", "A9", "A10", "A12", "A13"]:
        df[cat_col] = df[cat_col].fillna("unknown")

    df["A2"] = bin_with_cutoffs(df["A2"], [(22.0, "le_22"), (28.0, "22_28"), (38.0, "28_38")], "gt_38")
    df["A3"] = bin_with_cutoffs(df["A3"], [(1.0, "le_1"), (3.0, "1_3"), (7.0, "3_7")], "gt_7")
    df["A8"] = bin_with_cutoffs(df["A8"], [(0.2, "le_0.2"), (1.0, "0.2_1"), (2.6, "1_2.6")], "gt_2.6")
    df["A11"] = bin_with_cutoffs(df["A11"], [(0.0, "0"), (3.0, "1_3")], "ge_4")
    df["A14"] = bin_with_cutoffs(df["A14"], [(75.0, "le_75"), (160.0, "76_160"), (280.0, "161_280")], "gt_280")
    df["A15"] = bin_with_cutoffs(df["A15"], [(0.0, "0"), (100.0, "1_100"), (500.0, "101_500")], "gt_500")
    df["class"] = df["class"].map({"+": "approved", "-": "denied"})
    return df, columns


def prepare_heart_cleveland(raw_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """UCI Heart Disease (Cleveland): 303 rows, binary healthy vs disease, 8 discrete + 5 binned numeric."""
    columns = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
        "class",
    ]
    df = pd.read_csv(raw_root / "heart_cleveland" / "processed.cleveland.data", header=None, names=columns, na_values="?")

    df["age"] = bin_with_cutoffs(df["age"], [(44.0, "lt_45"), (54.0, "45_54"), (64.0, "55_64")], "ge_65")
    df["trestbps"] = bin_with_cutoffs(df["trestbps"], [(119.0, "lt_120"), (139.0, "120_139")], "ge_140")
    df["chol"] = bin_with_cutoffs(df["chol"], [(199.0, "lt_200"), (239.0, "200_239")], "ge_240")
    df["thalach"] = bin_with_cutoffs(df["thalach"], [(129.0, "lt_130"), (154.0, "130_154"), (174.0, "155_174")], "ge_175")
    df["oldpeak"] = bin_with_cutoffs(df["oldpeak"], [(0.0, "0"), (1.0, "0.1_1.0"), (2.0, "1.1_2.0")], "gt_2.0")

    for col in ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]:
        df[col] = df[col].map(lambda v: "unknown" if pd.isna(v) else str(int(float(v))))

    df["class"] = df["class"].map(lambda v: "healthy" if int(v) == 0 else "disease")
    return df, columns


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


def prepare_balance_scale(raw_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """UCI Balance Scale: 625 rows, 4 discrete attributes (1-5), 3 classes (L/B/R)."""
    raw_cols = ["class", "left_weight", "left_distance", "right_weight", "right_distance"]
    df = pd.read_csv(raw_root / "balance_scale" / "balance-scale.data", header=None, names=raw_cols)
    ordered_cols = ["left_weight", "left_distance", "right_weight", "right_distance", "class"]
    df = df[ordered_cols]
    return df, ordered_cols


def prepare_house_votes_84(raw_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """UCI Congressional Voting Records (1984): 435 rows, 16 ternary votes (y/n/abstain), 2 classes."""
    raw_cols = [
        "class",
        "handicapped_infants",
        "water_project_cost_sharing",
        "adoption_of_the_budget_resolution",
        "physician_fee_freeze",
        "el_salvador_aid",
        "religious_groups_in_schools",
        "anti_satellite_test_ban",
        "aid_to_nicaraguan_contras",
        "mx_missile",
        "immigration",
        "synfuels_corporation_cutback",
        "education_spending",
        "superfund_right_to_sue",
        "crime",
        "duty_free_exports",
        "export_administration_act_south_africa",
    ]
    df = pd.read_csv(raw_root / "house_votes_84" / "house-votes-84.data", header=None, names=raw_cols)
    feature_cols = raw_cols[1:]
    for col in feature_cols:
        df[col] = df[col].replace("?", "abstain")
    ordered_cols = feature_cols + ["class"]
    df = df[ordered_cols]
    return df, ordered_cols


PREPARERS: dict[str, Callable[[Path], tuple[pd.DataFrame, list[str]]]] = {
    "german_credit": prepare_german_credit,
    "adult": prepare_adult,
    "bank_marketing": prepare_bank_marketing,
    "cmc": prepare_cmc,
    "credit_approval": prepare_credit_approval,
    "heart_cleveland": prepare_heart_cleveland,
    "balance_scale": prepare_balance_scale,
    "house_votes_84": prepare_house_votes_84,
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
        default=[
            "german_credit",
            "adult",
            "bank_marketing",
            "cmc",
            "credit_approval",
            "heart_cleveland",
            "balance_scale",
            "house_votes_84",
        ],
        help="Datasets to preprocess.",
    )
    parser.add_argument(
        "--adult-sample-size",
        type=int,
        default=20000,
        help="Stratified sample size for Adult dataset (<=0 keeps all 48842 rows).",
    )
    parser.add_argument(
        "--bank-sample-size",
        type=int,
        default=15000,
        help="Stratified sample size for Bank Marketing dataset (<=0 keeps all 45211 rows).",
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
        elif dataset == "bank_marketing":
            df, columns = prepare_bank_marketing(RAW_ROOT, sample_size=args.bank_sample_size, seed=args.seed)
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
