from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


EXPERIMENT_ORDER = ["dual_cpe4", "dual_no_cpe", "pos_only_cpe4"]
DATASET_ORDER = [
    "house_votes_84",
    "balance_scale",
    "tic_tac_toe",
    "car",
    "mushroom",
    "nursery",
    "credit_approval",
    "german_credit",
    "bank_marketing",
    "adult",
]


def load_latest_suite_csvs(output_root: Path) -> list[tuple[str, Path, pd.DataFrame]]:
    loaded: dict[str, tuple[Path, pd.DataFrame]] = {}
    if not output_root.exists():
        return []
    for ds_dir in sorted(output_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        res_dir = ds_dir / "results"
        if not res_dir.exists():
            continue
        csvs = sorted(res_dir.glob("suite_summary_*.csv"))
        if not csvs:
            continue
        ds_name = ds_dir.name[:-len("_output")] if ds_dir.name.endswith("_output") else ds_dir.name
        loaded[ds_name] = (csvs[-1], pd.read_csv(csvs[-1]))

    ordered_names = [ds for ds in DATASET_ORDER if ds in loaded] + sorted(
        ds for ds in loaded if ds not in DATASET_ORDER
    )
    return [(ds, loaded[ds][0], loaded[ds][1]) for ds in ordered_names]


def summarize(output_root: Path) -> tuple[Path, Path]:
    datasets = load_latest_suite_csvs(output_root)
    summary_rows: list[dict] = []
    ablation_rows: list[dict] = []

    for ds, source_csv, df in datasets:
        topks = sorted(df["topk"].dropna().unique().tolist())
        exps_present = df["experiment"].unique().tolist()
        ordered_exps = [e for e in EXPERIMENT_ORDER if e in exps_present] + [
            e for e in exps_present if e not in EXPERIMENT_ORDER
        ]

        for topk in topks:
            sub_k = df[df["topk"] == topk]
            for exp in ordered_exps:
                g = sub_k[sub_k["experiment"] == exp]
                if g.empty:
                    continue
                summary_rows.append(
                    {
                        "dataset": ds,
                        "topk": int(topk),
                        "experiment": exp,
                        "n_seeds": int(len(g)),
                        "final_acc_mean": round(g["final_test_acc"].mean() * 100.0, 2),
                        "final_acc_std": round(g["final_test_acc"].std(ddof=1) * 100.0, 2) if len(g) > 1 else 0.0,
                        "final_acc_min": round(g["final_test_acc"].min() * 100.0, 2),
                        "final_f1_mean": round(g["final_test_macro_f1"].mean() * 100.0, 2),
                        "final_f1_std": round(g["final_test_macro_f1"].std(ddof=1) * 100.0, 2) if len(g) > 1 else 0.0,
                        "val_acc_mean": round(g["test_acc_at_best_val"].mean() * 100.0, 2),
                        "val_acc_std": round(g["test_acc_at_best_val"].std(ddof=1) * 100.0, 2) if len(g) > 1 else 0.0,
                        "val_f1_mean": round(g["test_macro_f1_at_best_val"].mean() * 100.0, 2),
                        "val_f1_std": round(g["test_macro_f1_at_best_val"].std(ddof=1) * 100.0, 2) if len(g) > 1 else 0.0,
                        "source_file": source_csv.name,
                    }
                )

            g_main = sub_k[sub_k["experiment"] == "dual_cpe4"].set_index("seed")
            g_nocpe = sub_k[sub_k["experiment"] == "dual_no_cpe"].set_index("seed")
            g_pos = sub_k[sub_k["experiment"] == "pos_only_cpe4"].set_index("seed")
            if g_main.empty:
                continue

            row = {
                "dataset": ds,
                "topk": int(topk),
                "dual_cpe4_final_acc": round(g_main["final_test_acc"].mean() * 100.0, 2),
                "dual_cpe4_final_f1": round(g_main["final_test_macro_f1"].mean() * 100.0, 2),
                "dual_cpe4_val_acc": round(g_main["test_acc_at_best_val"].mean() * 100.0, 2),
                "dual_cpe4_val_f1": round(g_main["test_macro_f1_at_best_val"].mean() * 100.0, 2),
            }

            def add_paired(prefix: str, other: pd.DataFrame) -> None:
                common = g_main.index.intersection(other.index)
                if len(common) == 0:
                    return
                for col, tag in [
                    ("final_test_acc", "final_acc"),
                    ("final_test_macro_f1", "final_f1"),
                    ("test_acc_at_best_val", "val_acc"),
                    ("test_macro_f1_at_best_val", "val_f1"),
                ]:
                    diff = (g_main.loc[common, col] - other.loc[common, col]) * 100.0
                    w = int((diff > 1e-6).sum())
                    t = int((diff.abs() <= 1e-6).sum())
                    l = int((diff < -1e-6).sum())
                    row[f"d_{prefix}_{tag}"] = round(diff.mean(), 2)
                    if tag in ("final_acc", "val_acc"):
                        row[f"wtl_{prefix}_{tag}"] = f"{w}/{t}/{l}"

            add_paired("vs_no_cpe", g_nocpe)
            add_paired("vs_pos_only", g_pos)
            ablation_rows.append(row)

    summary_path = output_root / "all_datasets_summary.csv"
    ablation_path = output_root / "all_datasets_ablation.csv"
    output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.DataFrame(ablation_rows).to_csv(ablation_path, index=False)
    return summary_path, ablation_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate final FCA-GNN suite outputs across datasets.")
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    summary_path, ablation_path = summarize(args.output_root)
    print(f"Wrote cross-dataset summary:  {summary_path}")
    print(f"Wrote cross-dataset ablation: {ablation_path}")


if __name__ == "__main__":
    main()
