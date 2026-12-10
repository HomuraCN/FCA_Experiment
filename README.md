# FCA_Experiment

数据集预处理脚本、标准化实验数据与实验结果归档仓库，配合 `FCA`（Java 概念格/二部图构建）与 `FCA_GNN`（图 Transformer 训练与评估）使用。

## 目录结构

```text
FCA_Experiment/
├── .gitignore
├── README.md
├── code/
│   ├── download_datasets.py         # 从 UCI 官方下载原始数据集到 data/raw_data/
│   └── prepare_categorical_inputs.py# 清洗并离散化连续特征，生成标准 fca_categorical_inputs
└── data/
    ├── raw_data/                    # 原始数据集存档（german_credit, adult, chess_kr_vs_kp）
    ├── fca_categorical_inputs/      # 标准化离散输入：{dataset}/{dataset}.csv 与 {dataset}_col.csv
    ├── fca_generated_inputs/        # [Git 已忽略] Java 侧生成的概念格/CPE/二部图输入（体积较大，不上传）
    └── fca_experiment_outputs/      # FCA_GNN 训练输出（runs/ 与 results/ 汇总）
```

## 已接入的数据集与离散化说明

| 数据集 | 样本数 | 特征列数 | 独热维度 | 类别分布 | 数值特征处理方式（固定先验区间，无数据泄露） |
|---|---:|---:|---:|---|---|
| `german_credit` | 1,000 | 20 | 80 | `good:700; bad:300` | 保留 13 类别 + 4 小整数离散列；`duration_months`（≤12/13-24/25-36/>36）、`credit_amount`（<1500/1500-2499/2500-3999/≥4000）、`age_years`（<25/25-34/35-44/≥45） |
| `adult` | 48,842 | 12 | 117 | `le_50k:37155; gt_50k:11687` | 合并 train+test，`?` 替换为 `unknown`，移除采样权重 `fnlwgt` 与冗余列 `education_num`；`age`（5 箱）、`capital_gain`（0 / 1-4999 / ≥5000）、`capital_loss`（0 / 1-1999 / ≥2000）、`hours_per_week`（<35/35-40/41-49/≥50） |
| `chess_kr_vs_kp` | 3,196 | 36 | 73 | `won:1669; nowin:1527` | 纯离散特征，0 缺失值，直接标准化导出 |

## 另一台机器运行说明

1. 在另一台机器克隆/拉取本仓库（或直接复制 `data/fca_categorical_inputs/`）。
2. Java 侧生成图与概念输入（`min-sup-pos` 为 5% 冰山阈值）：
   - `german_credit`：`--label-column class --min-sup-pos 50 --min-sup-neg 1 --grading intent --skip-adjacency true`
   - `adult`：`--label-column class --min-sup-pos 2442 --min-sup-neg 1 --grading intent --skip-adjacency true`（建议配 `-Xmx8g`）
   - `chess_kr_vs_kp`：目前 Java `BuildCategoricalExperimentInput.buildPositiveLattice()` 使用无剪枝全量 `InClose3`，因 36 个活跃属性密度较高会触发堆内存溢出；需待 Java 侧接入 `InClose3Iceberg` 正概念剪枝后再生成。
3. Python 侧使用 `FCA_GNN/scripts/run_all_experiments.py` 跑 5 种子二部图实验（`--epochs 150 --topk 8 32 --skip-adjacency true --seeds 42 1 2 3 4 --device cuda`）。
