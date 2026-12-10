# FCA_Experiment

数据集预处理脚本、标准化实验数据与实验结果归档仓库，配合 `FCA`（Java 概念格/二部图构建）与 `FCA_GNN`（图 Transformer 训练与评估）使用。

## 目录结构

```text
FCA_Experiment/
├── .gitignore
├── README.md
├── code/                            # 数据集下载、清洗、离散化/分箱与结果汇总脚本
└── data/
    ├── raw_data/                    # 原始数据集（如 UCI .data / .csv / 压缩包）
    ├── fca_categorical_inputs/      # 标准化离散输入：{dataset}/{dataset}.csv 与 {dataset}_col.csv
    ├── fca_generated_inputs/        # [Git 已忽略] Java 侧生成的概念格/CPE/二部图输入（体积较大，不上传）
    └── fca_experiment_outputs/      # FCA_GNN 训练输出（runs/ 与 results/ 汇总）
```

## 数据流转规范

1. **`data/raw_data/{dataset}/`**
   存放原始公开数据集文件。
2. **`code/` → `data/fca_categorical_inputs/{dataset}/`**
   通过 `code/` 中的预处理脚本将原始数据清洗、数值列离散化（概念标度 / 区间分箱）后，输出 Java 侧 `BuildCategoricalExperimentInput` 所需的标准格式：
   - `{dataset}.csv`：无表头、逗号分隔、无空单元格、标签列位于约定列（默认最后一列）。
   - `{dataset}_col.csv`：单行列名，列数与 `{dataset}.csv` 一致。
3. **`FCA`（Java）→ `data/fca_generated_inputs/{dataset}_input/`**
   Java 端读取 `fca_categorical_inputs`，生成的概念格、CPE 与二部图文件输出到此目录（**已被 `.gitignore` 忽略，不提交到 Git/GitHub**）。
4. **`FCA_GNN`（Python）→ `data/fca_experiment_outputs/{dataset}_output/`**
   训练日志（`runs/`）与评估汇总（`results/summary.csv`、`results/suite_summary_*.csv`）存放于此目录。
