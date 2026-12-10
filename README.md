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
├── scripts/
│   ├── run_windows_pipeline.ps1     # Windows 一键实验脚本（支持 --min-sup-classic/-SkipPython）
│   └── run_new_datasets.ps1         # 快捷运行新增的 6 个混合型基准数据集
└── data/
    ├── raw_data/                    # 原始数据集存档
    ├── fca_categorical_inputs/      # 标准化离散输入：{dataset}/{dataset}.csv 与 {dataset}_col.csv
    ├── fca_generated_inputs/        # [Git 已忽略] Java 侧生成的概念格/CPE/二部图输入（体积较大，不上传）
    └── fca_experiment_outputs/      # FCA_GNN 训练输出（runs/ 与 results/ 汇总）
```

## 已接入的数据集与离散化说明（混合型非饱和基准）

| 数据集 | 样本数 | 特征列 | 独热维 | 类别分布 | 默认剪枝阈值（正 / 负） |
|---|---:|---:|---:|---|---|
| `german_credit` | 1,000 | 20 | 80 | `good:700; bad:300` | `50 / 50`（5% / 5%） |
| `adult` | 20,000（分层抽样） | 12 | 116 | `le_50k:15214; gt_50k:4786` | `200 / 200`（1% / 1%） |
| `bank_marketing` | 15,000（分层抽样） | 16 | 70 | `no:13245; yes:1755` | `300 / 300`（2% / 2%） |
| `cmc` | 1,473 | 9 | 30 | `no_use:629; short_term:511; long_term:333` | `15 / 15`（1% / 1%） |
| `credit_approval` | 690 | 15 | 70 | `denied:383; approved:307` | `21 / 21`（3% / 3%） |
| `heart_cleveland` | 303 | 13 | 43 | `healthy:164; disease:139` | `9 / 9`（3% / 3%） |

> 所有数值特征均使用固定先验区间（Conceptual Scaling）进行离散化，确保不同随机种子划分下零数据泄露；`chess_kr_vs_kp` 因 36 维稠密布尔组合爆炸已移出默认实验清单。

## 另一台机器运行说明

```powershell
# 1. 可选：先只跑 Java 核对这 6 个数据集的概念格规模（极快）
.\scripts\run_new_datasets.ps1 -SkipPython

# 2. 确认概念规模合理后，一键跑完 Java + RTX A5000 GPU 训练（默认只跑上述 6 个新数据集）
.\scripts\run_new_datasets.ps1
```
