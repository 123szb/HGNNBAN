# 数据聚类与跨域划分

本目录包含 `clustering/inductive_split.py`，用于按药物结构和蛋白质序列的相似关系生成源域训练集、目标域适配集和目标域评估集。论文采用的五个划分保存在仓库的 `DATA/seed8`、`DATA/seed10`、`DATA/seed12`、`DATA/seed14` 和 `DATA/seed16` 中。

## 输入与依赖

输入为带表头的 CSV，至少包含以下字段。

| 字段 | 内容 |
| --- | --- |
| `SMILES` | RDKit 可解析的药物分子结构 |
| `Protein` | 蛋白质氨基酸序列 |
| `Y` | 相互作用标签，正例为 1，负例为 0 |

脚本会保留输入字段，并增加 `drug_cluster` 和 `target_cluster` 两列。

运行需要 Python、RDKit、NumPy、pandas、scikit-learn、SciPy 和 tqdm。药物和蛋白质的成对距离矩阵会载入内存。

## 运行

在编辑器中打开 `clustering/inductive_split.py`，选择已安装上述依赖的 Python 环境。输入、参数和输出路径都在文件末尾的主程序中设置。

| 位置 | 设置 |
| --- | --- |
| 第 130 行 `pd.read_csv` | 输入 CSV 的完整路径 |
| 第 131 行 `hi_cluster_split` | 药物和蛋白质的聚类阈值，当前均为 `0.6` |
| 第 132 行 `unseen_cluster_pair_test_split` | `test_size=0.4` 为目标域簇比例，`seed=16` 为本次划分编号 |
| 第 133–135 行 `to_csv` | 三份输出 CSV 的完整路径，分别对应源域训练集、目标域适配集和目标域评估集 |

先创建一个新的输出文件夹，例如 `preprocessing/outputs/seed16`，将三个 `to_csv` 的路径设到该文件夹下，并使用以下文件名。

```text
source_train_bindingDB16.csv
target_train_bindingDB16.csv
target_test_bindingDB16.csv
```

设置完成后，在编辑器点击运行。使用绝对路径可直接指定输入和输出位置。更换 `seed` 时，同时修改三个输出文件名中的编号。

也可在 Windows 命令提示符中执行。先完成上述路径设置，再从仓库根目录运行。

```cmd
python preprocessing\clustering\inductive_split.py
```

## 输出

源域训练集用于带标签训练，目标域适配集提供域适配输入，目标域评估集用于模型评价。目标域适配集与评估集按配对拆分，可以共享药物或蛋白质。

[已有数据划分](../DATA/) · [分布可视化](../data_distribution/)
