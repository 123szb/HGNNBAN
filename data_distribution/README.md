# 源域与目标域分布可视化

本目录使用药物指纹与蛋白质三肽描述符绘制 t-SNE 图，展示 BindingDB 划分 8 的源域训练集和目标域评估集在同一二维投影中的分布。

## 文件

| 文件 | 内容 |
| --- | --- |
| `extract_features.py` | 从 `SMILES`、`Protein` 和 `Y` 提取描述符 |
| `inductive_train_8_features.csv` | 源域训练配对的特征 |
| `inductive_target_test_8_features.csv` | 目标域评估配对的特征 |
| `plot_tsnes.py` | 合并两份特征后拟合 t-SNE 并绘图 |
| `bindingDB_inductive_st_tsne_domains.png` | 已保存的分布图 |

## 输入与依赖

特征提取需要 RDKit、NumPy、pandas、scikit-learn、SciPy 和 tqdm。绘图需要 NumPy、pandas、scikit-learn 和 Matplotlib。输入 CSV 至少包含 `SMILES`、`Protein` 和 `Y`，可使用 [DATA/seed8](../DATA/seed8/) 中的对应文件。

## 提取特征

在编辑器打开 `extract_features.py`。第 71 行的 `pd.read_csv` 设置输入路径，第 92 行的 `to_csv` 设置输出路径，使用完整路径后即可直接点击运行。

| 提取对象 | 第 71 行输入文件 | 第 92 行输出文件名示例 |
| --- | --- | --- |
| 源域训练配对 | `DATA/seed8/source_train_bindingDB8.csv` | `data_distribution/source_train_features_new.csv` |
| 目标域评估配对 | `DATA/seed8/target_test_bindingDB8.csv` | `data_distribution/target_test_features_new.csv` |

表中路径以仓库根目录为起点，在编辑器中可填写对应的绝对路径。分别设置两组输入和输出，各运行一次即可得到两份特征文件。

脚本保存了原机器的输入路径。提取新特征时，使用上表中的输入和新输出文件名。

Windows 命令提示符也可从仓库根目录运行。

```cmd
python data_distribution\extract_features.py
```

## 绘制分布图

在编辑器打开 `plot_tsnes.py`，设置以下三个位置后点击运行。

| 位置 | 设置 |
| --- | --- |
| 第 15 行 | 源域特征路径，可设为 `folder / "source_train_features_new.csv"` |
| 第 18 行 | 目标域特征路径，可设为 `folder / "target_test_features_new.csv"` |
| 第 42 行 | 图片输出路径，可设为 `folder / "bindingDB_tsne_new.png"` |

`folder` 表示本目录。使用已提供的特征时，第 15 行和第 18 行分别填写 `folder / "inductive_train_8_features.csv"` 和 `folder / "inductive_target_test_8_features.csv"`。脚本目前在这两行保存了本机的绝对路径，可按上表修改。

Windows 命令提示符运行方式如下，工作目录为仓库根目录。

```cmd
python data_distribution\plot_tsnes.py
```

