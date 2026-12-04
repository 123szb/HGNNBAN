# 大鼠 5-HT1A 配体预测

使用 HGNNBAN 给大鼠 5-HT1A 的已知配体和诱饵分子打分，输出按分数降序排列的候选名单。

## 输入文件

| 文件 | 用途 |
| --- | --- |
| [`data/merge_data.csv`](data/merge_data.csv) | 预测输入，包含 `SMILES` 和 `Protein` 两列 |
| [`data/Known_ligand_molecule.csv`](data/Known_ligand_molecule.csv) | 已知配体列表 |
| [`data/Ligand_decoy_molecules.csv`](data/Ligand_decoy_molecules.csv) | 配体与诱饵的匹配记录 |
| [`result/result.csv`](result/result.csv) | 已保存的全库排序结果 |

## 生成预测结果

使用已安装项目依赖的 Python 环境。下面以仓库提供的第 16 组权重为例，在仓库根目录打开 Windows CMD 并执行下列命令。

```cmd
python inductive_mode\predict_prob.py --test_path "known_ligand_recall\data\merge_data.csv" --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" --save_dir "outputs\known_ligand_predictions.csv"
```

在编辑器中运行时，选择 `inductive_mode/predict_prob.py`，将工作目录设为仓库根目录，再把示例中的三个 `--` 参数填入运行配置。

结果保存在 `outputs/known_ligand_predictions.csv`。其中 `pred` 是药物–靶点相互作用预测分数，结果按该列降序排列。
