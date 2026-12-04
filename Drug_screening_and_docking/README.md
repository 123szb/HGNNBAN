# 人源 5-HT1A 药物筛选与对接

本目录提供药物配对预测、Lipinski 与 BOILED-Egg 筛选，以及地氯雷他定的实际 AutoDock 4 对接文件。血清素的实验结构注意力展示见 [案例分析](../case_study/README.md)。

## 输入与现有结果

| 路径 | 内容                       |
|---|--------------------------|
| FDA_data/FDAdata.csv | 药物配对输入，包含 SMILES、Protein 和药物名称等字段 |
| final_prediction_result/result.csv | 已整理的候选排序，用 Excel 打开      |
| screening_lipinski_\bb/output_boiled_egg/ | 已保存的理化筛选表                |
| docking/docking.zip | 地氯雷他定的受体、配体、对接参数、氢键和结果视图 |

以下 CMD 命令从仓库根目录执行。Python 脚本使用已安装项目依赖的环境。

## 预测相互作用分数

```cmd
python inductive_mode\predict_prob.py --test_path Drug_screening_and_docking\FDA_data\FDAdata.csv --trained_model inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth --save_dir Drug_screening_and_docking\prediction_output\result.csv
```

输出为 prediction_output/result.csv，保留药物字段并增加 pred 列，按分数降序排列。用 Excel 打开查看候选排序。--save_dir 指向完整 CSV 文件路径。

predict_prob.py 需要这三个路径参数。在编辑器中使用时，将 --test_path、--trained_model、--save_dir 及其值填写到运行配置，再点击 Run。首次运行需要能加载或已缓存 ChemBERTa 和 ESM1b。

## 筛选理化性质

screening_lipinski_bbb/screen_lipinski_boiled_egg.py 可以设置默认值后直接点击 Run。将编辑器工作目录设为仓库根目录，把 DEFAULT_INPUT 改为 Path("Drug_screening_and_docking/prediction_output/result.csv")，DEFAULT_START_RECORD 设为 1。直接运行时，可将 `--output-dir` 的默认值设为脚本旁的 `output_new`。

CMD 示例另存到 output_new：

```cmd
python Drug_screening_and_docking\screening_lipinski_bbb\screen_lipinski_boiled_egg.py --input Drug_screening_and_docking\prediction_output\result.csv --start-record 1 --output-dir Drug_screening_and_docking\screening_lipinski_bbb\output_new
```

输入至少需要 SMILES 列。脚本保留输入中的 pred 等字段。--start-record 从 1 开始，1 表示从表头后的第一条记录处理。

| 输出文件 | 内容与查看方法 |
|---|---|
| passed_lipinski_and_boiled_egg.csv | 同时通过两项筛选的记录，用 Excel 打开 |
| all_predictions_boiled_egg.csv | 全部记录及描述符、筛选标记，用 Excel 打开 |
| invalid_smiles.csv | 未能解析的记录，用 Excel 打开 |
| summary.txt | 本次筛选数量，用文本编辑器打开 |

## 生成配体三维 MOL2

使用 docking/generate_mol2_3d.py 生成新的配体结构。以中性地氯雷他定为例：

```cmd
python Drug_screening_and_docking\docking\generate_mol2_3d.py --smiles "Clc1ccc2c(c1)CCc1cccnc1C2=C1CCNCC1" --name DESLORATADINE --seed 42 --output Drug_screening_and_docking\docking\generated\desloratadine.mol2
```

输出 MOL2 可用 ChimeraX 或 PyMOL 打开。生成的结构可作为后续对接的配体输入。

在编辑器中直接点击 Run 前，设置顶部 DEFAULT_SMILES 和 DEFAULT_OUTPUT，并设置 main() 中 --name、--seed 的 default。上述例子对应名称 DESLORATADINE、种子 42 和命令中的 SMILES、输出路径。默认示例来自其他分子，使用时需要替换。

## 打开对接结果

在资源管理器中右键 docking/docking.zip，选择“全部解压缩”。建议将目标目录设为 Drug_screening_and_docking/docking/work。解压后应能看到 work/docking/receptor.pdbqt 等文件。

| 解压后的文件 | 内容与打开方式 |
|---|---|
| Hydrogen_bond.pse | 已保存的接触视图，用 PyMOL 打开 |
| best_neutral_ligand.pdb、best_neutral_ligand.pdbqt | 最终选用的配体姿势，用 ChimeraX 或 PyMOL 打开 |
| receptor_experimental.pdb | 实验受体坐标，用 ChimeraX 或 PyMOL 打开 |
| receptor_hydrogenated.pdb | 加氢受体，用 ChimeraX 或 PyMOL 打开 |
| receptor.pdbqt、ligand_neutral.pdbqt | 对接使用的受体和初始配体输入 |
| docking_parameters.txt | 对接设置，用文本编辑器打开 |
| parameters/site2/ligand_neutral_refined.dlg | 对接搜索结果，用文本编辑器或 AutoDockTools 查看 |

需要同时查看受体与最终配体时，在同一个 ChimeraX 或 PyMOL 窗口中打开 receptor_experimental.pdb 和 best_neutral_ligand.pdb。

