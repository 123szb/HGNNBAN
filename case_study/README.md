# 血清素与人源 5-HT1A 案例

本目录提供配对预测、BAN 注意力和基于 7E2Y 实验复合物的结构视图。地氯雷他定的分子对接文件见[药物筛选与对接](../Drug_screening_and_docking/README.md)。

## 输入与现有结果

| 路径 | 内容与打开方式               |
|---|-----------------------|
| data/data.csv | 待分析配对，包含 SMILES 和 Protein 两列 |
| result/result.csv | 已保存的预测表，用 Excel 或文本编辑器打开 |
| ban_attention/ | 已保存的注意力 CSV、JPG 和数值文件 |
| 7E2Y.pdb | 实验复合物，用 ChimeraX 或 PyMOL 打开 |
| protein_BAN_pocket.cxs | 带注意力着色的口袋视图，用 ChimeraX 打开 |
| protein_residue_attention_mapping.csv | 输入序列位置与结构残基编号的对应表     |
| protein_pocket_residues_5A.csv | 配体周围的残基列表             |
| 5-HT_BAN_ChemDraw.cdxml | 血清素权重图     |

## 运行预测

选择已安装项目依赖的 Python 环境。以下 CMD 命令从仓库根目录运行。

```cmd
python inductive_mode\predict_prob.py --test_path case_study\data\data.csv --trained_model inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth --save_dir case_study\result\prediction_output.csv
```

输出为 case_study/result/prediction_output.csv，pred 列是相互作用预测分数。用 Excel 打开即可查看。--save_dir 需要填写完整的 CSV 路径。

predict_prob.py 的三个路径参数都是必填项。在编辑器中运行时，把命令中 --test_path、--trained_model 和 --save_dir 后的参数填写到运行配置，随后点击 Run。

## 运行 BAN 注意力分析

ban_atom_residue_attention.py 支持设置默认值后直接点击 Run。将工作目录设为仓库根目录，并在脚本顶部设置：

| 设置项 | 本案例使用的值 |
|---|---|
| INPUT_CSV | case_study/data/data.csv |
| TRAINED_MODEL | inductive_mode/trained_models/seed16/best_model_hyper_epoch_96.pth |
| CONFIG_PATH | 保留脚本目录下 HGNNBAN_DA.yaml 的设置 |
| OUTPUT_ROOT | Path("case_study/attention_output") |
| ROW_INDEX | 0，表示表头后的第一条记录 |
| NUM_ROWS | 1，表示处理一条记录 |
| DEVICE | "auto"，也可选 "cpu" 或 "cuda" |

INPUT_CSV 和 TRAINED_MODEL 填写为 Python 字符串。也可在 CMD 中直接传入这些设置：

```cmd
python inductive_mode\ban_atom_residue_attention.py --input_csv case_study\data\data.csv --trained_model inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth --config inductive_mode\HGNNBAN_DA.yaml --row_index 0 --num_rows 1 --output_root case_study\attention_output --device auto
```

输出位于 case_study/attention_output/ban_时间标记/。其中 batch_summary.csv 列出本次处理记录，每条配对的详细文件保存在 row_开头的子目录。


首次运行需要能加载或已缓存 ChemBERTa 和 ESM1b。查看本案例的三维结果，可以在 ChimeraX 中直接打开 `protein_BAN_pocket.cxs`。
