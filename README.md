# HGNNBAN 训练、预测与解释分析

本目录提供完整模型训练、已有权重预测、BAN 注意力和 SHAP 分析入口。

## 环境与输入

在已安装项目依赖的 Python 环境中运行。核心依赖包括 PyTorch、DGL、DGL-LifeSci、DeepHypergraph（dhg）、RDKit、NumPy、pandas、scikit-learn、YACS、PyArrow、Transformers、fair-esm、PrettyTable 和 tqdm。分析脚本还使用相应绘图库。启用特征融合时，需要能够加载 DeepChem/ChemBERTa-77M-MTR 和 esm1b_t33_650M_UR50S 的权重与分词器。

训练和测试集评估使用含 `SMILES`、`Protein`、`Y` 的 CSV，`Y` 为 0 或 1。给标签未知的候选配对打分时，只需 `SMILES` 和 `Protein` 两列。蛋白质序列在入口中截断至前 1022 个残基，默认药物节点上限为 130。

[DATA](../DATA/) 中提供 seed8、seed10、seed12、seed14、seed16 五个数据目录。每组数据使用以下三个文件，N 代表对应编号。

| 文件 | 参数与用途 |
| --- | --- |
| source_train_bindingDBN.csv | --train_path，源域训练集 |
| target_train_bindingDBN.csv | --val_path，目标域适配集 |
| target_test_bindingDBN.csv | --test_path，目标域评估集 |

## 在编辑器中运行

在 IDE 的运行配置中选择相应脚本和 Python 环境，将工作目录设为仓库根目录。训练和预测入口需要填写运行参数，把下方命令中脚本路径之后的 --... 内容复制到参数栏，再点击运行。

BAN 注意力和 SHAP 脚本已设置默认参数。把脚本开头的输入 CSV、权重及输出路径设为自己的位置后，即可直接点击运行。

## 训练

以下终端示例均在仓库根目录的 Windows CMD 中执行。第 8 组完整模型的训练命令为

```cmd
python inductive_mode\run_model.py --train_path DATA\seed8\source_train_bindingDB8.csv --val_path DATA\seed8\target_train_bindingDB8.csv --test_path DATA\seed8\target_test_bindingDB8.csv --seed 8 --mode inductive --output_path outputs\full\seed8
```

--seed 设置本次运行的随机种子，--output_path 指定结果目录。使用其他数据组时，同时修改三个 CSV 路径、随机种子和输出目录。

训练先读取 [configs.py](configs.py) 和 [HGNNBAN_DA.yaml](HGNNBAN_DA.yaml)，可通过 --config 传入自己的 YAML 覆盖文件。完整模型启用 DRUG.USE_HYPERGRAPH、FUSION.USE、BCN.USE 和 DA.USE，优化参数在 SOLVER 中设置。四组消融的运行方式见 [消融实验说明](../ablation_study/README.md)。

结果写入 `--output_path`。省略该参数时使用 YAML 中的 `RESULT.OUTPUT_DIR`，运行前将其设为自己的输出位置。结果目录包含最佳权重 `best_model_hyper_epoch_<epoch>.pth`、训练结束时的权重 `model_hyper_epoch_<epoch>.pth`、指标与配置 `result_hyper_metrics.pt`，以及 `train_hyper_markdowntable.txt`、`valid_hyper_markdowntable.txt`、`test_hyper_markdowntable.txt`。特征缓存保存在训练 CSV 所在目录的 `.feature_cache` 子目录。

## 训练后预测与候选配对打分

[trained_models](trained_models/) 中提供了已训练的完整模型权重。两个预测脚本均通过 `--trained_model` 指定 `.pth` 文件，并读取 [HGNNBAN_DA.yaml](HGNNBAN_DA.yaml)。YAML 中的模型设置需与训练该权重时一致。

### 每次训练后用 `predict.py` 预测带标签的测试集

训练结束时，`run_model.py` 内部会完成测试集评估。每次训练结束后，再单独运行 [predict.py](predict.py)，加载当次保存的最佳权重，对带有 `Y` 标签的测试集生成预测概率和评价指标。

先将 YAML 中的 `RESULT.OUTPUT_DIR` 设为自己的评价结果目录。以下示例使用仓库提供的 seed8 权重。评估自己训练的模型时，将 `--trained_model` 换成当次输出目录里的 `best_model_hyper_epoch_<epoch>.pth`，并将 `--test_path` 换成对应的测试集。

```cmd
if not exist outputs mkdir outputs
python inductive_mode\predict.py --test_path DATA\seed8\target_test_bindingDB8.csv --trained_model inductive_mode\trained_models\seed8\best_model_hyper_epoch_97.pth --save_dir outputs\seed8_predictions.csv
```

含预测概率 `pred` 的 CSV 写入 `--save_dir` 指定的文件。AUROC、AUPRC、F1 等指标写入 YAML 的 `RESULT.OUTPUT_DIR` 下的 `test_hyper_markdowntable_of_prediction_with_trained_model.txt`。此脚本按权重保存时的设备加载。使用 CUDA 保存的权重时，需有兼容的 CUDA 环境。

### 用 `predict_prob.py` 给标签未知的候选配对打分

[predict_prob.py](predict_prob.py) 是独立的预测入口。拿到新的候选药物和蛋白质配对时，直接加载已训练的权重即可打分。输入 CSV 只需提供 `SMILES` 和 `Protein`。将示例中的 `path\to\unlabeled_pairs.csv` 换成自己的输入文件。

```cmd
if not exist outputs mkdir outputs
python inductive_mode\predict_prob.py --test_path path\to\unlabeled_pairs.csv --trained_model inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth --save_dir outputs\candidate_predictions.csv
```

`--save_dir` 是完整的输出 CSV 路径。`pred` 列是模型预测的相互作用概率，结果按概率从高到低排列，可直接用作候选排序。

## BAN 注意力

打开 [ban_atom_residue_attention.py](ban_atom_residue_attention.py)，设置开头的 INPUT_CSV、TRAINED_MODEL、CONFIG_PATH、ROW_INDEX、NUM_ROWS 和 OUTPUT_ROOT。ROW_INDEX=0 表示表头后的第一行，NUM_ROWS 控制连续处理的配对数量。配置中需启用 BCN.USE。完成路径设置后可在 IDE 中直接点击运行。

默认输出位于 `inductive_mode\outputs\ban_attention\ban_<时间戳>\row_<编号>_<名称>\`，包括原子与残基权重 CSV、局部窗口注意力、注意力数组、分子结构和图片。修改 `OUTPUT_ROOT` 后，结果写入该位置。

## SHAP 分析

打开 [shap_interpret.py](shap_interpret.py)，设置 DEFAULT_INPUT_CSV、DEFAULT_TRAINED_MODEL、DEFAULT_ROW_INDEX、DEFAULT_NUM_ROWS 和 OUTPUT_ROOT 后直接点击运行。该脚本使用完整模型的 HGCN、特征融合和 BAN 配置。

结果保存在 OUTPUT_ROOT 中相应配对的子目录，包含 hyperedge_shap_weights.csv、protein_shap_weights.csv，以及超边、蛋白质片段和分子结构的 JPG。也可在 IDE 参数栏用 --input_csv、--trained_model、--config 和 --output_dir 覆盖对应设置。
