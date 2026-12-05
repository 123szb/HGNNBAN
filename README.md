# HGNNBAN：面向抗抑郁药物研究的药物–靶点相互作用预测

HGNNBAN 是一个基于 PyTorch 的药物–靶点相互作用（DTI）预测框架。模型输入药物的简化分子线性输入规范（SMILES）和靶蛋白的氨基酸序列，输出配对的相互作用预测分数。仓库提供模型代码、BindingDB 的五组跨域划分、已训练的权重和案例数据。

## 模型框架

![HGNNBAN 模型框架](assets/hgnnban-framework.png)

## 安装

以下命令适用于 Windows 64 位环境，依赖清单采用 Python 3.11.9 和 CUDA 11.8 版的 PyTorch、DGL。在能调用 Conda 和 Git LFS 的 Windows CMD 中执行。

```cmd
git lfs install
git clone https://github.com/123szb/HGNNBAN.git
cd HGNNBAN
conda create -n hgnnban python=3.11.9
conda activate hgnnban
python -m pip install --no-deps -r requirements.txt
```

具体版本见 [requirements.txt](requirements.txt)。模型权重通过 Git LFS 下载。已有本地仓库时，可在根目录运行 `git lfs pull` 获取权重。运行下文的完整模型示例需要能加载 `DeepChem/ChemBERTa-77M-MTR` 和 `esm1b_t33_650M_UR50S` 的预训练权重，首次运行可以联网下载，也可以提前缓存。

以下 CMD 示例均从仓库根目录运行。在 VS Code 或 PyCharm 中使用这些示例时，选择已安装依赖的 Python 环境，将工作目录设为仓库根目录，并把命令里脚本路径之后的参数填入运行配置。

## 数据预处理

自己的数据需整理成有表头的 CSV，包含 `SMILES`、`Protein` 和 `Y` 三列。`SMILES` 使用 RDKit 可解析的分子结构，`Protein` 存放氨基酸序列，`Y` 用 `1` 表示正例、`0` 表示负例。

1. 打开 [inductive_split.py](preprocessing/clustering/inductive_split.py)，在文件末尾的主程序中，把 `pd.read_csv(...)` 改成自己的输入 CSV 路径。
2. 默认药物和蛋白质聚类阈值均为 `0.6`，`test_size=0.4` 指目标域采用约 40% 的药物簇和蛋白质簇，`seed=16` 指划分使用的随机种子。可在同一处调整。
3. 先建立输出目录，例如 `runs\split\seed16`，再把三处 `to_csv(...)` 的路径改到该目录。修改完成后，在编辑器直接点击运行，也可执行下列命令。

```cmd
python preprocessing\clustering\inductive_split.py
```

以第 16 组为例，填入三个输出路径时可沿用下面的文件名。脚本在原有列之外加入 `drug_cluster` 和 `target_cluster`。

| 输出文件 | 训练时的用途 |
| --- | --- |
| `source_train_bindingDB16.csv` | 源域训练集，传给 `--train_path` |
| `target_train_bindingDB16.csv` | 目标域适配集，传给 `--val_path` |
| `target_test_bindingDB16.csv` | 目标域评估集，传给 `--test_path` |

仓库的 [DATA](DATA/) 已提供第 8、10、12、14 和 16 组划分，选用其中一组即可直接训练。更多路径设置见 [预处理说明](preprocessing/README.md)。

## 训练模型

使用 [run_model.py](inductive_mode/run_model.py) 训练。以下示例读取第 16 组数据。使用自己的划分时，把三个输入路径换成上一节生成的 CSV，并设置本次的 `--seed` 和结果目录。

```cmd
python inductive_mode\run_model.py --train_path "DATA\seed16\source_train_bindingDB16.csv" --val_path "DATA\seed16\target_train_bindingDB16.csv" --test_path "DATA\seed16\target_test_bindingDB16.csv" --seed 16 --mode inductive --output_path "runs\train\seed16"
```

训练结束后，在 `runs\train\seed16` 中可找到最佳权重 `best_model_hyper_epoch_<epoch>.pth`、最后一轮权重和评估表。后续预测时，把 `--trained_model` 指向实际保存的最佳权重文件。

## 单独运行预测

### 用已训练权重给候选配对打分

用 [predict_prob.py](inductive_mode/predict_prob.py) 加载已有权重。输入 CSV 只需 `SMILES` 和 `Protein`。以下示例使用仓库提供的权重，给血清素与人源 5-HT1A 的配对打分。

```cmd
python inductive_mode\predict_prob.py --test_path "case_study\data\data.csv" --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" --save_dir "runs\serotonin_prediction.csv"
```

`--save_dir` 填完整的输出 CSV 路径。结果中的 `pred` 是模型预测的相互作用概率，表格按概率从高到低排列。换成自己的候选数据时，修改 `--test_path` 即可使用同一份权重。

### 用训练后的权重预测带标签的测试集

每次训练后，可用 [predict.py](inductive_mode/predict.py) 单独导出带 `Y` 标签的测试集预测和指标表。先将 [HGNNBAN_DA.yaml](inductive_mode/HGNNBAN_DA.yaml) 中的 `RESULT.OUTPUT_DIR` 设为本机可写的目录，例如 `runs/seed16_evaluation`。以下示例使用仓库提供的权重。换成自己刚训练的模型时，修改 `--trained_model` 即可。

```cmd
if not exist runs mkdir runs
python inductive_mode\predict.py --test_path "DATA\seed16\target_test_bindingDB16.csv" --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" --save_dir "runs\seed16_test_predictions.csv"
```

预测 CSV 写到 `--save_dir`，指标表写到 `RESULT.OUTPUT_DIR`。使用 CUDA 保存的权重时，`predict.py` 需要兼容的 CUDA 环境。两个预测入口均读取 `HGNNBAN_DA.yaml`，其中的模型设置须和权重一致。

## BAN 注意力分析

使用 [ban_atom_residue_attention.py](inductive_mode/ban_atom_residue_attention.py) 查看模型关注的药物原子和蛋白质序列区域。输入 CSV 包含 `SMILES` 和 `Protein`，模型配置中需启用 `BCN.USE`。`--row_index 0` 对应表头后的第一条记录，`--num_rows 1` 表示只分析这一条。

```cmd
python inductive_mode\ban_atom_residue_attention.py --input_csv "case_study\data\data.csv" --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" --config "inductive_mode\HGNNBAN_DA.yaml" --row_index 0 --num_rows 1 --output_root "runs\ban_attention" --device auto
```

结果在 `runs\ban_attention\ban_<时间戳>` 下。每条配对的子目录包含 `atom_attention.csv`、`residue_attention.csv`、蛋白质窗口权重和可视化图。在编辑器直接运行时，可以在脚本顶部设置 `INPUT_CSV`、`TRAINED_MODEL`、`CONFIG_PATH`、`ROW_INDEX`、`NUM_ROWS` 和 `OUTPUT_ROOT`。

## SHAP 分析

使用 [shap_interpret.py](inductive_mode/shap_interpret.py) 分析分子超边和蛋白质片段对预测分数的贡献。输入同样包含 `SMILES` 和 `Protein`。此入口使用启用 HGCN、预训练特征融合和 BAN 的完整模型。下面仍以案例 CSV 的第一条配对为例。

```cmd
python inductive_mode\shap_interpret.py --input_csv "case_study\data\data.csv" --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" --config "inductive_mode\HGNNBAN_DA.yaml" --row_index 0 --num_rows 1 --output_dir "runs\shap"
```

结果目录包含 `hyperedge_shap_weights.csv`、`protein_shap_weights.csv` 和可视化图。再次运行时，将 `--output_dir` 换成尚未保存结果的目录。蛋白质片段长度和采样次数可用 `--protein_segment_size` 和 `--n_permutations` 调整。

若在编辑器中直接运行，先设置脚本顶部的 `DEFAULT_INPUT_CSV`、`DEFAULT_TRAINED_MODEL`、`DEFAULT_ROW_INDEX`、`DEFAULT_NUM_ROWS` 和 `OUTPUT_ROOT`。

## 修改超参数

[configs.py](inductive_mode/configs.py) 定义各模块的默认参数，[HGNNBAN_DA.yaml](inductive_mode/HGNNBAN_DA.yaml) 覆盖本项目训练所用的设置。日常调整可直接改 YAML，也可以把需要修改的项写到单独的 YAML 文件，在训练命令末尾加 `--config "my_config.yaml"`。

| 想改的设置 | 对应配置项 |
| --- | --- |
| 批量大小、训练轮数、学习率 | `SOLVER.BATCH_SIZE`、`SOLVER.MAX_EPOCH`、`SOLVER.LR` |
| 超图或普通图编码、药物节点上限 | `DRUG.USE_HYPERGRAPH`、`DRUG.MAX_NODES` |
| 蛋白质卷积的通道数和卷积核大小 | `PROTEIN.NUM_FILTERS`、`PROTEIN.KERNEL_SIZE` |
| 预训练特征融合、BAN 开关和注意力头数 | `FUSION.USE`、`BCN.USE`、`BCN.HEADS` |
| CDAN 开关、启用轮次、损失权重 | `DA.USE`、`DA.INIT_EPOCH`、`DA.BETA` |

训练按 `configs.py`、`HGNNBAN_DA.yaml`、`--config` 的顺序合并配置。命令行的 `--seed` 和 `--output_path` 分别覆盖随机种子和结果目录。加载自己训练的权重做预测或解释分析时，使用与训练一致的模型结构设置。

## 其他实验

- [消融实验](ablation_study/README.md)
- [数据分布可视化](data_distribution/README.md)
- [血清素与人源 5-HT1A 案例](case_study/README.md)
- [FDA 药物虚拟筛选与分子对接](Drug_screening_and_docking/README.md)
- [大鼠 5-HT1A 配体找回](known_ligand_recall/README.md)
