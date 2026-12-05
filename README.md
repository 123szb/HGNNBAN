# HGNNBAN：面向抗抑郁药物研究的药物–靶点相互作用预测

HGNNBAN 是一个基于 PyTorch 的药物–靶点相互作用（DTI）预测框架。模型输入药物的简化分子线性输入规范（SMILES）和靶蛋白的氨基酸序列，输出配对的相互作用预测分数。仓库提供模型代码、BindingDB 的五组跨域划分、已训练的权重和案例数据。

## 模型框架

![HGNNBAN 模型框架](assets/hgnnban-framework.png)

## 安装

在能调用 Conda 和 Git LFS 的 Windows CMD 中执行以下命令。当前依赖清单对应 Windows 64 位、Python 3.11.9 及 CUDA 11.8 版 PyTorch 和 DGL。 [依赖版本](requirements.txt)

```
git lfs install
git clone https://github.com/123szb/HGNNBAN.git
cd HGNNBAN
conda create -n hgnnban python=3.11.9
conda activate hgnnban
python -m pip install --no-deps -r requirements.txt
```

Git LFS 配置完成后，克隆仓库时会下载权重。如果已有的本地仓库只拿到了权重指针，在仓库根目录补下载。

```
git lfs pull
```

运行完整模型需要能访问预训练模型，或已有本地缓存。

| 用途 | 预训练模型 |
| --- | --- |
| 药物编码 | `DeepChem/ChemBERTa-77M-MTR` |
| 蛋白质编码 | `esm1b_t33_650M_UR50S` |

下面的命令均从仓库根目录运行。使用「命令格式」时，请把其中的路径和数值换成自己的设置。「可运行示例」使用仓库提供的文件，可以整块复制到 CMD。

## 数据预处理

准备带表头的输入 CSV。

| 表头 | 内容 |
| --- | --- |
| `SMILES` | RDKit 可解析的分子结构 |
| `Protein` | 蛋白质氨基酸序列 |
| `Y` | 相互作用标签，1 为正例，0 为负例 |

打开预处理脚本，修改文件末尾的主程序。 [inductive_split.py](preprocessing/clustering/inductive_split.py)

| 修改位置 | 怎么填 |
| --- | --- |
| `pd.read_csv(...)` | 写入自己的输入 CSV 路径 |
| `hi_cluster_split(...)` | 药物和蛋白质的默认聚类阈值均为 0.6 |
| `unseen_cluster_pair_test_split(...)` | 默认种子为 16。目标域分别抽取约 40% 的药物簇和蛋白质簇 |
| 三处 `to_csv(...)` | 先创建输出目录，再分别填写三个 CSV 的保存路径，例如放在 `runs\split\seed16` |

设置完路径后，在编辑器点击运行，或执行以下固定命令。

```
python preprocessing\clustering\inductive_split.py
```

以下以种子 16 的文件名为例。脚本保留原有列，并增加药物和靶点的簇编号。

| 输出文件 | 含义 | 对应训练参数 |
| --- | --- | --- |
| `source_train_bindingDB16.csv` | 源域训练集 | `--train_path` |
| `target_train_bindingDB16.csv` | 目标域适配集 | `--val_path` |
| `target_test_bindingDB16.csv` | 目标域评估集 | `--test_path` |

仓库已经提供第 8、10、12、14 和 16 组划分，可直接选择一组训练。 [数据划分](DATA/) · [预处理说明](preprocessing/README.md)

## 训练模型

**命令格式**

```
python inductive_mode\run_model.py ^
  --train_path "源域训练集.csv" ^
  --val_path "目标域适配集.csv" ^
  --test_path "目标域评估集.csv" ^
  --seed "随机种子" ^
  --mode inductive ^
  --output_path "结果目录"
```

**可运行示例**

```
python inductive_mode\run_model.py ^
  --train_path "DATA\seed16\source_train_bindingDB16.csv" ^
  --val_path "DATA\seed16\target_train_bindingDB16.csv" ^
  --test_path "DATA\seed16\target_test_bindingDB16.csv" ^
  --seed 16 ^
  --mode inductive ^
  --output_path "runs\train\seed16"
```

训练时可以在命令行指定结果目录，该目录会覆盖配置中的输出目录。省略这个参数时，使用配置文件中的目录。最佳权重、最后一轮权重和评估表都写入同一个目录，文件名由训练脚本生成。

| 训练输出与设置 | 参数、路径或文件名 |
| --- | --- |
| 命令行输出目录参数 | `--output_path` |
| 配置文件中的默认目录项 | `RESULT.OUTPUT_DIR` |
| 示例结果目录 | `runs\train\seed16` |
| 最佳模型权重 | `best_model_hyper_epoch_<epoch>.pth` |
| 最后一轮权重 | `model_hyper_epoch_<epoch>.pth` |
| 测试指标表 | `test_hyper_markdowntable.txt` |

后续预测时，将最佳权重文件的完整路径填入预测命令的权重参数。

## 单独运行预测

### 用已有权重给候选配对打分

候选 CSV 提供分子结构和蛋白质序列两列，表头为 SMILES 和 Protein。下面的示例使用第 16 组权重，预测血清素与人源 5-HT1A 受体的相互作用。

**命令格式**

```
python inductive_mode\predict_prob.py ^
  --test_path "候选配对.csv" ^
  --trained_model "已有模型权重.pth" ^
  --save_dir "预测结果.csv"
```

**可运行示例**

```
python inductive_mode\predict_prob.py ^
  --test_path "case_study\data\data.csv" ^
  --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" ^
  --save_dir "runs\serotonin_prediction.csv"
```

| 预测结果 | 路径或列名 |
| --- | --- |
| 输出 CSV | `runs\serotonin_prediction.csv` |
| 相互作用预测概率 | `pred` |

CSV 按预测概率从高到低排列。给自己的候选配对打分时，换成对应的输入文件即可。

### 用训练后的权重预测带标签的测试集

测试集要提供 SMILES、Protein 和 Y 三列。运行前，把配置文件中用于保存指标的目录设为本机可写的位置。 [HGNNBAN_DA.yaml](inductive_mode/HGNNBAN_DA.yaml)

| 配置项 | 示例值 |
| --- | --- |
| `RESULT.OUTPUT_DIR` | `runs/seed16_evaluation` |

**命令格式**

```
python inductive_mode\predict.py ^
  --test_path "带标签的测试集.csv" ^
  --trained_model "最佳模型权重.pth" ^
  --save_dir "预测结果.csv"
```

**可运行示例**

```
if not exist runs mkdir runs
python inductive_mode\predict.py ^
  --test_path "DATA\seed16\target_test_bindingDB16.csv" ^
  --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" ^
  --save_dir "runs\seed16_test_predictions.csv"
```

| 输出 | 保存位置 |
| --- | --- |
| 配对预测 CSV | `--save_dir` |
| 测试指标表 | `RESULT.OUTPUT_DIR` |

使用自己刚训练的模型时，把示例权重路径换成该次训练的最佳权重。用 CUDA 保存的权重需要在兼容的 CUDA 环境中加载。两个预测入口都使用默认 YAML 文件，模型结构设置须与权重匹配。 [训练与预测说明](inductive_mode/README.md)

## BAN 注意力分析

输入 CSV 提供 SMILES 和 Protein，使用启用了 BAN 的模型配置。起始行从 0 计数，0 表示表头下的第一条记录。示例只分析这一条记录。

**命令格式**

```
python inductive_mode\ban_atom_residue_attention.py ^
  --input_csv "配对表.csv" ^
  --trained_model "权重.pth" ^
  --config "配置.yaml" ^
  --row_index "起始行" ^
  --num_rows "记录数" ^
  --output_root "结果根目录" ^
  --device auto
```

**可运行示例**

```
python inductive_mode\ban_atom_residue_attention.py ^
  --input_csv "case_study\data\data.csv" ^
  --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" ^
  --config "inductive_mode\HGNNBAN_DA.yaml" ^
  --row_index 0 ^
  --num_rows 1 ^
  --output_root "runs\ban_attention" ^
  --device auto
```

| 输出 | 路径或文件名 |
| --- | --- |
| 本次运行目录 | `runs\ban_attention\ban_<时间戳>` |
| 药物原子注意力 | `atom_attention.csv` |
| 蛋白质残基注意力 | `residue_attention.csv` |

每条配对的文件保存在该次运行目录下的子目录中，包括蛋白质窗口权重和可视化图。直接用编辑器运行时，可以在脚本开头设置路径、起始行和记录数。 [注意力脚本](inductive_mode/ban_atom_residue_attention.py)

## SHAP 分析

输入 CSV 同样提供 SMILES 和 Protein。分析使用启用 HGCN、预训练特征融合和 BAN 的完整模型。下面仍以案例表的第一条配对为例。

**命令格式**

```
python inductive_mode\shap_interpret.py ^
  --input_csv "配对表.csv" ^
  --trained_model "权重.pth" ^
  --config "配置.yaml" ^
  --row_index "起始行" ^
  --num_rows "记录数" ^
  --output_dir "结果目录"
```

**可运行示例**

```
python inductive_mode\shap_interpret.py ^
  --input_csv "case_study\data\data.csv" ^
  --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" ^
  --config "inductive_mode\HGNNBAN_DA.yaml" ^
  --row_index 0 ^
  --num_rows 1 ^
  --output_dir "runs\shap"
```

| 输出或设置 | 路径、文件名或参数 |
| --- | --- |
| 示例结果目录 | `runs\shap` |
| 分子超边贡献 | `hyperedge_shap_weights.csv` |
| 蛋白质片段贡献 | `protein_shap_weights.csv` |
| 蛋白质片段长度 | `--protein_segment_size` |
| 排列采样次数 | `--n_permutations` |

结果目录还包含可视化图。再次运行时使用新目录。直接用编辑器运行时，可在脚本开头设置输入、权重、起始行、记录数和输出位置。 [SHAP 脚本](inductive_mode/shap_interpret.py)

## 修改超参数

训练超参数在 YAML 文件里修改。 [HGNNBAN_DA.yaml](inductive_mode/HGNNBAN_DA.yaml)

各模块的默认设置定义在 Python 配置文件里。 [configs.py](inductive_mode/configs.py)

## 在编辑器中运行

在 VS Code 或 PyCharm 中选择已安装依赖的 Python 环境，并将工作目录设为仓库根目录。预处理按上文改好路径后可直接运行。BAN 和 SHAP 可先在脚本开头检查以下设置，再点击运行。

| 设置 | BAN 注意力脚本 | SHAP 脚本 |
| --- | --- | --- |
| 输入 CSV | `INPUT_CSV` | `DEFAULT_INPUT_CSV` |
| 模型权重 | `TRAINED_MODEL` | `DEFAULT_TRAINED_MODEL` |
| 起始行 | `ROW_INDEX` | `DEFAULT_ROW_INDEX` |
| 分析记录数 | `NUM_ROWS` | `DEFAULT_NUM_ROWS` |
| 结果目录 | `OUTPUT_ROOT` | `OUTPUT_ROOT` |

使用编辑器的运行配置传参时，把脚本名后面的参数填到参数栏。CMD 示例行末的续行符只用于终端。

## 其他实验

- [消融实验](ablation_study/README.md)
- [数据分布可视化](data_distribution/README.md)
- [血清素与人源 5-HT1A 案例](case_study/README.md)
- [FDA 药物虚拟筛选与分子对接](Drug_screening_and_docking/README.md)
- [大鼠 5-HT1A 配体找回](known_ligand_recall/README.md)
