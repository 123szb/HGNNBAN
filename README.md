# HGNNBAN：面向抗抑郁药物研究的药物–靶点相互作用预测

HGNNBAN 输入小分子的简化分子线性输入规范（SMILES）和蛋白质氨基酸序列，输出药物–靶点相互作用（DTI）的预测分数。仓库包含模型代码、BindingDB 的五组跨域划分、训练权重及案例研究数据。

## 模型框架

- **药物表示**。以原子为节点，将环、官能团和局部原子邻域构建成超边。超图卷积在原子与超边之间传递信息，得到的原子特征与 ChemBERTa 的分子表示融合。
- **蛋白质表示**。一维卷积提取局部序列特征，ESM-1b 提供预训练的蛋白质序列表示。
- **配对预测**。双线性注意力网络（BAN）学习药物原子与蛋白质局部区域的关联，分类器据此预测相互作用。跨域训练使用条件域对抗学习（CDAN），利用目标域适配样本缩小源域与目标域的表示差异。
![Uploading image.png…]()

## 环境准备

可用 Python 3.11 创建独立环境。从与本机匹配的 PyTorch 和 DGL 安装组合开始，再安装其他依赖。本机已有的环境包含 Python 3.11.9、PyTorch 2.1.0+cu118、DGL 2.2.1+cu118、DGL-LifeSci 0.3.2 和 DHG 0.9.5，可作为环境配置参考。

| 用途 | 依赖 |
| --- | --- |
| 模型训练和预测 | `torch`、`dgl`、`dgllife`、`dhg`、`transformers`、`fair-esm` |
| 分子与数据处理 | `rdkit`、`numpy`、`pandas`、`scipy`、`scikit-learn`、支持 Parquet 的 `pyarrow` |
| 配置和结果输出 | `yacs`、`prettytable`、`tqdm` |
| 案例和分布绘图 | `matplotlib`、`pillow` |

首次运行时需要访问或提前缓存 `DeepChem/ChemBERTa-77M-MTR` 和 `esm1b_t33_650M_UR50S` 的预训练权重。训练和预测脚本会根据 CUDA 可用性选择 GPU 或 CPU。分子对接所需软件及归档参数见[虚拟筛选与对接](Drug_screening_and_docking/README.md)。

## 怎么运行脚本

在 VS Code 或 PyCharm 中打开项目，选择已安装依赖的 Python 环境。使用仓库相对路径时，把运行配置的工作目录设为仓库根目录。

| 运行方式 | 对应脚本 |
| --- | --- |
| 直接点运行 | `inductive_split.py`、`extract_features.py` 和 `plot_tsnes.py` 从脚本内部读取路径。默认路径适用时可直接点运行，更换机器或数据时先更新输入和输出位置。 |
| 设好默认值后直接点运行 | `ban_atom_residue_attention.py`、`shap_interpret.py`、`screen_lipinski_boiled_egg.py` 和 `generate_mol2_3d.py` 都提供默认参数。使用自己的数据或模型时，先在脚本里填好对应设置。 |
| 先填写运行参数 | `run_model.py`、`predict.py` 和 `predict_prob.py` 的数据或权重路径是必填项。可在编辑器的运行配置里填写参数，或使用文档给出的 Windows CMD 命令。 |

## 数据与快速开始

归档数据在 [DATA](DATA/) 下，包含编号 8、10、12、14、16 的 BindingDB 划分。带标签的 CSV 使用 `SMILES`、`Protein` 和二元标签 `Y`。每个划分包含源域训练集、目标域适配集和目标域评估集。对无标签候选配对打分时，CSV 需要 `SMILES` 和 `Protein` 两列。

在仓库根目录打开 Windows CMD，使用示例中的第 16 组权重给血清素–人源 5-HT1A 配对打分。

```cmd
python inductive_mode\predict_prob.py --test_path "case_study\data\data.csv" --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" --save_dir "runs\serotonin_prediction.csv"
```

输出 CSV 的 `pred` 列是相互作用预测分数。训练、加载权重和配置参数的用法见[训练与预测](inductive_mode/README.md)。

## 目录导航

| 目录 | 内容                             |
| --- |--------------------------------|
| [`preprocessing/`](preprocessing/README.md) | BindingDB 跨域聚类划分和输入格式          |
| [`inductive_mode/`](inductive_mode/README.md) | 超图与普通图编码、模型训练、预测和权重            |
| [`ablation_study/`](ablation_study/README.md) | 普通图编码对照及关闭特征融合、BAN 和 CDAN 的结果  |
| [`data_distribution/`](data_distribution/README.md) | 源域与目标域的特征提取和 t-SNE 分布图         |
| [`case_study/`](case_study/README.md) | 血清素–人源 5-HT1A 实验复合物的 BAN 注意力分析 |
| [`Drug_screening_and_docking/`](Drug_screening_and_docking/README.md) | FDA 药物虚拟筛选及地氯雷他定的人源受体对接        |
| [`known_ligand_recall/`](known_ligand_recall/README.md) | 大鼠 5-HT1A 的已知配体找回率             |
