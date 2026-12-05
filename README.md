# HGNNBAN：面向抗抑郁药物研究的药物–靶点相互作用预测

HGNNBAN 是一个基于 PyTorch 的药物–靶点相互作用（DTI）预测框架。给定候选药物的简化分子线性输入规范（SMILES）和蛋白质氨基酸序列，模型输出两者的相互作用预测分数。仓库提供训练和预测代码、BindingDB 的五组跨域划分、已训练的模型权重及案例研究数据。

## 模型框架

![HGNNBAN 总体架构、分子超图卷积和条件域对抗训练示意图](assets/hgnnban-framework.png1)

- **a. 总体架构。** 药物侧融合分子超图和 ChemBERTa 特征，蛋白质侧融合一维卷积和 ESM-1b 特征。双线性注意力网络（BAN）学习原子与蛋白质局部区域之间的关联，分类器据此给出预测分数。
- **b. 分子超图卷积。** 环、官能团和局部原子邻域形成超边。每条超边汇集成员原子的特征，再把结构信息传回成员原子。
- **c. 条件域对抗学习。** 训练时，条件域对抗网络（CDAN）结合配对特征和类别预测概率进行域对齐，利用源域样本和无标签的目标域适配样本缩小分布差异。

## 安装

下面的命令适用于 Windows 64 位环境，使用 Python 3.11.9 和 CUDA 11.8 版的 PyTorch 与 DGL。请在能调用 Conda 和 Git LFS 的 Windows CMD 中运行。依赖版本和 `--no-deps` 的用法见 [requirements.txt](requirements.txt)。

```cmd
git lfs install
git clone https://github.com/123szb/HGNNBAN.git
cd HGNNBAN
conda create -n hgnnban python=3.11.9
conda activate hgnnban
python -m pip install --no-deps -r requirements.txt
```

模型权重由 Git LFS 管理。如果在配置 Git LFS 前已克隆仓库，可在仓库根目录运行 `git lfs pull` 下载权重。首次使用特征融合时，需要下载或提前缓存 `DeepChem/ChemBERTa-77M-MTR` 和 `esm1b_t33_650M_UR50S` 的预训练权重。

## 数据

[DATA](DATA/) 包含编号为 8、10、12、14 和 16 的五组 BindingDB 跨域划分。每组提供源域训练集、目标域适配集和目标域评估集。训练和带标签评估的 CSV 包含 `SMILES`、`Protein` 和二元标签 `Y`。给新候选配对打分时，CSV 提供 `SMILES` 和 `Protein` 即可。

## 快速预测

在仓库根目录运行以下命令，使用第 16 组已训练权重预测血清素与人源 5-HT1A 受体的相互作用。

```cmd
python inductive_mode\predict_prob.py --test_path "case_study\data\data.csv" --trained_model "inductive_mode\trained_models\seed16\best_model_hyper_epoch_96.pth" --save_dir "runs\serotonin_prediction.csv"
```

结果保存在 `runs\serotonin_prediction.csv`，`pred` 列是模型预测的相互作用分数。使用自己的候选配对时，将 `--test_path` 换成对应的 CSV。

## 跨域训练

下面以第 8 组划分为例。`--train_path`、`--val_path` 和 `--test_path` 分别接收源域训练集、目标域适配集和目标域评估集，训练权重和评估结果保存到 `--output_path` 指定的位置。

```cmd
python inductive_mode\run_model.py --train_path "DATA\seed8\source_train_bindingDB8.csv" --val_path "DATA\seed8\target_train_bindingDB8.csv" --test_path "DATA\seed8\target_test_bindingDB8.csv" --seed 8 --mode inductive --output_path "runs\full\seed8"
```

用已训练权重预测带 `Y` 标签的测试集时，使用 `predict.py`。参数和输出文件见 [训练与预测说明](inductive_mode/README.md)。

在 VS Code 或 PyCharm 中运行时，选择已安装依赖的 Python 环境，将工作目录设为仓库根目录。需要传参的脚本可将示例中的 `--` 参数填入运行配置。提供默认参数的数据处理和分析脚本可按子目录说明设置路径后直接运行。

## 目录导航

| 目录 | 内容 |
| --- | --- |
| [preprocessing](preprocessing/README.md) | BindingDB 跨域聚类划分 |
| [inductive_mode](inductive_mode/README.md) | 模型训练、预测和权重 |
| [ablation_study](ablation_study/README.md) | 普通图编码对照和关闭特征融合、BAN、CDAN 的消融实验 |
| [data_distribution](data_distribution/README.md) | 源域和目标域的特征提取与 t-SNE 分布图 |
| [case_study](case_study/README.md) | 血清素–人源 5-HT1A 实验复合物的 BAN 注意力分析 |
| [Drug_screening_and_docking](Drug_screening_and_docking/README.md) | FDA 药物虚拟筛选与地氯雷他定分子对接 |
| [known_ligand_recall](known_ligand_recall/README.md) | 大鼠 5-HT1A 配体找回实验的候选数据与预测入口 |
