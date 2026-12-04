# HGNNBAN 消融实验运行说明

四组消融均通过 [inductive_mode/run_model.py](../inductive_mode/run_model.py) 训练。环境和输入列要求见 [训练与预测说明](../inductive_mode/README.md)。

## 数据与配置

训练输入使用 [DATA](../DATA/) 中相应组的 source_train_bindingDBN.csv、target_train_bindingDBN.csv、target_test_bindingDBN.csv，分别传给 --train_path、--val_path、--test_path。三份 CSV 均需包含 SMILES、Protein、Y 列。

基础配置为 [HGNNBAN_DA.yaml](../inductive_mode/HGNNBAN_DA.yaml)。选择一个变体，将对应的 YAML 片段保存为自己的配置覆盖文件，再通过 --config 传入训练入口。

| 目录 | 模型设置 |
| --- | --- |
| [Graph_encoder](Graph_encoder/) | 一层普通分子图卷积编码器 |
| [without_FF](without_FF/) | 关闭药物与蛋白质两侧的预训练特征融合 |
| [without_BAN](without_BAN/) | 使用掩码均值池化和拼接生成配对表示 |
| [without_DA](without_DA/) | 使用源域分类训练路径 |

Graph_encoder 的覆盖内容为

```yaml
DRUG:
  USE_HYPERGRAPH: False
```

without_FF 的覆盖内容为

```yaml
FUSION:
  USE: False
```

without_BAN 的覆盖内容为

```yaml
BCN:
  USE: False
```

without_DA 的覆盖内容为

```yaml
DA:
  USE: False
```

## 训练

以下示例在仓库根目录的 Windows CMD 中执行。将 path\to\graph_encoder.yaml 替换为自己保存的普通分子图配置文件。

```cmd
python inductive_mode\run_model.py --train_path DATA\seed8\source_train_bindingDB8.csv --val_path DATA\seed8\target_train_bindingDB8.csv --test_path DATA\seed8\target_test_bindingDB8.csv --seed 8 --mode inductive --config path\to\graph_encoder.yaml --output_path outputs\ablation\Graph_encoder\seed8
```

其他变体使用相同入口，传入对应覆盖文件，并设置相应的输出目录。运行其他数据组时，同时修改三份数据路径、--seed 和输出位置。

在 IDE 中运行时，选择 inductive_mode\run_model.py 和已安装依赖的 Python 环境，将工作目录设为仓库根目录，把命令中脚本路径之后的 --... 内容复制到运行参数栏，再点击运行。

## 使用已有消融权重

各变体目录中的 result8、result10、result12、result14、result16 保存已有权重。加载前，在 [HGNNBAN_DA.yaml](../inductive_mode/HGNNBAN_DA.yaml) 中设置与该变体对应的模块开关。

例如，将基础 YAML 的 DRUG.USE_HYPERGRAPH 设为 False 后，可使用已有的普通图编码器权重进行候选配对预测。

```cmd
if not exist outputs mkdir outputs
python inductive_mode\predict_prob.py --test_path path\to\unlabeled_pairs.csv --trained_model ablation_study\Graph_encoder\result8\best_model_hyper_epoch_53.pth --save_dir outputs\graph_encoder_predictions.csv
```

把输入文件和权重路径替换为自己的文件。含标签数据的评价可使用 [predict.py](../inductive_mode/predict.py)，所需参数和指标表位置见 [预测说明](../inductive_mode/README.md)。

## 输出位置

新训练结果写入 --output_path 指定的目录，包含最佳权重、训练结束时的权重、result_hyper_metrics.pt 和训练评价文本表。省略 --output_path 时使用 YAML 的 RESULT.OUTPUT_DIR，可在运行前改为自己的位置。

预测 CSV 写入 --save_dir 指定的完整文件路径。predict.py 生成的评价文本表写入 YAML 的 RESULT.OUTPUT_DIR。
