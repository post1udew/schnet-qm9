# SchNet 的复现与改进

使用 Jittor 和 JittorGeometric 在 QM9 上预测 HOMO、LUMO 和能隙（Gap）。报告从两方面研究 SchNet 的改进。精度实验增加化学结构信息，效率实验在距离主干上共享不同任务的计算。

## 报告与代码

| 报告 | 对应实现 | 复现内容 |
|---|---|---|
| §1 研究设计与数据 | [dataset.py](utils/dataset.py) · [geometry.py](utils/geometry.py) | QM9 划分、空间边、键型、三元组与组批 |
| §2 基线复现与加速 | [schnet.py](models/schnet.py) | 单目标 SchNet，均值和求和读出，在线构图与缓存对照 |
| §3 化学结构增强与预测精度 | [chemical.py](models/chemical.py) | 表 4 的距离基线、加键型、加键角、联合增强 |
| §4 多任务学习与计算效率 | [multitask.py](models/multitask.py) | 表 6–7 的共享主干、任务分支、双轨道及独立对照 |
| §4.1 和 §5.2 轨道做差 | [metrics.py](utils/metrics.py) · [summarize.py](scripts/summarize.py) | 按分子编号对齐两条轨道，先做差再计算 MAE |

[config.py](config.py) 集中定义模型、预算、损失系数和候选组合。单模型通过 [train.py](train.py) 训练、[evaluate.py](evaluate.py) 评测。[批量脚本](scripts/run_experiments.py) 复用相同入口，按配置串行训练，独立进程记录峰值显存。

## 1　安装与准备

以下命令在仓库根目录执行。验证环境为 Linux、Python 3.10、Jittor 1.3.9.14、CUDA 11.8 和 NVIDIA A40。需要 CUDA Toolkit、匹配的驱动和 C++ 编译器。首次运行会编译算子。

```bash
conda create -n qm9-schnet -y python=3.10
conda activate qm9-schnet
python -m pip install -r requirements.txt
git clone https://github.com/AlgRUC/JittorGeometric.git ../JittorGeometric
git -C ../JittorGeometric checkout ff7d8ffac7bf3d95cc1962e091c52dc5737492d4
python -m pip install --no-deps -e ../JittorGeometric

export CUDA_VISIBLE_DEVICES=0
export nvcc_path="$(command -v nvcc)"
python -m utils.dataset prepare
python -m utils.dataset stats
```

- 使用不含 RDKit 的独立环境，确保 QM9 接口走预处理分支。`prepare` 默认从 [Drug-Data/QM9](https://huggingface.co/datasets/Drug-Data/QM9) 下载文件。离线使用时先将同源的 `qm9.pkl` 放到 `data/raw/`。只使用可信的数据目录。
- 首次处理前验证原文件 SHA-256。按默认比例 80% / 10% / 10% 和种子 42 划分，并校验分子 ID 和各划分行号。应得到 104,664 / 13,083 / 13,084 个分子。统计仅使用训练集。
- 缓存原子对距离、键型、角度余弦与索引，约需 1.3 GB 空间（含原始和处理后数据）。可用 `--data` 指定其他目录，后续运行保持一致。

## 2　使用正式权重重算主表

随附的 `schnet-qm9-weights.zip` 独立于 Git。将其放在仓库上一级后执行以下命令。没有权重包可以直接按第 3 节训练。

```bash
unzip ../schnet-qm9-weights.zip
sha256sum -c reference/weights.sha256
python scripts/run_experiments.py main --stage evaluate --weights weights --out runs/replay
python scripts/summarize.py check --out runs/replay
```

`check` 从逐分子预测重算 18 份权重对应的 24 项测试 MAE 和两组轨道差 MAE，核对样本数与参数量。权重回放容差为 0.01 meV。实测用时随设备和负载变化。只做推理时，汇总表的训练时间和训练峰值显存留空。

## 3　从零训练与评测

先用各划分的前 64 个样本验证完整流程。运行新实验请换一个空的输出目录，训练脚本会拒绝覆盖已有模型。

```bash
python -m unittest discover -s tests -v
python scripts/run_experiments.py all --epochs 1 --limit 64 --out runs/smoke
```

以键型与键角联合增强、双轨道模型为例，单项训练和评测使用相同的目标与系数。

```bash
python train.py combined --target gap --out runs/example
python evaluate.py combined --target gap --out runs/example
python train.py orbital --weight 0 --out runs/example
python evaluate.py orbital --weight 0 --out runs/example
```

| 模型参数 | 任务及训练方式 |
|---|---|
| `online` | 官方示例的能隙计时对照，在线构图，求和读出 |
| `sum`、`mean` | 各取前 50 轮验证曲线，仅比较能隙读出 |
| `distance`、`bond`、`angle`、`combined` | 表 4 四列，分别用 `--target homo`、`lumo`、`gap` 训练 |
| `independent` | 表 7 原始 SchNet，每个目标独立训练，采用与多任务配对的初值 |
| `shared` | 共享主干 SchNet，共享六层，三个预测头 |
| `branched` | 任务分支 SchNet，共享四层，三头一致性系数 λ 默认 0.1 |
| `orbital` | 双轨道 SchNet，共享四层，能隙监督系数 α 默认 0 |

批量训练命令选用一组即可。也可以用 `--stage train` 和 `--stage evaluate` 分两步执行，保持相同的 `--out` 和 `--limit`。

```bash
# 固定报告所选系数，训练并评测 18 个主表模型
python scripts/run_experiments.py main --out runs/main

# 全部 25 个配置，附加读出、计时、候选系数搜索，按本次验证结果选模
python scripts/run_experiments.py all --out runs/full
```

| 分组 | 对应实验 | 训练数 |
|---|---|---:|
| `readout` | 图 3 的求和与均值验证对照 | 2 |
| `timing` | 表 2，在线示例与距离基线取各自前 5 轮及完整测试集推理时间 | 2 |
| `structure` | 表 4 单目标结构消融及表 5 轨道差 | 12 |
| `multitask` | 表 7 的三个独立模型与三种多任务模型 | 6 |
| `search` | λ 取 0、0.01、0.1，α 取 0、0.1、1，仅用验证集选模 | 6 |

`all` 复用计时与主表中相同的距离模型，去掉与搜索重合的配置。均值读出的 50 轮窗口和 100 轮距离基线分别保留，对应报告中独立记录的两次实验。

## 4　选模与结果核对

所有缓存模型使用 Adam，学习率 0.0002，训练批量 32，评测批量 512。结构实验至多 100 轮，验证 MAE 连续 15 轮未改善时早停。多任务及其独立对照固定 100 轮，使用数值稳定的平移 Softplus。在线示例的计时采用批量 8、学习率 0.0001，运行 5 轮。

- **单目标**选验证 MAE 最低的一轮。**多任务**将每项验证 MAE 除以固定的基线验证误差，再取三项均值，选同一轮的权重。双轨道模型的 α 为 0 时，原始能隙标签仍参与验证。
- **两组独立模型要分开比较。** 表 5 用表 4 距离基线，直接预测与轨道差分别为 64.86、56.72 meV。表 7 重新对齐初值和激活函数，分别为 66.60、56.34 meV。做差都使用同一个分子的 LUMO 预测值减 HOMO 预测值，和原始能隙标签比较。
- **训练与推理开销**均以秒记录。表 4 报纯训练总时长，表 7 计入逐轮验证。多个独立模型用时相加，训练峰值显存取最大值。表 2 的加速比包含批量和数据加载等设置变化。
- **输出**每个模型保存配置、逐轮记录、训练摘要和 `best.npz`。测试输出 `test.json` 及 `predictions.npz`，数组为分子编号 `ids`、预测 `pred` 和原始标签 `truth`，能量单位 eV。汇总后的 `tables.csv` 与 `metrics.json` 使用 meV。
- **离线核对**只需 NumPy。下列命令依次从已运行的模型、完整训练目录及 [参考数据](reference/) 生成主表或读出与计时对照。重新训练有数值波动，权重回放的容差只适用于指定的预训练文件。

```bash
python scripts/summarize.py main --out runs/main
python scripts/summarize.py compare --out runs/full
python scripts/summarize.py compare --reference
```

## 来源

本项目基于 [JittorGeometric 的 SchNet 实现](https://github.com/AlgRUC/JittorGeometric/blob/ff7d8ffac7bf3d95cc1962e091c52dc5737492d4/jittor_geometric/nn/models/schnet.py) 和 [QM9 示例](https://github.com/AlgRUC/JittorGeometric/blob/ff7d8ffac7bf3d95cc1962e091c52dc5737492d4/examples/schnet_example.py) 调整组批、读出、消息传递与任务共享。上游许可见 [Apache License 2.0](LICENSE-JittorGeometric)。参见 [SchNet 论文](https://arxiv.org/abs/1712.06113) 和 [QM9 数据说明](https://www.nature.com/articles/sdata201422)。
