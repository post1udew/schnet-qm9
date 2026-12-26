# SchNet 的复现与改进

在 QM9 上用 Jittor 和 JittorGeometric 预测 HOMO、LUMO 与能隙（Gap）。实验分成两条路线。一条给 SchNet 加入键型和键角，另一条让多个预测任务共享部分原子特征。两条路线分别与各自的距离基线比较。

| 要做的事 | 入口 |
|---|---|
| 安装环境，准备 QM9 | [准备数据](#准备数据) |
| 用已有权重核对主结果 | [重算测试集](#重算测试集) |
| 从零训练、选模与评测 | [从零训练](#从零训练) |
| 核对表格、时间口径、公式 | [实验说明](EXPERIMENTS.md) |
| 只检查读出和计时数据 | 安装 NumPy 后运行 `python -m qm9 compare --reference` |

## 准备数据

验证环境为 Linux、Python 3.10、Jittor 1.3.9.14、CUDA 11.8 和 NVIDIA A40。建议在有兼容驱动、CUDA Toolkit、C++ 编译器的机器上新建环境。Jittor 首次运行会编译算子。以下命令从仓库根目录执行。

```bash
conda create -n qm9-schnet -y python=3.10
conda activate qm9-schnet
python -m pip install -r requirements.txt
git clone https://github.com/AlgRUC/JittorGeometric.git ../JittorGeometric
git -C ../JittorGeometric checkout ff7d8ffac7bf3d95cc1962e091c52dc5737492d4
python -m pip install --no-deps -e ../JittorGeometric
export CUDA_VISIBLE_DEVICES=0
export use_cutlass=0
export nvcc_path="$(command -v nvcc)"
python -m qm9 prepare
python -m qm9 stats
```

已有对应版本的 JittorGeometric 时可以跳过克隆和安装。固定版本以源码可编辑方式安装，保留自定义算子源码。使用不含 RDKit 的独立环境，避免数据接口改走 SDF 解析分支。

`prepare` 默认从 [Drug-Data/QM9](https://huggingface.co/datasets/Drug-Data/QM9) 获取预处理文件。离线时将同一来源的 `qm9.pkl` 放入 `data/raw/`，再运行相同命令。程序先核验原文件 SHA-256，再调用 QM9 接口。只使用可信数据目录。原始文件、处理后数据和几何缓存共约 1.3 GB。切换数据路径时，给准备、训练和评测命令传入相同的 `--data 目录`。

成功后应有 104,664 个训练分子、13,083 个验证分子和 13,084 个测试分子。程序按原始分子编号和三组行号分别校验指纹。预计算几何关系时不使用标签。统计分析只用训练集。

## 重算测试集

交付件中的 `schnet-qm9-weights.zip` 是独立的权重包，包含 18 份验证集选出的参数。Git 仓库只跟踪校验清单和汇总数据。从零训练不需要下载权重。

```bash
# 假设权重压缩包放在仓库的上一级
unzip ../schnet-qm9-weights.zip
sha256sum -c reference/weights.sha256
python -m qm9 suite main --stage evaluate --weights weights --out runs/replay
python -m qm9 check --out runs/replay
```

`check` 从逐分子预测重算 24 项测试 MAE、两组独立轨道做差的能隙 MAE，校验参数量和样本数。预训练权重回放的容差为 0.01 meV。不同硬件的耗时和采样显存不设通过阈值。只做推理时，汇总表会留空训练时间与训练峰值显存。

只评测一个模型也可以。

```bash
python -m qm9 evaluate combined --target gap --weights weights --out runs/one
python -m qm9 evaluate orbital --weights weights --out runs/one
```

## 从零训练

先做小样本检查。每个划分只读前 64 个分子，训练 1 轮。该检查验证数据、梯度更新、权重保存、回读和测试，产生的误差不用于结果表。

```bash
python -m unittest discover -s tests -v
python -m qm9 suite all --epochs 1 --limit 64 --out runs/smoke
```

正式实验可以单独执行。例如，独立训练键型与键角联合增强的能隙模型，以及两个多任务模型。

```bash
python -m qm9 train combined --target gap --out runs/example
python -m qm9 evaluate combined --target gap --out runs/example

python -m qm9 train branched --weight 0.1 --out runs/example
python -m qm9 evaluate branched --weight 0.1 --out runs/example
python -m qm9 train orbital --weight 0 --out runs/example
python -m qm9 evaluate orbital --weight 0 --out runs/example
```

一次执行全部主表，或执行包含超参数选择的完整实验。**两者选一即可**。每组训练串行启动，建议在终端复用器中运行。完整训练需要较长时间。

```bash
# 直接使用汇报选定的权重系数，训练和测试 18 个模型
python -m qm9 suite main --out runs/main

# 或者重新做所有实验，包含 5 轮在线构图、读出对照及超参数搜索
python -m qm9 suite all --out runs/full
python -m qm9 compare --out runs/full
```

| 套件 | 覆盖的实验 | 训练数量 |
|---|---|---:|
| `readout` | 求和与均值，比较前 50 轮验证 MAE | 2 |
| `timing` | 在线构图 5 轮与距离基线 100 轮，耗时仅比较各自前 5 轮及全测试集推理 | 2 |
| `structure` | 距离基线、加键型、加键角、键型与键角联合增强，各 3 个目标 | 12 |
| `multitask` | 3 个配对的独立模型及 3 种多任务模型 | 6 |
| `search` | 任务分支和双轨道各 3 组候选，仅验证选模 | 6 |
| `main` | 结构消融与多任务主表 | 18 |
| `all` | 以上全部，去掉重叠训练，按本次验证成绩选系数 | 25 |

训练输出写入新的目录，避免覆盖已有结果。可分别运行 `suite main --stage train` 和 `suite main --stage evaluate`，两次使用相同的 `--out`。重新训练具有数值波动，特别是经验证集重新选择系数时，应以本次实际选出的模型为准。不要用权重回放的误差阈值衡量重新训练。

## 结果文件

- 每次训练写出 `config.json`、`history.json`、`train.json` 与最佳权重 `best.npz`。训练曲线和最佳轮次可由这些文件重建。
- 每次测试写出 `test.json` 和 `predictions.npz`，后者含原始分子编号 `ids`、预测 `pred` 及原始标签 `truth`。数组单位为 eV，列顺序见 `test.json`。
- `python -m qm9 summarize --out runs/main` 重新生成 `tables.csv` 和 `metrics.json`。只在三项结果齐全时合并独立模型。训练、验证、推理时间分列保存为秒，显存为 MiB。
- `python -m qm9 compare --out runs/full` 从实际训练记录导出 `readout.csv` 和 `timing.csv`。加入 `--reference` 可直接重算汇报的曲线最佳点和计时比。

## 代码入口与来源

| 文件 | 内容 |
|---|---|
| [data.py](qm9/data.py) | 原始数据校验、空间边、化学键、构角与组批 |
| [models.py](qm9/models.py) | SchNet、化学结构分支、多任务输出与损失 |
| [protocol.py](qm9/protocol.py) | 设置、实验组合、验证分数、逐分子做差 |
| [engine.py](qm9/engine.py) | 训练、选模、评测与权重格式 |
| [suite.py](qm9/suite.py) | 独立进程串行训练、超参数选择及批量评测 |
| [results.py](qm9/results.py) | 从逐分子预测生成主结果并校验 |
| [reference/](reference/) | 汇报使用的汇总指标、读出曲线、计时和权重校验和 |

网络沿用 [JittorGeometric 的 SchNet](https://github.com/AlgRUC/JittorGeometric/blob/ff7d8ffac7bf3d95cc1962e091c52dc5737492d4/jittor_geometric/nn/models/schnet.py) 与 [官方示例](https://github.com/AlgRUC/JittorGeometric/blob/ff7d8ffac7bf3d95cc1962e091c52dc5737492d4/examples/schnet_example.py)。本项目在其基础上调整了组批、分子读出、消息融合和任务共享。上游许可见 [Apache License 2.0](LICENSE-JittorGeometric)。模型背景见 [Schütt 等，SchNet](https://arxiv.org/abs/1712.06113)。

### 验证范围

在已有的 Linux 和 A40 环境从已校验的本地原始文件重新构建数据，18 份独立权重在 13,084 个测试分子上通过 24 项 MAE 与两组做差核验。25 种训练配置都做过每个划分 64 个样本、1 轮的流程检查。原始结果来自已有正式实验，整理代码后未从零重复全部 100 轮。新实现统一了边索引、几何缓存和评测入口，执行时间不会与历史记录逐秒相同。
