# 图块摘要 E1–E4 · 单张 RTX 5090 服务器包

**交付内容是源码、配置、中文注释和自测代码。** 包内没有训练数据、权重或结果。解压和安装均不会启动实验。默认动作只显示帮助。无需原项目目录，无需下载图数据集。这一版不包含 E5。

## 第一次使用

目标环境为 Linux x86_64、Bash、Python 3.11 和一张可见的 RTX 5090。E1/E2 只使用 Python 标准库，默认 4 个 CPU 工作进程。E3/E4 在 CPU 上生成标签，单张 GPU 串行训练。显存峰值、训练时长和吞吐量均待实测。

### 1. 只检查包与任务量

在 ZIP 所在目录执行。以下命令不生成数据，不初始化 GPU，不训练。

```bash
unzip GraphSummary_E1-E4_RTX5090.zip
cd GraphSummary_E1-E4_RTX5090
sha256sum -c SHA256SUMS
python3.11 -B run.py plan --profile pilot --core
python3.11 -B run.py plan --profile pilot
```

### 2. 配置环境

在可联网的服务器上按需选择独立环境。`setup_env.sh` 只负责新建 `.venv`、安装依赖和运行 pip check，遇到同名环境会退出。已有适配环境时可以跳过安装。`run_5090.sh` 优先选用 `PYTHON_BIN` 指定的解释器，其次使用包内的 `.venv/bin/python`，最后使用 `python3`。

```bash
bash setup_env.sh
source .venv/bin/activate
nvidia-smi
bash run_5090.sh check
```

多卡服务器在调度器已分配一张卡时保留它的 `CUDA_VISIBLE_DEVICES`。若没有调度器且已确认可用卡的编号，可用 `CUDA_VISIBLE_DEVICES=2 bash run_5090.sh check` 指定，例如物理卡 2。后续训练须使用同样的可见卡设置。进程内部只读逻辑 `cuda:0`。`check` 检查设备名、可见设备个数、计算能力和 PyTorch 的编译目标，不启动模型或运行训练。预检不能替代真实训练验证。

- [NVIDIA 计算能力表](https://developer.nvidia.com/cuda/gpus)列出 RTX 5090 的计算能力为 12.0。预检要求 PyTorch 包含 `sm_120`。
- 依赖文件选择 Python 3.11、NumPy 2.2.6、Matplotlib 3.10.3、PyTorch 2.10.0 的 CUDA 12.8 wheel。参见 [PyTorch 官方安装版本表](https://pytorch.org/get-started/previous-versions/) 和 [Blackwell 支持说明](https://pytorch.org/blog/pytorch-2-7/)。服务器需已有支持该 GPU 与 CUDA 运行时的驱动，本包不修改驱动。
- 若服务器不能联网，需预先提供相容的 Python 环境，或在同平台上下载全部 wheel 再离线安装。本 ZIP 不包括依赖二进制文件。
- CPU 标签生成只需 NumPy。绘图才需要 Matplotlib。无需 PyG、torchvision、系统级 CUDA 编译器或自定义 CUDA 扩展。

### 3. 服务器自测，按需手动执行

这些测试会在 CPU 上创建极小的临时样本、核对期望和编码分区，并进行模型前向及反向检查。不会更新优化器，不会运行完整实验。交付时没有执行这些测试。

```bash
python -B -m unittest discover -s tests -v
```

只检查整数部分可用 `python3.11 -B -m unittest tests.test_exact tests.test_plan -v`。默认配置的清单测试依赖随包原始 JSON，建议把自定义参数写到另一份 JSON。

## 明确准备运行后再用的命令

以下每一条实验命令都是独立入口。**没有自动运行全部任务的默认动作。** 建议先检查清单，然后只跑需要的阶段。重复同一命令时，会校验并跳过已完成的任务。

| 目的 | 命令 |
|---|---|
| E1 精确有限比特问题 | `bash run_5090.sh e1 --workers 4` |
| E2 拓扑与三步返回 | `bash run_5090.sh e2 --workers 4` |
| 单独生成 E3 先导标签，CPU | `bash run_5090.sh e3 --profile pilot --prepare-only` |
| E3 单个任务，检查峰值和耗时 | `bash run_5090.sh e3 --mode shared --width 4 --seed 0` |
| E3 三种核心模型，27 次 | `bash run_5090.sh e3 --profile pilot --core` |
| E3 补齐所有先导对照，含上面的任务共 48 次 | `bash run_5090.sh e3 --profile pilot` |
| E4 只跑近均匀输入的核心模型 | `bash run_5090.sh e4 --family box --core` |
| E4 六类输入全套先导对照，共 288 次 | `bash run_5090.sh e4 --profile pilot` |
| E2 的神经网络拓扑补充对照，单图示例 | `bash run_5090.sh e3 --profile topology --graph prism --core` |
| 汇总已完成结果，不训练 | `bash run_5090.sh report --profile pilot` |
| 汇总并生成 PDF、PNG，不训练 | `bash run_5090.sh plot --profile pilot` |

`--prepare-only` 只针对选中的 E3/E4 数据条件建缓存，直接启动训练时也会自动准备缺失数据。正式训练命令不会自动触发绘图。需要后台运行时遵循服务器作业管理规范。可在已获分配的交互会话中用 `set -o pipefail` 后接 `bash run_5090.sh e3 --core 2>&1 | tee -a e3-pilot.log` 保存进度。

### 控制任务规模

`configs/rtx5090.json` 是唯一默认参数表。先用 `plan` 看数量。`plan` 分别打印 E1、E2 的 CPU 单元数和 E3、E4 的训练次数，单独选择一个阶段只会运行该阶段。

| profile | 图 | d | 隐藏维数 | 消息维数 | 种子 | E3 全部 | E4 全部 |
|---|---|---|---|---|---|---:|---:|
| pilot（默认） | P3 | 16 | 64 | 1,4,16 | 0–2 | 48 | 288 |
| topology | 8 张图 | 16 | 64 | 1,4,16 | 0–2 | 384 | 2,304 |
| full | P3,K3 | 8,16,32,64 | 64,128 | 1,2,4,8,16,32 | 0–4 | 2,480 | 14,880 |

每次训练默认为 5,000 次更新。`full` 是可选的大范围网格，建议按图、输入族、维数、种子拆分。`plan`、`e3` 和 `e4` 支持 `--graph`、`--d`、`--family`、`--mode`、`--width`、`--hidden`、`--seed` 和 `--core`。`--width` 按真实通信宽度筛选，无压缩模型宽度为 2d+1，只训练一次。需要单独运行它时用 `--mode full`，不指定 `--width`。

```bash
bash run_5090.sh plan --profile full --graph P3 --d 32 --family multiscale --hidden 64
bash run_5090.sh e4 --profile full --graph P3 --d 32 --family multiscale --hidden 64
```

`--out /path/to/results` 可指定有写权限的结果盘。`--config /path/to/custom.json` 指向自定义配置。准备、训练、续跑、汇总和绘图应使用相同的 `--out`、`--config` 和 `--profile`。E1/E2 与 profile 无关。更改源码或对应参数网格后使用新输出根目录，避免混入旧数据。E1/E2 可在续跑时调整 `--workers`。

## 实验口径

输入是固定粗图 G，每个块有 n=2d+1 个细点。块 v 只看自己的端点分布 p_v，先发出消息，再公开每条粗边的正整数计数 W，总和至多 2d+2。每个单位事件独立抽取两个端点，沿同一事件来回走时复用端点。细图邻接矩阵 M 按重数计，r 为度向量。

统一目标为 `F = E[(r^d)^T M^3 (r^d) | W]`，幂逐元素计算。所有输入 F 均为正。宽度按每块最大消息长度计。各组使用同一条件期望任务。训练以均匀输入的公开参考值为基准，预测 `log(F) - log(F_uniform)`。该参考值只依赖 G、d、W，原始边计数不进入块编码器。

### E1 · 有限输入、有限比特

- P3 和 K3，d=8,16。每块有相同的 4 个候选分布，每个幅度分别处理。输入由 `gs/e1.py:alphabet` 给出，按 --、-+、+-、++ 编号。扰动幅度为 1%、3%、10%、30%，四个分布的二阶幂和相同。
- 穷尽 64 组输入和全部合法 W。d=8 时两图分别有 153、816 个 W，d=16 时有 561、5,984 个。CPU 先计算每对输入的最大输出比，再测试哪些消息分区会造成冲突。
- 按 0、1、2 比特，比较全图相同映射、中心和叶两种映射（仅 P3）、逐块独立映射。1 比特下分别检查 8、64、512 个候选。2 比特直接发送四种输入的编号。对同一消息与 W 下的正数区间 [L,H]，最小最坏相对误差为 (H-L)/(H+L)。1% 条件为 99H ≤ 101L。
- 单元按图、d、幅度保存。`minimax.csv` 包含最优分区、误差、有理数比值、最坏输入对及计数。`min_bits.csv` 给出在 0.5%、1%、2%、5% 下需要的最少比特。结果仅适用于给定有限目录。

### E2 · 图拓扑

- P3、K3、C4、C5、C7、K33、prism、triangle_leaves。d=10,20,40,80。按 `gs/graphs.py:EDGES` 的固定顺序，前两条边扫描 1,2,4,7,10，其他边为 1，只计合法组合。
- 块 0 和 1 用前三阶幂和匹配的整数分布。其余块分别取确定性背景和权重 (1,2,3) 的混合背景。`one` 表示只改变块 1，`both` 同时改变块 0 和 1。K33 与三棱柱逐条件核对所有带标签的加权度数。
- `ratios.csv` 给出改变后/改变前的比值与能否共用答案，`summary.csv` 汇总合法组合中超过 1% 的比例，`matched.csv` 配对两张六块图。热图留白表示未纳入的组合，+ 表示该对输入无法共用满足 1% 精度的同一个数值答案。它不直接给出任意编码器的维数下界。

### E3 · 可训练摘要

| 名称 | 输入和结构 |
|---|---|
| shared | 所有块用同一 DeepSets 映射，只读 p |
| role | 共用参数，额外输入当前图内按静态度和三角形覆盖分组的角色 |
| independent | 各块独立 DeepSets |
| matched_shared | 加宽严格共享网络，使编码器参数量尽量接近独立组，记录实际参数量 |
| powers | 第一维为最大概率，其余为 2 至 w 阶的归一化对数幂和，训练解码器 |
| full | 完整排序后的概率向量，保留全部 n 个数值，训练解码器 |

每张图独立训练。K3、环、K33 和三棱柱各自只有一个角色，此时 role 为常量角色对照。role 允许相同概率向量因块角色产生不同消息。参数共享与编码函数完全相同要分别理解。所有模型使用有序块消息和相同的公开计数特征，等宽模型对齐解码器初值。同一训练种子给出相同的训练示例顺序。使用 FP32、AdamW、余弦学习率、梯度裁剪，关闭 TF32，批量 128。每 250 步按验证元组内最坏绝对对数误差的平均值选模。无压缩组仍有学习误差。通信维数达到或超过 n 的配置不体现数值压缩。

### E4 · 输入分布

E3 使用三种对称 Dirichlet 浓度的混合。E4 将三种浓度分别训练，另加三种受控输入。每种输入族单独训练和测试，比较相同通信预算下的结果。

| 参数 | 输入 |
|---|---|
| dir01、dir1、dir10 | 每个坐标浓度分别为 0.1、1、10 的对称 Dirichlet 分布 |
| box | 相对均匀分布的最大偏移幅度在 1% 至 30% 间连续变化 |
| multiscale | 以 8 倍比例分开的三档正权重，叠加随机扰动 |
| matched | 每两个连续元组构成一对，仅改变一个块，前三阶幂和匹配，块内次序随机 |

box 与 multiscale 是有限规模模拟。连续域及充分大规模的理论结论不作为这些数据上的固定验收比例。神经网络误差不会被当作全域最优宽度的证明。

## 划分、结果和续跑

每组条件产生 4096、512、128 个互不重叠的训练、验证、测试概率元组。先按 p 分开，再将 W 按总量及不平衡程度排序，每十个临近计数随机分成 7/1/2。最后不足十个时按相同顺序分配。每个训练或验证元组配至多 8 个本池内不同计数。P3 测试枚举全部合法 W。其余图在合法 W 超过 1024 时使用固定样本，含全一和单边极端计数。实际覆盖数在 `data.json`。

`all` 是每个新测试元组对应的整个评估池，包含训练、验证和留出计数。`seen` 只含训练实际使用过的 W。`heldout` 只含测试专用 W。`skew_top10` 含边权最偏斜的最高一成及同分计数。四个集合有重叠。检验未见计数时选 `heldout`。

- `outputs/e1`、`outputs/e2` 保存 CPU 结果和 `units/*.json`。中断后重新执行相同命令，从剩余单元开始。
- `outputs/<profile>/e3` 和 `e4` 各自包含运行环境、源码和参数指纹、每条件共享的 `data.npz`，以及每次训练的 `state.pt`、`history.csv`、`test.npz`、`metrics.json`。读取最优参数用 `state.pt` 中的 `best`。训练断点同时包含最新模型、优化器、调度器和抽样生成器状态。仅加载自己生成并信任的文件。
- `runs.csv` 是逐种子结果，`summary.csv` 给出均值和样本标准差，`paired.csv` 按相同条件、宽度和种子计算各方法减 shared 的差值。相对误差以比例存储，0.01 代表 1%。`point_pass` 按 (p,W) 计，`tuple_pass` 要求一个 p 的全部该组 W 同时达标。`worst_p95` 先对每个 p 取最坏 W，再在 p 间取第 95 百分位。
- `widths.csv` 按各范围、预定宽度和全部种子给出样本最大相对误差不超过阈值时的最小实测宽度。`saving = 1 - mode_min/shared_min`。缺任务记 `incomplete`，完整网格内未达到阈值记 `unreached`，两者都不填节省比例。`full` 只作无压缩参考。`coverage.json` 按完整 profile 列出缺失任务，使用 `--core` 或过滤某个种子会显示部分完成。
- `train_validation_seconds` 包括训练和验证，排除数据生成与检查点写盘。`test_seconds` 包括测试编码和解码。`peak_allocated_mib`、`peak_reserved_mib` 取自 PyTorch 的进程内显存统计。多种子结果配对同一批数据，刻画训练随机性。
- 结果目录使用写锁。GPU 训练另有同一主机同一用户的进程锁，不能代替集群调度或其他任务的显卡占用检查。中断后先确认旧进程退出，再用原命令恢复。缺失或损坏的文件会触发报错。保留原目录排查，必要时另指定 `--out`。

## 代码索引

`run.py` 是统一入口。`gs/graphs.py` 编译带事件重用的三步行走。`gs/exact.py` 实现 CPU 整数读出，`gs/e1.py`、`gs/e2.py` 负责有限通信与拓扑。`gs/targets.py` 用 float64 下降阶乘矩批量计算条件均值，在 d≤64 下用于训练标签。`gs/data.py` 管理六类分布与划分。`gs/models.py` 明确隔离编码和解码，`gs/train.py` 负责单卡训练。`gs/metrics.py`、`gs/report.py`、`gs/figures.py` 负责指标、汇总和作图。原始图读出参考本项目 C方向_固定标签/验证/finite_graph.py 和论文附录的有限期望公式。实现和自测均包含在本包中。
