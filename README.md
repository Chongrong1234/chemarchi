# chemfix

双轨全量一体化分子 3D 构象几何修正与量子化学性质预测框架。

- **设计理论**：[全量几何修正架构.md](docs/全量几何修正架构.md)
- **代码地图**：[CODEMAP.md](docs/CODEMAP.md)

---

## 核心特性

1. **标准分层工程架构（`src/chemfix/`）**：零 PyTorch 依赖的纯 NumPy 分子图/几何与数据转换层（`constants`、`chem`、`data`）与可微闭环训练层（`geometry`、`models`、`training`）严格解耦。
2. **双轨共享几何修正栈**：
   - **轨道 A（`demol`）**：DeMol 双通道（原子图 + 键线图）Transformer 骨干，支持手性感知双通道二面角偏置与显式键级内坐标特征注入。
   - **轨道 B（`goten`）**：基于 `vendor/gotennet` 的 E(3) 等变张量图网络闭环栈，支持紧凑无 padding 扁平图、球谐模长不变量读出与显式原子级内坐标特征注入。
3. **盆地吸引子双头 + 可微 Rodrigues 子树手术**：
   - 方向分类头（0 号保持槽位 + `1..C` 实测校准盆地，ST-Gumbel 硬前向）× 幅度精修头（`tanh × ±30°`，真类别 hurdle L1 监督），起步零初始化严格恒等（$\Delta\tau \equiv 0$）。
   - 按拓扑 BFS 深度序逐轴施加可微 Rodrigues 刚体旋转，精确保持全部键长与键角。
4. **双轨统一生产训练器（`ClosedLoopTrainer`）**：统一支持单卡与 `torchrun` 多卡 DDP、`bf16`/`fp16` 混合精度、梯度累积、EMA、`r=0` 校准头损失与 `r0_mae` 评测，以及按平面样本数严格加权的逐成分（`conj`/`spsp`/`sp2sp3`/`ring`）二面角残差记账。

---

## 安装

```bash
# 基础安装（纯 NumPy 数据校验/校准/CLI）
pip install -e .

# 轨道 A 生产环境（PyTorch + RDKit）
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[torch,rdkit,hub,dev]"

# 轨道 B 额外依赖（torch-geometric + e3nn）
pip install -e ".[goten]"
```

---

## 一键跑出全量实验主表（End-to-End One-Click Main Table）

项目提供从**数据自动下载/分片合并/转换校验**、**单机或 DDP 多卡实验矩阵调度（支持断点续训与分卡并发对照）**到**自动汇总生成论文表 1（主表）与表 2（机制消融副表）**的一键流水线脚本 `scripts/run_main_table.sh`。

```bash
# 方式 A：单机 8 卡 DDP 一键完成「数据准备 + 冒烟门禁 + 表 1 双轨主实验矩阵 + 主表生成」
NPROC=8 bash scripts/run_main_table.sh

# 方式 B：一键跑完「表 1 主表 + 表 2 全部机制消融副表」，并传入 DFT Oracle 计算构象税消除率
NPROC=8 WITH_ABLATIONS=1 ORACLE_MAE="pcq=91.4,m3d=10.8" bash scripts/run_main_table.sh

# 方式 C：v4.4 协议推荐 —— R=0 对照臂（2 卡）与 R=3 主臂（6 卡）分卡并发同跑（严格锁定相同全局批大小 768）
CONCURRENT_BASELINE=1 DEVICES_R0="0,1" DEVICES_R3="2,3,4,5,6,7" GLOBAL_BATCH_SIZE=768 \
  bash scripts/run_main_table.sh

# 方式 D：无需下载外部数据，10 秒合成构象全链路验证主表与消融表自动产出
QUICK_TEST=1 WITH_ABLATIONS=1 bash scripts/run_main_table.sh
```

流水线在每完成一个实验臂后（以及训练途中每隔 `eval_every` 步落盘 `progress_metrics.json` 时）均可自动或手动刷新主表产物：
- `outputs/main_table_suite/main_table.md`：排版就绪的论文表 1（双轨主表：任务门 + 机制门 + 逐成分几何门 + 构象税消除率）、表 2（核心机制消融副表）与**预注册三门自动判读**
- `outputs/main_table_suite/main_table.csv`：可直接导入绘图/LaTeX 脚本的结构化表格
- `outputs/main_table_suite/main_table.json`：完整机器可读指标与判决汇总

训练进行中或完成后，也可在任意机器（零 PyTorch 依赖）单独调用汇总命令：

```bash
chemfix summarize \
  --exp-root outputs/main_table_suite \
  --oracle-mae pcq=91.4 \
  --oracle-mae m3d=10.8
```

---

## 分步使用指南

### 1. 一键或手动准备配对数据集（ModelScope）

推荐直接运行一键数据准备脚本（自动下载缺失数据、**自动按序合并 `m3d_pairs` 的 `train0..train6.jsonl.gz` 7 个分片**、多进程流式转换并执行二进制完整性与 SO(3) 深度序校验；已就绪的数据集自动跳过）：

```bash
WORKERS=16 bash scripts/prepare_all_data.sh
# 仅准备指定子集：
DATASETS=pcq,qm9 WORKERS=16 bash scripts/prepare_all_data.sh
```

> **数据准备注意事项**：
> - 若 `Fenyan557/rdk` 仓库在当前网络/账号下需要鉴权，请先执行 `modelscope login` 或导出 `MODELSCOPE_API_TOKEN`。
> - 转换环境请安装 RDKit（`pip install -e ".[rdkit]"`），以保证原子与化学键特征提取口径一致。

如需手动分步下载与转换：

```bash
modelscope download --dataset Fenyan557/rdk --include 'qm9_pairs/*' --local_dir data
modelscope download --dataset Fenyan557/rdk --include 'pcq_pairs/*' --local_dir data
modelscope download --dataset Fenyan557/rdk --include 'm3d_pairs/*' --local_dir data
cat data/m3d_pairs/train{0..6}.jsonl.gz > data/m3d_pairs/train.jsonl.gz
```

### 2. 手动流式转换为训练缓存与手术计划并校验

```bash
# QM9 使用 --gap-unit ha；PCQ 与 M3D 使用 --gap-unit ev
chemfix convert \
  --pairs data/qm9_pairs/train.jsonl.gz \
  --cache-out data/qm9_pairs_cache \
  --plans-out data/qm9_pairs_plans \
  --gap-unit ha \
  --workers 16

chemfix validate \
  --cache data/qm9_pairs_cache \
  --plans data/qm9_pairs_plans
```

也可直接调用参数化脚本：

```bash
WORKERS=16 bash scripts/convert_dataset.sh data/pcq_pairs/train.jsonl.gz ev
```

### 3. 出厂冒烟自检（支持单卡与多卡 DDP）

```bash
# 单卡 / CPU 合成构象全链路自检（无需外部数据）
chemfix smoke --track demol --preset smoke
chemfix smoke --track goten --preset smoke

# 多卡 DDP 并行自检（含 no_sync 梯度累积、分片评估 all_reduce、跨卡参数逐位一致性与断点续训校验）
torchrun --nproc_per_node=2 -m chemfix smoke --track demol --preset smoke --amp bf16
torchrun --nproc_per_node=2 -m chemfix smoke --track goten --preset smoke --amp bf16
```

### 4. 启动训练（单卡 / 单机多卡 / 多机多卡 DDP）

> **DDP 批次语义**：`batch_size` 为**单卡**微批大小，全局等效批大小 = `batch_size × accum_steps × (NNODES × NPROC)`。梯度累积中间步自动开启 `model.no_sync()` 避免冗余通信；验证集通过零重复填充的 `DistributedEvalSampler` 在所有卡间无重叠分片，经 `all_reduce` 精确汇总全局指标。

```bash
# 单机 8 卡 DDP（轨道 A）
NPROC=8 CACHE_DIR=data/pcq_pairs_cache PLANS_DIR=data/pcq_pairs_plans \
  OUT_DIR=outputs/demol_pcq bash scripts/train_demol.sh \
  --set-train total_steps=100000 --set-train batch_size=32 --set-train accum_steps=4

# 多机多卡 DDP 示例（4 机 × 8 卡 = 32 卡，在各节点分别设置 NODE_RANK=0..3）
NNODES=4 NODE_RANK=0 MASTER_ADDR=10.0.0.1 MASTER_PORT=29573 NPROC=8 \
  CACHE_DIR=data/pcq_pairs_cache PLANS_DIR=data/pcq_pairs_plans \
  OUT_DIR=outputs/demol_pcq_32gpu bash scripts/train_demol.sh

# 轨道 B 多卡 DDP
NPROC=8 CACHE_DIR=data/m3d_pairs_cache PLANS_DIR=data/m3d_pairs_plans \
  OUT_DIR=outputs/goten_m3d bash scripts/train_goten.sh \
  --set-train total_steps=100000 --set-train batch_size=32
```

### 5. 评测与诊断工具（支持多卡并行分片评测）

```bash
# 单卡或多卡并行分片评测 checkpoint（支持 --rounds 覆盖进行 r=0 vs r=3 对比）
torchrun --nproc_per_node=4 -m chemfix evaluate \
  --checkpoint outputs/demol_pcq/best.pt \
  --cache data/pcq_pairs_cache \
  --plans data/pcq_pairs_plans \
  --split val --out outputs/demol_pcq/val_metrics.json

# 经验 DFT 盆地分布校准审计与锚原子距离-扭转角曲线审计
chemfix calibrate --plans data/pcq_pairs_plans --out outputs/calib_pcq.json
chemfix anchor-audit --cache data/pcq_pairs_cache --plans data/pcq_pairs_plans --limit 200000
```

---

## 实验矩阵参考

| 编号 | 实验 | 命令行覆盖参数 | 观测指标 |
| --- | --- | --- | --- |
| E0 | 无修正基线 | `--set-refine n_rounds=0` | `gap` MAE 基线 |
| E1 | 轨道 A 主实验 | `configs/demol_12L_d768.json` 默认配置（`n_rounds=3`, `head_type=basin`） | `gap` MAE、`r0_mae`、逐类 `tau_err_deg` |
| E2a | 连续头消融 | `--set-refine head_type=cont` | 离散盆地吸引子 vs 连续回归 |
| E2b | 轮数消融 | `--set-refine n_rounds=1` / `--set-refine n_rounds=5` | 轮数-收益曲线 |
| E2c | 防撞消融 | `--set-loss w_clash=0.0` | 非键位阻铰链正则贡献 |
| E3 | 轨道 B 主实验 | `--track goten --config configs/goten_base.json` | 双轨几何修正与性质收益一致性 |

---

## 自动化测试

```bash
pytest
# 或使用标准库 unittest：
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
