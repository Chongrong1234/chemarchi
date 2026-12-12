# chemfix

面向无 DFT 实战场景的**双范式分子 3D 构象闭环修复与量子化学性质预测框架**：
- **`ChemFix-GNN`（`GNNConformationRefinementFramework`，CLI `--track chemfix_gnn`）**：**基于图网络的构象修复框架**（高阶 $E(3)$ 等变局部几何张量消息传递 + 原子级手性内坐标 + 物理等变偶极矩 `Dipole` 与质心电子空间广延 $\langle R^2\rangle$ 读出 + $R$ 轮闭环软平面盆地手术）；
- **`ChemFix-Transformer`（`TransformerConformationRefinementFramework`，CLI `--track chemfix_transformer`）**：**基于 Transformer 的构象修复框架**（全局原子-化学键双螺旋图注意力 + 边级有符号 $(\sin\tau,\cos\tau)$ 内坐标 + $R$ 轮闭环软平面盆地手术）。

- **设计理论**：[全量几何修正架构.md](docs/全量几何修正架构.md)
- **分数据集独立实验方案（零跨数据集微调）**：[分数据集实验方案.md](docs/分数据集实验方案.md)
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

项目提供从**数据自动下载/分片合并/转换校验**、**单机或 DDP 多卡实验矩阵调度（支持断点续训与分卡并发对照）**到**自动汇总生成论文表 1（主实验表）、表 2（三大必展主题核心消融表）与表 3（精修轮数 $R$ 超参分析表）**的一键流水线脚本 `scripts/run_main_table.sh`。

```bash
# 方式 0：只读预览精简后的 26 项核心试验清单（21 个训练任务 + 5 个零训练成本 K=4 多构象集成评估）
LIST_ONLY=1 FULL_SUITE=1 bash scripts/run_main_table.sh

# 方式 A：单机 8 卡 DDP 一键跑完「表 1 主实验 (10训+5评) + 表 2 三主题核心消融 (8训) + 表 3 轮数超参分析 (3训)」
NPROC=8 FULL_SUITE=1 bash scripts/run_main_table.sh

# 方式 A2：仅跑表 1 双轨主基准对比（DeMol 1.5M PCQ + GotenNet M3D 6:2:2 Random/Scaffold + QM9 seed=1）
NPROC=8 bash scripts/run_main_table.sh

# 方式 B：分卡并发模式 —— 原版 R=0 基线（2 卡）与 ChemFix R=3 主臂（6 卡）同跑（严格锁定全局批大小 1024）
CONCURRENT_BASELINE=1 DEVICES_R0="0,1" DEVICES_R3="2,3,4,5,6,7" GLOBAL_BATCH_SIZE=1024 \
  FULL_SUITE=1 bash scripts/run_main_table.sh

# 方式 C：无需外部数据，合成多骨架四类面构象端到端验证表 1 + 表 2 + 表 3 自动产出
QUICK_TEST=1 FULL_SUITE=1 bash scripts/run_main_table.sh

# 方式 D：按数据集严格独立实验、零跨数据集微调的三大主表与零训练模块内消融套件（ICML 终版方案）
#   1) 双构象修复框架 (ChemFix-GNN & ChemFix-Transformer) 全数据集独立从头训练 (36训) + 18项零训练内部消融：
LIST_ONLY=1 bash scripts/run_main_all_tasks.sh
bash scripts/run_main_all_tasks.sh

#   2) 主表 II —— Molecule3D (GotenNet Table 2 样式 5 列，全面拉齐 DeMol 跑 PCQ 设置：RDKit 单构象评测禁用 MMFF 筛选，外部 3D 基线 DFT 训练 -> RDKit 单构象评测，本文 RDKit 单构象训练 + DFT 监督 -> RDKit 单构象评测，70训 + 6零训评 = 76项)：
LIST_ONLY=1 bash scripts/run_m3d_rdkit_suite.sh
MODEL_TIER=full bash scripts/run_m3d_rdkit_suite.sh

#   3) 主表 III —— QM9 (全 12 项性质，100% QM9 独立原生从头训练、零微调，与 M3D 完全一致的单构象 RDKit 评测协议：禁用 MMFF 筛选，外部 3D 基线 DFT 训练 -> RDKit 单构象评测，本文 RDKit 单构象训练 + DFT 监督 -> RDKit 单构象评测，168训 + 13零训评 = 181项)：
LIST_ONLY=1 bash scripts/run_qm9_native_suite.sh
MODEL_TIER=full bash scripts/run_qm9_native_suite.sh
```

流水线在每完成一个实验臂后（以及训练途中每隔 `eval_every` 步落盘 `progress_metrics.json` 时）均可自动或手动刷新主表产物：
- `outputs/main_table_suite/main_table.md`：排版就绪的论文表 1（双轨主表）、表 2（三大必展主题消融副表）、表 3（精修轮数 $R \in \{0,1,2,3,4\}$ 超参敏感度表）与**预注册三门自动判读**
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

### 1. 拉取 ModelScope 配对数据与多任务补充标签（重要）

ModelScope 数据集仓库 `Fenyan557/rdk` 中的原始配对压缩包（`qm9_pairs/train.jsonl.gz`、`m3d_pairs/train0..6.jsonl.gz`、`pcq_pairs/train.jsonl.gz`）仅存储了单靶标 `gap`。为支持全数据集全性质训练，**本 GitHub 仓库已在 `data/` 目录下直接内置经逐条对齐校验的多任务补充标签与防泄漏文件**（汇总清单见 `data/multitask_labels_manifest.json`）：

- `data/qm9_pairs/qm9_all_targets.npz`（9.0 MB）：**QM9 全部 12 项量子化学性质**（`mu, alpha, homo, lumo, gap, r2, zpve, u0, u298, h298, g298, cv`，热力学四项已精确扣除单原子 `atomref`，与 JSONL `gap` 核验最大偏差 `0.000138 meV`）；
- `data/qm9_pairs/qm9_uncharacterized.json`：QM9 官方 `3,054` 个未表征分子剔除表（转换时自动标记 `split=-1`，零泄漏对齐 GotenNet `seed=1` 划分）；
- `data/m3d_pairs/m3d_all_targets.npz`（38 MB）：**Molecule3D 全部 4 项官方性质**（`mu, homo, lumo, gap`，与 7 个分片 `gap` 核验最大偏差 `0.000487 meV`）；
- `data/m3d_pairs/pcq_decontaminated_mask.npy`：跨库预训练去污评测掩码（`PCQM4Mv2 → Molecule3D` 零重叠测试子集掩码）；
- **PCQM4Mv2**：官方仅 1 项性质 `gap`，原始 `pcq_pairs/train.jsonl.gz` 已 100% 完备，无需额外补充标签。

**标准准备方式（一键拉取 ModelScope 原始构象 + 自动合并 M3D 七分片 + 自动注入多任务补充标签 + 二进制缓存转换与校验）**：

```bash
WORKERS=16 bash scripts/prepare_all_data.sh
# 仅准备指定子集：
DATASETS=pcq,qm9 WORKERS=16 bash scripts/prepare_all_data.sh
```

> **数据准备注意事项**：
> - **切勿清空 `data/` 目录**（`rm -rf data` 会删掉 GitHub 仓库内置的 `*_all_targets.npz` 补充标签）；直接向 `data/` 目录拉取 ModelScope 数据即可共存。
> - 若 `Fenyan557/rdk` 仓库在当前网络/账号下需要鉴权，请先执行 `modelscope login` 或导出 `MODELSCOPE_API_TOKEN`。
> - 转换环境请安装 RDKit（`pip install -e ".[rdkit]"`），以保证原子与化学键特征提取及 Bemis-Murcko 骨架划分口径一致。

如需手动分步下载 ModelScope 原始配对构象：

```bash
modelscope download --dataset Fenyan557/rdk --include 'qm9_pairs/*' --local_dir data
modelscope download --dataset Fenyan557/rdk --include 'pcq_pairs/*' --local_dir data
modelscope download --dataset Fenyan557/rdk --include 'm3d_pairs/*' --local_dir data
cat data/m3d_pairs/train{0..6}.jsonl.gz > data/m3d_pairs/train.jsonl.gz
```

**补充 / 重建多任务标签脚本（若曾清空 `data/` 目录，或在转换缓存后需要原地回填多任务标签）**：

```bash
# 一键检查/补齐 QM9 (12项) + Molecule3D (4项) 标签（若已存在 *_pairs_cache 也会自动原地回填 targets.npy）
bash scripts/complete_dataset_targets.sh

# 仅补充单个数据集，或强制在线重新拉取并核验重建（M3D HTTP-Range 列式拉取需 pip install requests pyarrow）：
DATASETS=qm9 bash scripts/complete_dataset_targets.sh
FORCE=1 WORKERS=7 bash scripts/complete_dataset_targets.sh
```

### 2. 手动流式转换为训练缓存与手术计划并校验

转换器 `chemfix convert` 会自动检测同目录下的 `qm9_all_targets.npz` / `m3d_all_targets.npz` 并将全部 12 项 / 4 项性质写入 `*_pairs_cache/targets.npy`：

```bash
# PCQ / M3D / QM9 全部默认采用 DeMol/PCQ 确定性单构象 RDKit 重建（seed=42, num_confs=1，禁用 16选1 MMFF 筛选）并落盘 pos_dft.npy：
chemfix convert \
  --pairs data/pcq_pairs/train.jsonl.gz \
  --cache-out data/pcq_pairs_cache \
  --plans-out data/pcq_pairs_plans \
  --gap-unit ev \
  --split-mode pcq \
  --save-oracle-pos \
  --rdkit-conformer-mode demol_single \
  --workers 16
chemfix convert \
  --pairs data/m3d_pairs/train.jsonl.gz \
  --cache-out data/m3d_pairs_cache \
  --plans-out data/m3d_pairs_plans \
  --gap-unit ev \
  --split-mode m3d_random \
  --also-scaffold-split \
  --save-oracle-pos \
  --rdkit-conformer-mode demol_single \
  --workers 16
chemfix convert \
  --pairs data/qm9_pairs/train.jsonl.gz \
  --cache-out data/qm9_pairs_cache \
  --plans-out data/qm9_pairs_plans \
  --gap-unit ha \
  --split-mode qm9_goten \
  --save-oracle-pos \
  --rdkit-conformer-mode demol_single \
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

## 核心实验管线主表（对齐 DeMol & GotenNet 编排：21 个训练任务 + 5 个零成本集成评估 = 26 项）

随时可通过 `chemfix manifest`（或 `LIST_ONLY=1 FULL_SUITE=1 bash scripts/run_main_table.sh`）查看实时执行状态清单：

| 所属论文表与主题 | 实验臂 ID | 数量 | 覆盖轨道 × 数据集 | 核心配置 / 单一变量设置 | 必须展示的核心结论 |
| --- | --- | :---: | --- | --- | --- |
| **表 1：主实验表** | `E0_vanilla_*` | 5 训 | `demol×pcq`、`goten×m3d`(Rand/Scaf `6:2:2`)、`goten×qm9`(`seed=1`)、`demol×qm9`(`seed=1`) | 原版无改动 DeMol (ICLR 2026) / GotenNet (ICLR 2025)，$R=0$ | 同配对构象、同官方划分、同超参正面基线 |
| **表 1：主实验表** | `E0ens4_*` | **5 评 (0训)** | 全部 5 组主表基准 | `chemfix evaluate --ensemble-k 4`（复用 `E0_vanilla/best.pt`） | 与 $R=3$ 等算力（4× 前向）的多构象测试期集成基线 |
| **表 1：主实验表** | `E1_demol_*` / `E3_goten_*` | 5 训 | 全部 5 组主表基准 | `demol_paper_pcq_1p5m` / `goten_paper_m3d` / `goten_paper_qm9` (`R=3, basin`) | **`+ ChemFix` 主方法**：`eV`+`meV` 双单位收益与四类面几何改善 |
| **表 2：基准锚点** | `E20_vanilla` / `E20_ref_r3` | 2 训 | `demol×pcq`（锁定 `100k` 步） | 原版无改动 DeMol ($R=0$) vs **`+ ChemFix` 完整方法 ($R=3$)** | 统一预算下的消融对照起点与上界锚点 |
| **表 2 主题一：修正头与手术范式** | `E2a_cont` / `E2a_cart` | 2 训 | `demol×pcq`（锁定 `100k` 步） | 连续扭转角回归头 (`cont`) / 自由 3D 笛卡尔位移头 (`cartesian`) | 为什么必须采用「离散盆地头（防双峰塌零）+ SO(3) 等距手术（零键长漂移）」 |
| **表 2 主题二：四类软平面几何覆盖** | `E2b_cov_conj` / `E2b_cov_acyclic` | 2 训 | `demol×pcq`（锁定 `100k` 步） | 仅①共轭面（11.5%）/ 仅①+②+③非环面（去掉④饱和环虚拟对角键） | 为什么必须覆盖全部四类软平面（局部剂量不足根因 + ④环褶皱独立增益） |
| **表 2 主题三：端到端闭环耦合** | `E20_ref_r0` / `E2c_openloop` | 2 训 | `demol×pcq`（锁定 `100k` 步） | 去掉几何手术（仅静态内坐标 $R=0$）/ 两阶段开环 (`detach_final_pos=true`) | 为什么必须端到端闭环共训（动态手术超越静态特征，且性质梯度必须穿透手术层） |
| **表 3：精修轮数 $R$ 超参分析** | `E3h_r1` / `E3h_r2` / `E3h_r4` (+复用 $R=0,3$) | **3 新训** (+2复用) | `demol×pcq`（锁定 `100k` 步） | 单变量扫描 `n_rounds` $\in \{0, 1, 2, 3, 4\}$ | 展示迭代轮数精度饱和点与推理吞吐 (`mol/s`) 帕累托曲线，验证 $R=3$ 甜点 |

---

## 自动化测试

```bash
pytest
# 或使用标准库 unittest：
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
