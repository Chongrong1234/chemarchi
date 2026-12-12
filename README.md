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

## 快速上手

### 1. 下载配对数据集（ModelScope）

```bash
modelscope download --dataset Fenyan557/rdk --include 'qm9_pairs/*' --local_dir data
modelscope download --dataset Fenyan557/rdk --include 'pcq_pairs/*' --local_dir data
modelscope download --dataset Fenyan557/rdk --include 'm3d_pairs/*' --local_dir data
```

### 2. 流式转换为训练缓存与手术计划并校验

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

### 3. 出厂冒烟自检

```bash
# 无需外部数据即可运行合成构象全链路自检
chemfix smoke --track demol --preset smoke
chemfix smoke --track goten --preset smoke

# 指定真实转换缓存做生产尺寸自检
chemfix smoke --track demol --preset production \
  --cache data/qm9_pairs_cache --plans data/qm9_pairs_plans \
  --batch-size 32 --steps 10 --amp bf16
```

### 4. 启动训练（单卡 / 多卡 DDP）

```bash
# 轨道 A（2 卡 DDP 示例）
NPROC=2 CACHE_DIR=data/pcq_pairs_cache PLANS_DIR=data/pcq_pairs_plans \
  OUT_DIR=outputs/demol_pcq bash scripts/train_demol.sh \
  --set-train total_steps=100000 --set-train batch_size=32

# 轨道 B（2 卡 DDP 示例）
NPROC=2 CACHE_DIR=data/m3d_pairs_cache PLANS_DIR=data/m3d_pairs_plans \
  OUT_DIR=outputs/goten_m3d bash scripts/train_goten.sh \
  --set-train total_steps=100000 --set-train batch_size=32
```

### 5. 评测与诊断工具

```bash
# 评测已保存 checkpoint（支持 --rounds 覆盖进行 r=0 vs r=3 对比）
chemfix evaluate \
  --checkpoint outputs/demol_pcq/best.pt \
  --cache data/pcq_pairs_cache \
  --plans data/pcq_pairs_plans \
  --split val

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
