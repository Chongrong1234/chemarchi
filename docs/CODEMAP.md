# 代码地图（CODEMAP）

`chemfix` 采用标准 `src/` 分层包布局，将**零 PyTorch 依赖的数据/几何基础层**与**双轨可微闭环训练层**严格隔离。

```text
chem-fix/
├── pyproject.toml                   # PEP 621 包定义、依赖分组与 chemfix CLI 入口
├── configs/
│   ├── demol_12L_d768.json          # 轨道 A 生产配置（12L / d=768 / ffn_mult=4）
│   └── goten_base.json              # 轨道 B 生产配置（GotenNet E(3) 等变骨干）
├── src/chemfix/
│   ├── constants.py                 # 单一权威常量源：物理单位、词表、21M 校准盆地中心、数组协议
│   ├── config.py                    # 强类型配置 dataclass、预设规格与 KEY=VAL 覆盖解析器
│   ├── chem/                        # 纯 NumPy（+ 可选 RDKit）分子图与几何算法（零 torch 依赖）
│   │   ├── graph.py                 # 共价半径成键、邻接矩阵、BFS 最短路 (SPD)、线图、无弦环搜索
│   │   ├── dihedral.py              # 二面角权威符号计算、退化轴判定、盆地打标、NumPy Rodrigues 旋转、深度序校验
│   │   └── features.py              # 7 原子字段 / 5 键字段编码（RDKit 主后端 + 纯 NumPy 拓扑回退）
│   ├── data/                        # 数据转换、离线校验、盆地校准与单数据集加载器
│   │   ├── cache_io.py              # .npy 内存映射缓存与手术计划读写、数据集划分
│   │   ├── convert.py               # 多进程流式 pairs JSONL(.gz) -> cache + plans 转换器
│   │   ├── validator.py             # 离线缓存/计划完整性与 SO(3) 执行深度序校验器
│   │   ├── calibration.py           # 经验 DFT 二面角盆地校准审计与锚点距离-扭转角审计
│   │   └── dataset.py               # PyTorch PairsDataset、dense collate 与 DDP DataLoader 构建
│   ├── geometry/                    # 双轨共享可微几何手术栈（PyTorch）
│   │   ├── ops.py                   # 零点安全范数、成对距离、有向二面角 (cos,sin)、结构掩码、防撞铰链损失
│   │   ├── surgery.py               # 按深度序串行现算转轴的可微 Rodrigues 子树手术
│   │   ├── ic_features.py           # 在线解析重算显式内坐标特征（键级供轨道 A，原子级供轨道 B）
│   │   └── head.py                  # BasinRefineHead（0 号保持槽 + 1..C 盆地 + ST-Gumbel + 有界幅度）与真类别 hurdle L1
│   ├── models/                      # 双轨闭环模型（共享 ClosedLoopOutput 契约）
│   │   ├── protocol.py              # ClosedLoopOutput 统一输出协议与参数统计工具
│   │   ├── encoding.py              # DeMol 高斯基核、SPD 偏置与手性感知双通道二面角偏置
│   │   ├── demol.py                 # 轨道 A：DeMolTrack（双螺旋块 + 内嵌修正头 + 四任务头 + R 轮闭环）
│   │   ├── goten.py                 # 轨道 B：GotenTrack（紧凑扁平图 + GotenNet 骨干 + x_inv 压缩 + R 轮闭环）
│   │   └── lora.py                  # LoRA 低秩微调适配器注入与冻结工具
│   ├── training/                    # 双轨通用生产训练引擎
│   │   ├── losses.py                # TargetStandardizer、MultiTaskLoss、几何监督与按平面加权残差统计
│   │   ├── ema.py                   # 裸模型 EMA 影子权重与线性 warmup/decay 调度器
│   │   ├── dist.py                  # DDP 进程组生命周期、随机种子、Rank-0 日志与原子 checkpoint 保存
│   │   └── trainer.py               # ClosedLoopTrainer（双轨统一训练、AMP、梯度累积、r0_mae 与逐类 tau_err 评测）
│   ├── reporting.py                 # 零 PyTorch 依赖实验主表/消融副表与预注册三门判决自动汇总器（MD/CSV/JSON）
│   └── cli/
│       └── main.py                  # chemfix 统一命令行入口（convert/validate/calibrate/anchor-audit/train/evaluate/smoke/summarize/upload）
├── scripts/                         # 参数化 Shell 启动脚本（无任何硬编码路径或凭据）
│   ├── prepare_all_data.sh          # 一键下载、M3D 七分片合并、多进程流式转换与完整性校验
│   ├── run_main_table.sh            # 一键全量主表/消融实验矩阵调度（支持 DDP、分卡并发对照、断点续训与自动汇总出表）
│   ├── convert_dataset.sh           # 单数据集转换与校验脚本
│   ├── train_demol.sh               # 轨道 A 单实验启动器（单卡 / 单机多卡 / 多机多卡 DDP）
│   └── train_goten.sh               # 轨道 B 单实验启动器（单卡 / 单机多卡 / 多机多卡 DDP）
├── vendor/gotennet/                 # 上游 GotenNet (MIT) 源码 fork（含 ic_proj 注入与热启动加载修复）
└── tests/                           # 单元测试与端到端集成测试套件
```

---

## 数据与训练闭环流向

```text
pairs JSONL(.gz) (RDKit best-of-16 构象 + 自同构消歧 DFT 面角标签 + gap)
        │
        ▼  chemfix convert (chemfix.data.convert)
*_cache/ (.npy 分子图特征) + *_plans/ (.npy 手术计划)
        │
        ▼  chemfix validate (chemfix.data.validator)
PairsDataset ──collate_pairs──▶ batch + plan
        │
        ├──▶ 轨道 A: DeMolTrack  ──┐
        │                          ├──▶ ClosedLoopOutput ──▶ ClosedLoopTrainer
        └──▶ 轨道 B: GotenTrack  ──┘
```

## 关键不变量锚点

- **二面角符号**：`pairs` 记录与训练器符号严格相反（$\tau_{\text{pairs}} \equiv -\tau_{\text{trainer}}$），转换期统一取负并以 $0.05^\circ$ 容差逐面自校验。
- **盆地槽位 1 基**：`0` 号槽固定为“保持（stay）”动作（$\mu_0 = \tau_r, \delta_0 = 0$），真实盆地占 `1..C` 槽；`quad_basin > 0` 为有效几何监督门控。
- **幅度真类别 Hurdle 监督**：盆地内偏移有界回归 $\delta_c \in [-30^\circ, +30^\circ]$，L1 损失仅抽取真类别槽位 `delta[..., c_true]` 与 `quad_delta`（弧度）计算，不污染 `0` 号保持槽。
- **物理单位统一**：`targets[:, 4]`（`gap`）统一以 **meV** 存储与评测（`ha × 27211.386` / `ev × 1000`）。
