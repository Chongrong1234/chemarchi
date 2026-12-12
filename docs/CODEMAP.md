# 代码地图（CODEMAP）

`chemfix` 采用标准 `src/` 分层包布局，将**零 PyTorch 依赖的数据/几何基础层**与**双轨可微闭环训练层**严格隔离。

```text
chem-fix/
├── pyproject.toml                   # PEP 621 包定义、依赖分组与 chemfix CLI 入口
├── configs/
│   ├── chemfix_gnn_pcq.json         # ChemFix-GNN (图网络构象修复框架) PCQM4Mv2 独立从头训练配置
│   ├── chemfix_gnn_m3d.json         # ChemFix-GNN Molecule3D 6:2:2 独立从头训练配置
│   ├── chemfix_gnn_qm9.json         # ChemFix-GNN QM9 全 12 性质独立从头训练配置
│   ├── chemfix_transformer_pcq.json # ChemFix-Transformer (Transformer 构象修复框架) PCQM4Mv2 1.5M 独立从头训练配置
│   ├── chemfix_transformer_m3d.json # ChemFix-Transformer Molecule3D 独立从头训练配置（对齐 DeMol PCQ 线性衰减/10% warmup/四项损失）
│   ├── chemfix_transformer_qm9.json # ChemFix-Transformer QM9 纯净 8L/d=384 独立从头训练配置（线性衰减/10% warmup，mask=0, noise=0）
│   ├── demol_paper_pcq_1p5m.json    # DeMol 原论文全量配置（12L / d=768 / ffn_mult=1 / 1.5M steps）
│   ├── demol_paper_180m.json        # DeMol 100k 控制预算配置（12L / d=768 / ffn_mult=1）
│   ├── demol_12L_d768.json          # DeMol 扩展高容量配置（12L / d=768 / ffn_mult=4）
│   ├── goten_paper_qm9.json         # GotenNet 原论文 QM9 精确配置（expnorm RBF=64 / ReduceLROnPlateau / MSE）
│   ├── goten_paper_m3d.json         # GotenNet-L 原论文 M3D 6:2:2 精确配置（8L / d=384 / cosine）
│   ├── goten_large.json             # GotenNet-L 通用配置（8L / d=384）
│   └── goten_base.json              # GotenNet-Base 通用配置（6L / d=256）
├── src/chemfix/
│   ├── constants.py                 # 单一权威常量源：物理单位、词表、21M 校准盆地中心、数组协议
│   ├── config.py                    # 强类型配置 dataclass、预设规格与 KEY=VAL 覆盖解析器
│   ├── chem/                        # 纯 NumPy（+ 可选 RDKit）分子图与几何算法（零 torch 依赖）
│   │   ├── graph.py                 # 共价半径成键、邻接矩阵、BFS 最短路 (SPD)、线图、无弦环搜索
│   │   ├── dihedral.py              # 二面角权威符号计算、退化轴判定、盆地打标、NumPy Rodrigues 旋转、深度序校验
│   │   ├── features.py              # 7 原子字段 / 5 键字段编码（RDKit 主后端 + 纯 NumPy 拓扑回退）
│   │   └── planes.py                # 零 DFT 推理期四类软平面枚举与 BFS 深度序手术计划构建器
│   ├── data/                        # 数据转换、官方/Scaffold 划分、离线校验、盆地校准与数据加载器
│   │   ├── cache_io.py              # .npy 内存映射读写、GotenNet QM9(seed=1)/M3D(6:2:2)/Scaffold 划分与外部划分加载
│   │   ├── convert.py               # 多进程流式 pairs JSONL(.gz) -> cache + plans + DeMol 单构象 RDKit 重建与全 12 靶标转换器
│   │   ├── smiles_eval.py           # 纯 SMILES 官方集单构象 RDKit（对齐 DeMol/Uni-Mol，零 MMFF 多构象筛选）零丢分子缓存转换工具
│   │   ├── validator.py             # 离线缓存/计划完整性与 SO(3) 执行深度序校验器
│   │   ├── calibration.py           # 经验 DFT 二面角盆地校准审计与锚点距离-扭转角审计
│   │   ├── rmd17.py                 # 零 PyTorch 依赖 rMD17 轨迹加载、950/50 划分与合成力场生成器
│   │   └── dataset.py               # PyTorch PairsDataset（支持训练/评测构象分离：DFT 训练 -> RDKit 评测，零测试期 DFT 泄漏）
│   ├── geometry/                    # 双轨共享可微几何手术栈（PyTorch）
│   │   ├── ops.py                   # 零点安全范数、成对距离、有向二面角、防撞统计与键长漂移度量
│   │   ├── surgery.py               # 按深度序串行现算转轴的可微 Rodrigues 手术与多构象盆地采样
│   │   ├── ic_features.py           # 在线解析重算显式内坐标特征（键级供轨道 A，原子级供轨道 B）
│   │   └── head.py                  # BasinRefineHead / 特征容量对齐 ContinuousRefineHead / CartesianRefineHead
│   ├── models/                      # 双构象修复框架与主流 2D/3D 基线模型库（共享 ClosedLoopOutput 契约）
│   │   ├── frameworks.py            # 范式级封装：ChemFixGNN (图网络构象修复框架) & ChemFixTransformer (Transformer 构象修复框架)
│   │   ├── baselines.py             # 10 类主流 2D/3D 基线统一适配器（GIN-VN/SchNet/DimeNet++/SphereNet/ComENet/PaiNN/ET/LEFTNet/TensorNet/ViSNet）
│   │   ├── protocol.py              # ClosedLoopOutput 统一输出协议与参数统计工具
│   │   ├── encoding.py              # DeMol 高斯基核、SPD 偏置与手性感知双通道二面角偏置
│   │   ├── demol.py                 # Transformer 构象修复引擎：DeMolTrack（双螺旋块 + 键级表示融合修正头 + R 轮闭环）
│   │   ├── goten.py                 # 图网络构象修复引擎：GotenTrack（紧凑扁平图 + 等变 Dipole/<R^2> 头 + R 轮闭环）
│   │   └── lora.py                  # 可选低秩适配器工具
│   ├── training/                    # 双轨通用生产训练引擎
│   │   ├── losses.py                # TargetStandardizer、MultiTaskLoss、按面类型掩码几何监督与盆地命中统计
│   │   ├── ema.py                   # 裸模型 EMA 影子权重与线性 warmup/decay 调度器
│   │   ├── dist.py                  # DDP 进程组生命周期、随机种子、Rank-0 日志与原子 checkpoint 保存
│   │   ├── rmd17.py                 # rMD17 保守力场（E 与 F = -grad E）局部几何敏感度训练/评测器
│   │   └── trainer.py               # ClosedLoopTrainer（含 Gate-4 盆地准确率、Stay 率、碰撞率与 K 构象集成评测）
│   ├── reporting.py                 # 零 PyTorch 依赖主表/多随机种子/消融/规模涌现/rMD17 四门自动汇总器
│   └── cli/
│       └── main.py                  # chemfix 统一入口（convert/validate/calibrate/anchor-audit/train/evaluate/rmd17/smoke/summarize/upload）
├── scripts/                         # 参数化 Shell 与数据/评测辅助脚本（无任何硬编码路径或凭据）
│   ├── prepare_all_data.sh          # 一键下载、多任务标签检查、M3D 七分片合并、流式转换与零泄漏校验
│   ├── complete_dataset_targets.sh  # 一键补充/回填 QM9 (12项) 与 Molecule3D (4项) 多任务性质标签
│   ├── complete_dataset_targets.py  # QM9 (qm9_eV) 与 M3D (HTTP-Range 列存流式) 多任务标签对齐与缓存回填器
│   ├── audit_zero_leakage.sh        # 一键数据集零泄漏与跨库去污掩码审计脚本
│   ├── audit_zero_leakage.py        # 原始 JSONL / 转换缓存防泄漏与跨库重叠审计器
│   ├── run_main_all_tasks.sh        # 双构象修复框架全数据集独立从头训练 + 18 项零训练内部消融一键调度（零跨数据集微调）
│   ├── run_m3d_rdkit_suite.sh       # 主表 II：Molecule3D GotenNet Table 2 样式 5 列套件（单构象无 MMFF 筛选：外部基线 DFT训->RDKit评，本文 RDKit训+DFT监督->RDKit评）
│   ├── run_qm9_native_suite.sh      # 主表 III：QM9 全 12 项性质 100% 独立原生套件（与 M3D 同款单构象无 MMFF 筛选：外部基线 DFT训->RDKit评，本文 RDKit训+DFT监督->RDKit评，零微调）
│   ├── run_main_table.sh            # 对标 DeMol/GotenNet 三表实验矩阵调度（支持 DDP、分卡并发与断点续训）
│   ├── run_internal_ablations.sh    # 18 项零训练成本模块内部消融与轮数收敛扫描套件
│   ├── eval_opensource_ckpts.py     # 开源 3D 模型权重统一 RDKit 构象零泄漏评测适配器
│   ├── convert_dataset.sh           # 单数据集转换与校验脚本
│   ├── train_demol.sh               # 轨道 A 单实验启动器（单卡 / 单机多卡 / 多机多卡 DDP）
│   └── train_goten.sh               # 轨道 B 单实验启动器（单卡 / 单机多卡 / 多机多卡 DDP）
├── vendor/gotennet/                 # 上游 GotenNet (MIT) 源码 fork（含 ic_proj 注入与热启动加载修复）
└── tests/                           # 单元测试与端到端集成测试套件
```

---

## 数据与训练闭环流向

```text
pairs JSONL(.gz) (配对 RDKit/DFT 面角标签 + gap；PCQ/M3D/QM9 全数据集默认以 demol_single 单构象重建，禁用 MMFF 筛选)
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
