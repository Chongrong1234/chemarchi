# chem-fix-pairs：几何修正训练样本（RDKit 输入 + DFT 几何标签）

阶段 0b 训练样本：每条记录 = 一个分子的「映射后 RDKit 构象（模型输入）+ 面定义下的
DFT 几何标签 + gap」。生成代码：`chem-fix` 仓库 `scripts/data/build_training_pairs.py`
（配合 `map_pair_conformers.py`），设计依据见 `docs/全量几何修正架构.md`（v4.1）§五/§5.2/§7.3。

## 目录结构

| 子目录 | 数据源 | 规模 | 说明 |
| --- | --- | --- | --- |
| `qm9_pairs/` | QM9（qm9.sdf + gdb9 标签） | 123,404 分子（成功 92%） | `train.jsonl.gz` + `train_stats.json` |
| `pcq_pairs/` | PCQM4Mv2 train（SDF 直读 + canon gap 标签） | ~329 万 | 同上 |
| `m3d_pairs/` | Molecule3D（7 个 parquet 分片） | ~234 万 | `train0~6.jsonl.gz` + 每片 stats |

## 每条记录的字段

**模型输入（RDKit 侧）**
- `z`：全原子原子序
- `pos`：best-of-16 MMFF 选优构象坐标（全原子，RDKit 原子序）
- `bonds`：`[[a, b, order, in_ring], ...]`（order: 1/2/3/4）
- `heavy_r` / `d_order`：重原子映射审计（RDKit 重原子序 → DFT 原始索引）

**几何标签（DFT 侧，映射后共享骨架上的逐可修面角 `planes`）**
- `type`：1=共轭面间 2=sp³三角面间 3=sp²-sp³混合 4=饱和环褶皱
- `u, v`：旋转轴（全原子索引；type4 为环虚拟对角键）
- `side`：手术子树（断轴后较小侧 BFS 子树含 H；type4 为短弧原子∪取代基）
- `depth`：执行序深度（axis(j)⊆subtree(i) ⇒ i 先于 j）
- `ring_size`：type4 的环尺寸（其余 0）
- `tau_r` / `tau_d`：RDKit / DFT 面角（度，有号）
- `cos_d` / `sin_d`：DFT 面角 (cos,sin) 有向存储
- `dtau`：wrap180(τ_d − τ_r)（度）
- `basin`：最近盆地类别；`delta`：wrap(τ_d − μ_basin)（hurdle 幅度监督目标）

**性质标签**：
- ModelScope 原始 `*.jsonl.gz` 内携带 `gap`（PCQ 原生 homo-lumo gap / M3D = lumo−homo / QM9 同）。
- **GitHub 仓库内置多任务补充标签（见 `data/multitask_labels_manifest.json`）**：
  - `qm9_pairs/qm9_all_targets.npz`：QM9 全 12 项性质（`mu, alpha, homo, lumo, gap, r2, zpve, u0, u298, h298, g298, cv`，已扣减单原子 `atomref`）+ `qm9_uncharacterized.json`（3,054 未表征剔除表）；
  - `m3d_pairs/m3d_all_targets.npz`：Molecule3D 全 4 项官方性质（`mu, homo, lumo, gap`，按 7 分片偏移严格对齐）；
  - `chemfix convert` 转换缓存时会自动将上述 Sidecar `.npz` 注入 `*_pairs_cache/targets.npy`；若需重新生成或向已有缓存原地回填，运行仓库根目录 `bash scripts/complete_dataset_targets.sh`。

## 生成口径

1. SMILES/SDF → ETKDGv3 × 16 构象 + MMFF 能量选优（best-of-16，§7.3 协议）
2. 面枚举（拓扑）：共轭分量规则 + 酰胺例外；SSSR 饱和环扇形虚拟对角键 N−3 根
3. 坐标映射：VF2 枚举全部等价映射，自同构消歧 = 全部面角 argmin Σ wrap180(Δτ)²
4. 手术子树 + 深度序离线算好，修正器直接消费
5. seed = 42 + 分子 key；geomhead 词表经 AST 静态解析自 `demol/geomhead.py`

各子集的逐成分误差统计（|Δτ| 分布、basin 翻转率等）见同目录 `*_stats.json`。
