# ChemFix — ICML 方法总览图：完整绘图提示词

> 交付物：可直接粘贴给图像生成模型（GPT-4o / Gemini image / Wan 等）的完整英文提示词。
> 图内标签为英文（ICML 投稿要求）；本说明部分为中文。
> 状态：**提示词已交付，图像未渲染**。所有公式与机制均溯源到仓库代码（见文末溯源表）。

---

## 一、设计说明（中文）

**核心结论（读者数秒内应理解）**：修正器与预测器是同一套参数；性质梯度穿过 R 轮可微等距扭转手术反塑骨干——网络在"学修构象"的同时"学会读修好的构象"。

**布局**（技能"训练与部署"范式）：
- 顶部绿色带 = 训练（DFT 标签 + 总损失 + 梯度回路）；
- 中部主链 = 输入(蓝) → 闭环核心(紫：骨干 → 盆地双头 → Rodrigues 手术，×R 循环) → 读出(黄)；
- 底部灰色条 = 推理（同管线、冻结权重、argmax、无噪声无标签）；
- 三条关键公式分别放在：决策（双头卡片下方公式面板）、执行（同面板）、优化（训练带损失卡）。

**保留的最关键公式（3 条，逐字核对代码）**：
1. 决策：`c* = argmax Gumbel(logits);  Δτ = clip(wrap(μ_c* + δ_c* − τ_r), ±60°)`
2. 执行：`p′ = p₀ + v·cos Δτ + (k̂×v)·sin Δτ + k̂(k̂·v)(1−cos Δτ)`
3. 优化：`L = L_prop(pos_R) + λ(t)·(L_CE + L_L1) + 0.1·L_prop(r=0) + L_clash`

**关键不变量（图中必须正确表达）**：
- 手术等距：键长键角精确保持；环走虚拟对角键；
- 方向是离散盆地决策（0 号保持槽 + 1..C 校准盆地），ST-Gumbel 硬前向，禁止概率线性加权（防塌零）；
- zero-init ⇒ 第 0 步严格恒等（保护 warm start）；
- 性质损失只算末轮修正几何；梯度穿透全部 R 轮（轮间不 detach）；仅 r=0 校准通路 detach 骨干；
- 训练/推理输入同分布（RDKit ETKDG×16 → MMFF best-of-1）；推理用确定性 argmax；
- 双轨（DeMol / GotenNet）共享同一套手术栈与双头。

**节点清单（11 个）**：N1 RDKit 构象、N2 离线手术计划、N3 DFT 标签(仅训练)、N4 双轨骨干、N5 盆地双头、N6 可微手术、N7 性质头、N8 闭环损失、N9/N10/N11 推理三步。
**边清单（13 组 / 14 支箭头）**：见提示词 §6；虚线 2 组（E9 梯度×2 分支、E14 权重部署×1）。
**贴纸（4 个，无脸）**：分子(N1)、锁(N5, zero-init 恒等)、盾牌(N6, 等距)、循环符号(R2 标题条)。无吉祥物。

**可读性核算**：画布 3300×1820；ICML 双栏宽 6.75 in ⇒ ≈489 dpi；正文 46 px ≈ 6.8 pt，公式 42 px ≈ 6.2 pt，满足最终版面可读。长公式已按面板宽度核算为单行可容纳。

---

## 二、完整生成提示词（英文，直接复制以下整段）

```text
Publication-ready academic overview diagram, hand-drawn Excalidraw-style ink lines with subtle wobble and occasional corner overshoot; diagonal-hatched pastel section bands on near-white paper; thick dark outlines; bold white serif titles on saturated solid banner bars; chunky outlined block arrows; sparse die-cut sticker icons with soft shadows; clear hierarchy, precise scientific labels, generous whitespace.

## 1. Purpose and scientific content

System: ChemFix — closed-loop conformation refinement for molecular property prediction.
Main takeaway: one shared parameter set both refines and predicts; property gradients flow through R rounds of differentiable isometric torsion surgery, so the backbone learns to read the refined geometry it helped create.
Reading direction: left-to-right main chain in the middle band; top band = training; bottom strip = inference.
Preserve exactly these scientific invariants:
(1) surgery is isometric — all bond lengths and bond angles exactly preserved; rings rotate about virtual diagonal bonds;
(2) the direction decision is discrete: slot 0 = "stay" plus calibrated basins 1..C, with Straight-Through Gumbel hard forward / soft backward — never a linear probability-weighted average;
(3) zero initialization makes step 0 an exact identity (delta-tau = 0), protecting warm-started backbones;
(4) the property loss is computed only on the final refined geometry; gradients pass through all R surgery rounds with no inter-round detach; only the r=0 calibration pass detaches the backbone;
(5) training and inference use the identical input protocol (RDKit ETKDG x16, MMFF best-of-1); inference uses deterministic argmax, no Gumbel noise, no labels, no losses;
(6) two backbone tracks (DeMol dual-graph Transformer; GotenNet E(3)-equivariant GNN) share the same surgery stack and dual head.
Use only the supplied nodes, edges, labels, and notation. Do not invent mechanisms, numbers, or results.

## 2. Canvas and layout

Canvas: 3300 x 1820 px, approximately 1.8:1; near-white paper #FDFDFB, optional grain <= 3%.
Outer margins: 36 px; gutters: 16-20 px.
Regions (5):
- R4 TRAINING (top band, green): x 36..3264, y 36..340. Banner is a left-aligned tab x 36..880, y 36..100; the top area right of x 880 is open hatched space reserved for arrow entry.
- Gradient corridor: y 340..390 (reserved, no text).
- Middle band y 390..1370, three regions side by side:
  - R1 INPUT (blue): x 36..636. Full-width banner y 390..450.
  - R2 CLOSED-LOOP CORE (purple): x 656..2656. Banner is a left-aligned tab x 656..1600, y 390..445; the area x 1600..2656, y 390..470 is open hatched space reserved for gradient-arrow entry, with a small handwritten annotation "xR iterative rounds".
  - R3 READOUT (yellow): x 2676..3264. Full-width banner y 390..450.
- Gutter y 1370..1400 (reserved for the deployment arrow).
- R5 INFERENCE (bottom strip, gray): x 36..3264, y 1400..1620. Banner tab x 36..1100, y 1400..1460; area right of x 1100 at the strip top is open for arrow entry.
- Caption area: y 1660..1760, centered.
Reserved arrow corridors: left outer margin lane x ~18 (E14 only); right outer margin lane x ~3282 (E8 only); top margin lane y ~18 (E14 only); gradient corridor y 340..390; sub-banner lane inside R2 at y ~470; loop lane inside R2 at y 1020..1180 (two parallel sub-lanes: E6 at y ~1090, E3 at y ~1150).
Keep text, cards, arrows, and shadows inside their assigned bounds. Allowed boundary exceptions: only E8 and E14 may run inside the outer margin lanes.

## 3. Visual system

Ink #1A1A1A; cards white #FFFFFF.
At this canvas width use approximately 3.5 px band borders, 3 px card and block-arrow outlines, 1.5 px feedback lines and hatch strokes.
White band backgrounds with 45-degree pastel hatch lines spaced approximately 8 px apart. Saturated solid colors belong on title bars only.
Region palette:
- R1 INPUT: hatch #AFCDE8, banner #16324F.
- R4 TRAINING: hatch #B9E2C3, banner #1E5631.
- R2 CORE: hatch #D6C8EA, banner #3E2A56.
- R3 READOUT: hatch #EFDF9A, banner #6B6220.
- R5 INFERENCE: hatch #DDDDDD, banner #333333.
Accent meanings: main flow = chunky block arrows in the owning region's banner color; gradient paths = green #3E9B4F dashed; deployment = gray #333333 dashed; auxiliary thin lines = dark ink. No amber, no budget semantics.
Cards: 10 px corner radius; chips: 4 px.
Soft card and sticker shadows #00000022, approximately 3 px down-right; no band shadows.
Every outline has subtle hand-drawn wobble without compromising legibility. No gradients, no 3D, no neon, no photorealism.

## 4. Typography

White bold serif banner titles (66 px); dark bold serif card headings (52 px); clean humanist sans body labels (46 px); monospace formulas (42 px); chip text 36 px; handwritten italic annotations 38 px; serif caption 44 px.
Each label uses at most two short lines. Render subscripts accurately: mu with subscript c*, delta with subscript c*, tau with subscript r, pos with subscript 0 and subscript R, L with subscripts prop / CE / L1 / clash, lambda(t), theta*.
Label language: English.
Allowed notation: tau_r, delta-tau, mu_c*, delta_c*, c*, pos_0, pos_R, p_0, v, k-hat, r, theta, (cos tau, sin tau), lambda(t), L_prop, L_CE, L_L1, L_clash, theta*, R=3, +/-60 deg, +/-30 deg, 0.1, 1.0->0.2, x16, best-of-1, sp3, sp2, E(3), delta-epsilon, tanh, argmax, Gumbel, clip, wrap.
Minimum text size at final double-column display (6.75 in wide): approximately 6.5 pt.

## 5. Region and node inventory (11 nodes)

R1 INPUT — banner "Input".
- N1 "RDKit Conformer"; lines: "ETKDG x16 candidates" / "MMFF best-of-1 -> pos_0"; molecule sticker at card top-right; position x 70..600, y 490..790.
- N2 "Offline Surgery Plan"; lines: "quads + subtree masks" / "BFS depth order"; four chips in a row: "conj", "sp3-sp3", "sp2-sp3", "ring"; footer chip: "rings: virtual diagonal bonds"; position x 70..600, y 820..1180.

R2 CLOSED-LOOP CORE — banner tab "Closed-Loop Refinement · R=3 · shared weights", with a circular-arrow sticker inside the tab next to the title.
- N4 "Backbone (2 tracks)"; lines: "A: DeMol Transformer" / "B: GotenNet E(3)-GNN"; chips: "dual-graph: atoms + bonds", "IC-first: r · theta · (cos tau, sin tau)", "dual-channel chiral tau bias"; position x 690..1310, y 490..1000.
- N5 "Basin Dual Head"; lines: "dir: stay slot + C basins" / "ST-Gumbel hard forward"; chips: "mag: tanh x +/-30 deg", "anti · gauche+/- · pucker"; lock sticker at card top-right with chip "zero-init => delta-tau = 0"; position x 1340..1960, y 490..1000.
- N6 "Rodrigues Surgery"; lines: "BFS depth order, live axes" / "rigid subtree rotation"; shield sticker at card top-right with chip "bonds & angles exact"; chip "rings: virtual diagonal bonds"; position x 1990..2610, y 490..1000.
- Key-equations panel (part of R2, white card, heading "Key equations"), x 690..2610, y 1200..1355, two monospace lines:
  F1 tagged "(decision)":  c* = argmax Gumbel(logits);   delta-tau = clip(wrap(mu_c* + delta_c* - tau_r), +/-60 deg)
  F2 tagged "(execution)": p' = p_0 + v cos(delta-tau) + (k-hat x v) sin(delta-tau) + k-hat (k-hat . v)(1 - cos(delta-tau))
  Handwritten footer annotation: "only soft inter-plane angles refined — bonds & angles are anchors, never modified".

R3 READOUT — banner "Readout".
- N7 "Property Head"; lines: "reads final pos_R" / "gap / delta-epsilon (meV)"; chip "train dist = test dist"; position x 2700..3240, y 600..1050.

R4 TRAINING — banner tab "Training — closed-loop co-training".
- N3 "DFT Labels (train only)"; lines: "basin class + delta_true" / "automorphism-disambiguated"; position x 80..830, y 130..320.
- N8 "Closed-Loop Loss"; one monospace formula line:
  F3: L = L_prop(pos_R) + lambda(t) · (L_CE + L_L1) + 0.1 · L_prop(r=0) + L_clash
  chip: "L_L1: hurdle L1 on true-basin offset"; handwritten annotation: "lambda: 1.0->0.2 · no inter-round detach · r=0 pass: backbone detached"; position x 900..3220, y 130..320.

R5 INFERENCE — banner tab "Inference — frozen weights theta*".
- N9 "RDKit 16->1"; line: "same input protocol"; position x 120..820, y 1475..1600.
- N10 "R=3 argmax rounds"; line: "no Gumbel noise, no labels"; position x 980..1880, y 1475..1600.
- N11 "gap / delta-epsilon prediction"; line: "frozen weights theta*"; position x 2040..3180, y 1475..1600.
- Small handwritten annotation at strip right end: "no losses · no supervision".

## 6. Complete arrow inventory (13 edge groups, 14 actual arrows)

Draw exactly the edges in this table and no additional arrows.

| ID | Source | Target | Type | Color | Exact label | Routing |
| E1 | N1 | N4 | BLOCK | #3E2A56 | pos_0 | short diagonal, input region right edge to N4 left side (upper entry) |
| E2 | N2 | N4 | BLOCK | #3E2A56 | graph + plan | short diagonal, N2 right side to N4 left side (lower entry) |
| E3 | N2 | N6 | THIN_SOLID | #3E2A56 | subtree masks · depth order | exit N2 right side at y ~1150, run right in the lower loop sub-lane, rise into N6 bottom at x ~2450 |
| E4 | N4 | N5 | BLOCK | #3E2A56 | repr + (cos tau, sin tau) | horizontal between cards |
| E5 | N5 | N6 | BLOCK | #3E2A56 | delta-tau | horizontal between cards |
| E6 | N6 | N4 | BLOCK | #3E2A56 | round r+1 · IC recompute | loop return: exit N6 bottom at x ~2150, run left in the upper loop sub-lane y ~1090, rise into N4 bottom at x ~1000 |
| E7 | N6 | N7 | BLOCK | #6B6220 | pos_R (after R rounds) | horizontal, exits R2 into readout |
| E8 | N7 | N8 | THIN_SOLID | #1E5631 | L_prop | exit N7 right side, right outer margin lane x ~3282, up, enter N8 right side |
| E9 | N8 | N4 and N5 | DASHED (grouped, 2 branches) | #3E9B4F | grad through all R rounds (no detach) | trunk exits N8 bottom at x ~2200, drops through the gradient corridor and the R2 open top zone, runs left in the sub-banner lane y ~470; branch 1 drops into N5 top at x ~1750; branch 2 continues left and drops into N4 top at x ~1000; open-V heads |
| E11 | N3 | N8 | BLOCK | #1E5631 | DFT basin labels | short horizontal inside the training band |
| E12 | N9 | N10 | BLOCK | #333333 | none | horizontal inside inference strip |
| E13 | N10 | N11 | BLOCK | #333333 | none | horizontal inside inference strip |
| E14 | N8 | N10 | DASHED | #333333 | trained weights theta* (frozen) | exit N8 top at x ~950 through the open training-band top zone, top margin lane y ~18, left to left margin lane x ~18, down to gutter y ~1385, right to x ~1430, drop into N10 top through the open inference-strip zone; open-V head |

Main flow uses chunky outlined block arrows. Auxiliary feedback uses thin sketchy solid lines. Gradient and deployment edges use approximately 7 px dashes with open-V heads.
Total edge groups: 13. Actual arrows: 14 (E9 has 2 branches). Dashed groups: E9, E14. No budget arrows; amber is unused.
Route feedback around text using the reserved corridors. Arrowheads must clearly reach their intended targets. No two lines overlap at the same point; the layout above produces zero crossings.

## 7. Shared components

None. (No repeated status tables in this figure.)

## 8. Stickers and mascots

Flat die-cut stickers with dark outlines and small soft shadows, all faceless, exactly 4:
(1) molecule sticker on N1 top-right; (2) lock sticker on N5 top-right (meaning: zero-init identity); (3) shield sticker on N6 top-right (meaning: isometric validity); (4) circular-arrow sticker inside the R2 banner tab (meaning: xR iteration).
Mascots: none. No faces anywhere. Decorative icons must not imply extra nodes or flows.

## 9. Caption

Centered serif caption below the diagram: "Fig. 1: Overview of ChemFix: closed-loop basin-attractor conformation refinement co-trained with property prediction."

## 10. Hard constraints and final checks

Exact region count: 5. Exact node count: 11 (plus one key-equations panel inside R2). Exact edge-group count: 13 (14 arrows). Exact dashed-edge IDs: E9 (2 branches), E14. Exact sticker count: 4. Exact mascot count: 0. Exact formula count: 3 (F1, F2, F3), reproduced verbatim.
Semantic invariants to verify: isometric surgery label on N6; stay-slot + ST-Gumbel hard-forward labels on N5; zero-init identity lock on N5; "no detach" on the gradient path; property readout on final pos_R; identical input protocol in training and inference; argmax (no noise) in inference.
No omitted or invented labels, clipped text, overlapping labels, arrows through text, or unreadable microtype.
No flat solid section fills, mechanically straight outlines, gradients, 3D rendering, neon, photorealism, dark backgrounds, unlisted mascots, or unlisted arrows.
```

---

## 三、备用短提示词（上下文受限的模型用）

```text
Publication-ready academic overview diagram, hand-drawn Excalidraw style, diagonal-hatched pastel bands on near-white paper, thick ink outlines, white serif titles on solid banner bars, chunky outlined block arrows, sparse die-cut stickers.
Method figure for "ChemFix": closed-loop molecular conformation refinement. Middle band, left to right: blue Input band (RDKit ETKDG x16 -> MMFF best-of-1 conformer; offline surgery plan with 4 soft plane types: conj, sp3-sp3, sp2-sp3, ring via virtual diagonal bonds) -> purple Closed-Loop Core (Backbone: DeMol Transformer / GotenNet E(3)-GNN with internal-coordinate inputs r, theta, (cos tau, sin tau) -> Basin Dual Head: direction classification over stay-slot + basins with ST-Gumbel hard forward, magnitude tanh x +/-30 deg -> differentiable Rodrigues subtree surgery, BFS depth order, isometric: bond lengths & angles exact) with a thick loop-return arrow "round r+1, IC recompute, xR shared weights" -> yellow Readout (property head on final pos_R, gap / delta-epsilon in meV).
Top green Training band: DFT basin labels (train only) + loss card "L = L_prop(pos_R) + lambda(t)(L_CE + L_L1) + 0.1 L_prop(r=0) + L_clash", green dashed gradient arrow returning through all R surgery rounds into head and backbone, labeled "no detach".
Bottom gray Inference strip: same RDKit 16->1 input -> R=3 argmax rounds (no Gumbel noise) -> prediction; gray dashed arrow "trained weights theta* (frozen)" from training to inference.
Key equations panel under the core: "c* = argmax Gumbel(logits); delta-tau = clip(wrap(mu_c* + delta_c* - tau_r), +/-60 deg)" and "p' = p_0 + v cos(delta-tau) + (k-hat x v) sin(delta-tau) + k-hat(k-hat . v)(1 - cos(delta-tau))".
Stickers: molecule, lock (zero-init identity), shield (isometry), circular arrow. No mascots, no faces. English labels, readable at double-column width. Caption: "Fig. 1: Overview of ChemFix: closed-loop basin-attractor conformation refinement co-trained with property prediction."
```

## 四、风格退化时的追加强化句

```text
sketchy hand-drawn flowchart, Excalidraw style, diagonal hatching fills, thick black ink outlines, wobbly strokes with corner overshoot, white serif titles on solid banner bars, chunky outlined block arrows, sparse die-cut sticker icons with soft shadows, academic paper figure aesthetic
```

---

## 五、语义溯源表（公式/机制 ↔ 代码）

| 图中元素 | 来源 |
| --- | --- |
| F1 决策公式（±60° 限幅、±30° 幅度、stay 槽） | `src/chemfix/geometry/head.py:275-277, 187-188, 208-213` |
| ST-Gumbel 硬前向/软反向 | `src/chemfix/geometry/head.py:24-42` |
| F2 Rodrigues + BFS 深度序 + 现算转轴 + 等距 | `src/chemfix/geometry/surgery.py:14-72`；`docs/全量几何修正架构.md` §2.2 |
| 环虚拟对角键 | `docs/全量几何修正架构.md` §2.3；`src/chemfix/chem/planes.py` |
| F3 损失（末轮性质 + 退火几何监督 + 0.1×r=0 + clash） | `docs/全量几何修正架构.md` §6.5；`src/chemfix/training/losses.py` |
| 轮间不 detach / 末轮读出 / r=0 校准 | `src/chemfix/models/demol.py:593-657` |
| 推理 argmax（τ=0）、同输入协议 | `src/chemfix/geometry/head.py:34-36`；`docs/全量几何修正架构.md` §7.3 |
| 内坐标注入 / 手性双通道偏置 | `src/chemfix/geometry/ic_features.py`；`src/chemfix/models/demol.py:386-438` |
| 双轨共享手术栈 | `src/chemfix/models/goten.py`；`docs/全量几何修正架构.md` §六 |

## 六、使用建议与已知限制

1. **公式渲染是最大风险点**：扩散/自回归图像模型对长公式（尤其 F2 的叉乘与下标）容易出错。生成后务必逐字核对三条公式；若反复出错，建议改用程序化排版（SVG/Excalidraw 源文件）或"AI 出底图 + 矢量软件贴公式"的两步法。
2. 建议先跑短提示词看构图，再用完整提示词精修；风格退化时追加第四节强化句。
3. 本交付为**提示词**，图像尚未渲染；如需我用 Wan API 实际出图或生成可编辑 SVG/Excalidraw 源文件，另行告知。