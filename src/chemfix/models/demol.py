"""Track A: DeMol dual-graph Transformer backbone and R-round closed-loop track."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from ..config import DeMolModelConfig, RefineConfig
from ..constants import N_PLANE_TYPES
from ..geometry.head import (
    BasinRefineHead,
    CartesianRefineHead,
    ContinuousRefineHead,
    active_plane_unit_mask,
)
from ..geometry.ic_features import bond_ic_features, bond_ic_width
from ..geometry.ops import (
    aa_mask_from_pos,
    angle_wrap,
    batch_torsion_cossin,
    pairwise_distance,
    shared_atom_index,
)
from ..geometry.surgery import accumulate_delta_cond, apply_torsion_surgery
from .encoding import (
    AtomStructureEncoding,
    BondStructureEncoding,
    CrossStructureEncoding,
    GaussianBasis,
    gather_atoms,
    masked_pool,
    torsion_cosine,
    torsion_cossin_dual,
)
from .protocol import ClosedLoopOutput


class MaskedMultiHeadAttention(nn.Module):
    """Multi-head attention with additive structural bias and structure-aware pair masking."""

    def __init__(
        self,
        d_query: int,
        d_key: int,
        n_heads: int,
        d_head: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head if d_head is not None else d_query // n_heads
        inner = n_heads * self.d_head
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.q_proj = nn.Linear(d_query, inner, bias=False)
        self.k_proj = nn.Linear(d_key, inner, bias=False)
        self.v_proj = nn.Linear(d_key, inner, bias=False)
        self.o_proj = nn.Linear(inner, d_query)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        bias: torch.Tensor | None,
        key_mask: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, x, _ = query.shape
        y = key_value.shape[1]
        h, dk = self.n_heads, self.d_head
        qh = self.q_proj(query).view(b, x, h, dk).transpose(1, 2)
        kh = self.k_proj(key_value).view(b, y, h, dk).transpose(1, 2)
        vh = self.v_proj(key_value).view(b, y, h, dk).transpose(1, 2)

        logits = torch.matmul(qh, kh.transpose(-1, -2)) * self.scale
        if bias is not None:
            if bias.shape[1] != h:
                bias = bias.expand(b, h, x, y)
            logits = logits + bias

        km = key_mask[:, None, None, :]
        if pair_mask is not None:
            km = km & pair_mask[:, None, :, :]
        logits = logits.masked_fill(~km, torch.finfo(logits.dtype).min)
        attn = torch.softmax(logits, dim=-1)
        attn = torch.where(km.any(dim=-1, keepdim=True), attn, torch.zeros_like(attn))
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, vh).transpose(1, 2).reshape(b, x, h * dk)
        return self.o_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model * mult)
        self.fc2 = nn.Linear(d_model * mult, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class SubLayer(nn.Module):
    """Pre-LN or Post-LN attention + FFN residual sublayer."""

    def __init__(
        self,
        attn: MaskedMultiHeadAttention,
        d_model: int,
        ffn: FeedForward | None,
        dropout_hidden: float,
        pre_ln: bool,
        d_ctx: int | None = None,
    ) -> None:
        super().__init__()
        self.attn = attn
        self.ffn = ffn
        self.pre_ln = pre_ln
        self.ln_attn = nn.LayerNorm(d_model)
        self.drop_attn = nn.Dropout(dropout_hidden)
        self.ctx_norm = nn.LayerNorm(d_ctx) if (pre_ln and d_ctx is not None) else None
        if ffn is not None:
            self.ln_ffn = nn.LayerNorm(d_model)
            self.drop_ffn = nn.Dropout(dropout_hidden)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor | None,
        bias: torch.Tensor | None,
        key_mask: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.pre_ln:
            hq = self.ln_attn(x)
            hc = hq if ctx is None else (self.ctx_norm(ctx) if self.ctx_norm else ctx)
            x = x + self.drop_attn(self.attn(hq, hc, bias, key_mask, pair_mask))
            if self.ffn is not None:
                x = x + self.drop_ffn(self.ffn(self.ln_ffn(x)))
        else:
            x = self.ln_attn(
                x + self.drop_attn(self.attn(x, x if ctx is None else ctx, bias, key_mask, pair_mask))
            )
            if self.ffn is not None:
                x = self.ln_ffn(x + self.drop_ffn(self.ffn(x)))
        return x


class DoubleHelixBlock(nn.Module):
    """Symmetric atom/bond self-attention followed by bidirectional cross-attention."""

    def __init__(self, cfg: DeMolModelConfig) -> None:
        super().__init__()
        h = cfg.n_heads
        da, db = cfg.d_atom // h, cfg.d_bond // h
        ffn_a = FeedForward(cfg.d_atom, cfg.ffn_mult, cfg.dropout_hidden)
        ffn_b = FeedForward(cfg.d_bond, cfg.ffn_mult, cfg.dropout_hidden)
        ffn_ax = FeedForward(cfg.d_atom, cfg.ffn_mult, cfg.dropout_hidden) if cfg.cross_ffn else None
        ffn_bx = FeedForward(cfg.d_bond, cfg.ffn_mult, cfg.dropout_hidden) if cfg.cross_ffn else None

        self.atom_self = SubLayer(
            MaskedMultiHeadAttention(cfg.d_atom, cfg.d_atom, h, da, cfg.dropout_attn),
            cfg.d_atom, ffn_a, cfg.dropout_hidden, cfg.pre_ln,
        )
        self.bond_self = SubLayer(
            MaskedMultiHeadAttention(cfg.d_bond, cfg.d_bond, h, db, cfg.dropout_attn),
            cfg.d_bond, ffn_b, cfg.dropout_hidden, cfg.pre_ln,
        )
        self.atom_cross = SubLayer(
            MaskedMultiHeadAttention(cfg.d_atom, cfg.d_bond, h, da, cfg.dropout_attn),
            cfg.d_atom, ffn_ax, cfg.dropout_hidden, cfg.pre_ln, d_ctx=cfg.d_bond,
        )
        self.bond_cross = SubLayer(
            MaskedMultiHeadAttention(cfg.d_bond, cfg.d_atom, h, db, cfg.dropout_attn),
            cfg.d_bond, ffn_bx, cfg.dropout_hidden, cfg.pre_ln, d_ctx=cfg.d_atom,
        )

    def forward(
        self,
        h_a: torch.Tensor,
        h_b: torch.Tensor,
        phi_a: torch.Tensor,
        phi_b: torch.Tensor,
        bias_ab: torch.Tensor,
        bias_ba: torch.Tensor,
        atom_mask: torch.Tensor,
        bond_mask: torch.Tensor,
        aa_mask: torch.Tensor,
        bb_mask: torch.Tensor,
        ab_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_a1 = self.atom_self(h_a, None, phi_a, atom_mask, aa_mask)
        h_b1 = self.bond_self(h_b, None, phi_b, bond_mask, bb_mask)
        h_a2 = self.atom_cross(h_a1, h_b1, bias_ab, bond_mask, ab_mask)
        h_b2 = self.bond_cross(h_b1, h_a1, bias_ba, atom_mask, ab_mask.transpose(1, 2))
        return h_a2, h_b2


class DeMolTrack(nn.Module):
    """Track A: DeMol dual-graph backbone with embedded closed-loop conformation refinement."""

    track_name: str = "demol"

    def __init__(
        self,
        model_cfg: DeMolModelConfig | None = None,
        refine_cfg: RefineConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = model_cfg or DeMolModelConfig()
        self.refine_cfg = refine_cfg or RefineConfig()
        cfg = self.cfg
        rcfg = self.refine_cfg
        nb = cfg.n_bias_heads
        k = cfg.n_kernels

        # Categorical field embeddings
        self.atom_emb = nn.ModuleList([nn.Embedding(s, cfg.d_atom) for s in cfg.atom_field_sizes])
        self.bond_emb = nn.ModuleList([nn.Embedding(s, cfg.d_bond) for s in cfg.bond_field_sizes])
        for table in [*self.atom_emb, *self.bond_emb]:
            nn.init.normal_(table.weight, std=0.02)
        self.mask_token = nn.Parameter(torch.zeros(cfg.d_atom))
        nn.init.normal_(self.mask_token, std=0.02)
        self.input_drop = nn.Dropout(cfg.dropout_input)

        # Shared Gaussian basis kernels
        self.basis_aa = GaussianBasis(k, cfg.kernel_width, cfg.n_atom_types)
        self.basis_bb = GaussianBasis(k, cfg.kernel_width, cfg.n_bond_types)
        self.basis_tors = GaussianBasis(k, 1.0, cfg.n_bond_types)
        self.basis_ab = GaussianBasis(k, cfg.kernel_width, cfg.n_atom_types, cfg.n_bond_types)
        if cfg.tors_dual_channel:
            self.basis_tors_sin = GaussianBasis(k, 1.0, cfg.n_bond_types)

        # Per-layer structure bias projections
        n_enc = 1 if cfg.share_structure_encoding else cfg.n_layers
        self.atom_enc = nn.ModuleList(
            [AtomStructureEncoding(k, nb, cfg.spd_buckets) for _ in range(n_enc)]
        )
        self.bond_enc = nn.ModuleList(
            [
                BondStructureEncoding(k, nb, cfg.spd_buckets, tors_sin=cfg.tors_dual_channel)
                for _ in range(n_enc)
            ]
        )
        n_cross = 1 if cfg.share_cross_encoding else cfg.n_layers
        self.cross_ab_enc = nn.ModuleList(
            [CrossStructureEncoding(k, nb, cfg.spd_buckets) for _ in range(n_cross)]
        )
        self.cross_ba_enc = nn.ModuleList(
            [CrossStructureEncoding(k, nb, cfg.spd_buckets) for _ in range(n_cross)]
        )

        self.blocks = nn.ModuleList([DoubleHelixBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm_a = nn.LayerNorm(cfg.d_atom)
        self.final_norm_b = nn.LayerNorm(cfg.d_bond)

        if cfg.bond_ic_feats:
            self.bond_ic_proj = nn.Linear(bond_ic_width(cfg.bond_ic_n_rbf), cfg.d_bond)
            nn.init.zeros_(self.bond_ic_proj.weight)
            nn.init.zeros_(self.bond_ic_proj.bias)

        # Four DeMol task heads
        d_read = cfg.d_readout
        self.prop_head = nn.Sequential(
            nn.Linear(d_read, d_read),
            nn.GELU(),
            nn.Dropout(cfg.dropout_hidden),
            nn.Linear(d_read, cfg.n_targets),
        )
        self.mask_head = nn.Linear(cfg.d_atom, cfg.n_atom_types)
        self.coord_head = nn.Linear(cfg.d_atom, 3)
        self.bond_head_rank = cfg.bond_head_rank or max(1, cfg.d_atom // 4)
        self.bond_left = nn.Linear(cfg.d_atom, self.bond_head_rank)
        self.bond_right = nn.Linear(cfg.d_atom, self.bond_head_rank)
        self.bond_bias = nn.Parameter(torch.zeros(1))

        # Embedded refinement head (only constructed when active so R=0 DDP has 0 unused params)
        self.has_refine = bool(rcfg.enabled and rcfg.n_rounds > 0)
        if self.has_refine:
            if rcfg.head_type == "basin":
                self.refine_head: nn.Module = BasinRefineHead(
                    d_endpoint=cfg.d_atom,
                    hidden_dim=rcfg.hidden_dim,
                    n_classes=rcfg.n_classes,
                    n_types=N_PLANE_TYPES,
                    delta_limit_deg=rcfg.delta_limit_deg,
                    step_limit_deg=rcfg.step_limit_deg,
                    forward_mode=rcfg.forward_mode,
                    use_stay_slot=rcfg.use_stay_slot,
                    use_mag_offset=rcfg.use_mag_offset,
                )
            elif rcfg.head_type == "cont":
                self.refine_head = ContinuousRefineHead(
                    d_endpoint=cfg.d_atom,
                    hidden_dim=rcfg.hidden_dim,
                    step_limit_deg=rcfg.step_limit_deg,
                    n_types=N_PLANE_TYPES,
                )
            else:
                self.refine_head = CartesianRefineHead(
                    d_atom=cfg.d_atom,
                    hidden_dim=rcfg.hidden_dim,
                    step_limit_angstrom=rcfg.cartesian_step_limit,
                )
            if cfg.use_bond_repr_in_head and rcfg.head_type != "cartesian":
                self.bond_head_proj = nn.Linear(cfg.d_bond, 4 * cfg.d_atom, bias=False)
                nn.init.zeros_(self.bond_head_proj.weight)
            if rcfg.delta_cond:
                self.delta_cond_proj = nn.Linear(2, cfg.d_atom)
                nn.init.zeros_(self.delta_cond_proj.weight)
                nn.init.zeros_(self.delta_cond_proj.bias)

    @staticmethod
    def _embed_fields(fields: torch.Tensor, tables: nn.ModuleList) -> torch.Tensor:
        out = tables[0](fields[..., 0])
        for idx in range(1, len(tables)):
            out = out + tables[idx](fields[..., idx])
        return out

    @staticmethod
    def _atom_bond_spd(spd: torch.Tensor, bond_idx: torch.Tensor) -> torch.Tensor:
        b, n, _ = spd.shape
        m = bond_idx.shape[1]
        iu = bond_idx[..., 0][:, None, :].expand(b, n, m)
        iv = bond_idx[..., 1][:, None, :].expand(b, n, m)
        return torch.minimum(torch.gather(spd, 2, iu), torch.gather(spd, 2, iv))

    @staticmethod
    def _other_endpoint(bond_idx: torch.Tensor, n_atoms: int) -> torch.Tensor:
        b, m, _ = bond_idx.shape
        ar = torch.arange(n_atoms, device=bond_idx.device)[None, :, None].expand(b, n_atoms, m)
        iu = bond_idx[..., 0][:, None, :].expand(b, n_atoms, m)
        iv = bond_idx[..., 1][:, None, :].expand(b, n_atoms, m)
        return torch.where(iu == ar, iv, iu)

    def forward_single_pass(
        self,
        batch: dict[str, torch.Tensor],
        pos: torch.Tensor,
        aa_mask: torch.Tensor,
        plan: dict[str, torch.Tensor] | None = None,
        *,
        mask_ratio: float = 0.0,
        coord_noise: float = 0.0,
        delta_cond: torch.Tensor | None = None,
        detach_backbone: bool = False,
        run_refine_head: bool = False,
        gumbel_tau: float = 0.0,
        run_aux_heads: bool = False,
    ) -> dict[str, Any]:
        """Run one pass of the dual-graph backbone on ``pos``."""
        cfg = self.cfg
        atom_fields = batch["atom_fields"].long()
        atom_class = batch["atom_class"].long()
        atom_mask = batch["atom_mask"].bool()
        spd = batch["spd"].long()
        bond_fields = batch["bond_fields"].long()
        bond_class = batch["bond_class"].long()
        bond_mask = batch["bond_mask"].bool()
        bond_idx = batch["bond_idx"].long()
        spd_line = batch["spd_line"].long()
        bb_mask = batch["bb_mask"].bool()
        ab_mask = batch["ab_mask"].bool()

        b, n = atom_mask.shape
        m = bond_mask.shape[1]
        if m == 0:
            raise ValueError("DeMolTrack requires at least one bond in the batch.")
        device = pos.device

        if coord_noise > 0.0:
            noise = torch.randn_like(pos) * coord_noise * atom_mask.unsqueeze(-1)
            pos_in = pos + noise
        else:
            noise = torch.zeros_like(pos)
            pos_in = pos

        h_a = self._embed_fields(atom_fields, self.atom_emb)
        h_b = self._embed_fields(bond_fields, self.bond_emb)

        if cfg.bond_ic_feats and plan is not None:
            icb = bond_ic_features(
                pos_in,
                bond_idx,
                bond_mask,
                quads=plan["quads"].long(),
                quad_mask=plan["quad_mask"].bool(),
                n_rbf=cfg.bond_ic_n_rbf,
            )
            h_b = h_b + self.bond_ic_proj(icb.to(h_b.dtype))

        masked_atoms = torch.zeros((b, n), dtype=torch.bool, device=device)
        if mask_ratio > 0.0:
            masked_atoms = (torch.rand(b, n, device=device) < mask_ratio) & atom_mask
            m3 = masked_atoms.unsqueeze(-1).to(h_a.dtype)
            type_emb = self.atom_emb[0](atom_fields[..., 0])
            h_a = h_a - type_emb * m3 + self.mask_token * m3
        elif run_aux_heads:
            # Keep mask_token attached with 0 gradient when mask_ratio==0 under DDP
            h_a = h_a + self.mask_token * 0.0

        h_a = self.input_drop(h_a)
        h_b = self.input_drop(h_b)

        if delta_cond is not None and hasattr(self, "delta_cond_proj"):
            h_a = h_a + self.delta_cond_proj(delta_cond.to(h_a.dtype))

        dist_aa = pairwise_distance(pos_in)
        mid = 0.5 * (
            gather_atoms(pos_in, bond_idx[..., 0]) + gather_atoms(pos_in, bond_idx[..., 1])
        )
        dist_bb = pairwise_distance(mid)
        shared = shared_atom_index(bond_idx)
        if cfg.tors_dual_channel:
            tors_cos, tors_sin = torsion_cossin_dual(pos_in, bond_idx, shared, spd_line)
        else:
            tors_cos, tors_sin = torsion_cosine(pos_in, bond_idx, shared), None
        dist_ab = (mid[:, None, :, :] - pos_in[:, :, None, :]).norm(dim=-1)
        spd_ab = self._atom_bond_spd(spd, bond_idx)

        if cfg.min_pair_dist > 0.0:
            dist_aa = dist_aa.clamp_min(cfg.min_pair_dist)
            dist_bb = dist_bb.clamp_min(cfg.min_pair_dist)
            dist_ab = dist_ab.clamp_min(cfg.min_pair_dist)

        phi_aa = self.basis_aa(dist_aa, atom_class, atom_class)
        phi_bb = self.basis_bb(dist_bb, bond_class, bond_class)
        phi_tors = self.basis_tors((tors_cos + 1.0) * 0.5, bond_class, bond_class)
        phi_tors_sin = (
            self.basis_tors_sin((tors_sin + 1.0) * 0.5, bond_class, bond_class)
            if (cfg.tors_dual_channel and tors_sin is not None)
            else None
        )
        phi_ab = self.basis_ab(dist_ab, atom_class, bond_class)

        bias_ab = self.cross_ab_enc[0](phi_ab, spd_ab.clamp(0, cfg.spd_buckets - 1))
        bias_ba = self.cross_ba_enc[0](
            phi_ab.transpose(1, 2), spd_ab.transpose(1, 2).clamp(0, cfg.spd_buckets - 1)
        )
        other = self._other_endpoint(bond_idx, n) if cfg.use_endpoint_bias else None

        for layer_idx, block in enumerate(self.blocks):
            enc_idx = 0 if cfg.share_structure_encoding else layer_idx
            phi_a = self.atom_enc[enc_idx](phi_aa, spd.clamp(0, cfg.spd_buckets - 1))
            phi_b = self.bond_enc[enc_idx](
                phi_bb, spd_line.clamp(0, cfg.spd_buckets - 1), phi_tors, phi_tors_sin
            )
            b_ab, b_ba = bias_ab, bias_ba
            if not cfg.share_cross_encoding:
                b_ab = self.cross_ab_enc[layer_idx](phi_ab, spd_ab.clamp(0, cfg.spd_buckets - 1))
                b_ba = self.cross_ba_enc[layer_idx](
                    phi_ab.transpose(1, 2),
                    spd_ab.transpose(1, 2).clamp(0, cfg.spd_buckets - 1),
                )
            if other is not None:
                idx = other[:, None, :, :].expand(b, phi_a.shape[1], n, m)
                b_ab = b_ab + torch.gather(phi_a, 3, idx)

            if cfg.gradient_checkpointing and self.training:
                h_a, h_b = torch_checkpoint(
                    block,
                    h_a, h_b, phi_a, phi_b, b_ab, b_ba,
                    atom_mask, bond_mask, aa_mask, bb_mask, ab_mask,
                    use_reentrant=False,
                )
            else:
                h_a, h_b = block(
                    h_a, h_b, phi_a, phi_b, b_ab, b_ba,
                    atom_mask, bond_mask, aa_mask, bb_mask, ab_mask,
                )

        h_a = self.final_norm_a(h_a)
        h_b = self.final_norm_b(h_b)
        if detach_backbone:
            h_a = h_a.detach()
            h_b = h_b.detach()

        out: dict[str, Any] = {"h_a": h_a, "h_b": h_b}

        if run_refine_head and self.has_refine and plan is not None:
            if self.refine_cfg.head_type == "cartesian":
                out["dpos"] = self.refine_head(h_a, atom_mask)
                out["head_info"] = {}
            else:
                quads = plan["quads"].long()
                ptype = plan["quad_type"].long()
                active_qm = active_plane_unit_mask(
                    plan["quad_mask"].bool(), ptype, self.refine_cfg.active_plane_types
                )
                ar = torch.arange(b, device=device).unsqueeze(1)
                hq = torch.cat(
                    [h_a[ar, quads[..., corner].clamp_min(0)] for corner in range(4)], dim=-1
                )
                if hasattr(self, "bond_head_proj"):
                    qu = quads[..., 1].clamp_min(0)
                    qv = quads[..., 2].clamp_min(0)
                    q_key = torch.minimum(qu, qv) * n + torch.maximum(qu, qv)
                    bu = bond_idx[..., 0].clamp_min(0)
                    bv = bond_idx[..., 1].clamp_min(0)
                    b_key = torch.minimum(bu, bv) * n + torch.maximum(bu, bv)
                    match = (
                        (q_key.unsqueeze(-1) == b_key.unsqueeze(1))
                        & bond_mask.unsqueeze(1)
                        & active_qm.unsqueeze(-1)
                    )
                    hb_axis = torch.matmul(match.to(h_b.dtype), h_b)
                    hq = hq + self.bond_head_proj(hb_axis)

                with torch.no_grad():
                    cos_t, sin_t = batch_torsion_cossin(pos_in, quads)
                if self.refine_cfg.head_type == "basin":
                    dtau, head_info = self.refine_head(
                        hq,
                        cos_t,
                        sin_t,
                        ptype,
                        plan.get("quad_ring"),
                        gumbel_tau=gumbel_tau,
                        unit_mask=active_qm,
                    )
                else:
                    dtau, head_info = self.refine_head(
                        hq,
                        cos_t,
                        sin_t,
                        ptype,
                        unit_mask=active_qm,
                    )
                out["dtau"] = dtau
                out["head_info"] = head_info

        if not run_refine_head or run_aux_heads:
            graph_repr = torch.cat(
                [
                    masked_pool(h_a, atom_mask, cfg.pool_modes),
                    masked_pool(h_b, bond_mask, cfg.pool_modes),
                ],
                dim=-1,
            )
            out["prop"] = self.prop_head(graph_repr)

        if run_aux_heads:
            atom_logits = self.mask_head(h_a)
            coord_delta = self.coord_head(h_a)
            coord_pred = pos_in + coord_delta if cfg.coord_target == "delta" else coord_delta
            left = self.bond_left(h_a)
            right = self.bond_right(h_a)
            bond_logits = torch.einsum("bir,bjr->bij", left, right)
            bond_logits = (
                (bond_logits + bond_logits.transpose(1, 2)) / math.sqrt(self.bond_head_rank)
                + self.bond_bias
            )
            out["aux"] = {
                "atom_logits": atom_logits,
                "masked_atoms": masked_atoms,
                "coord_pred": coord_pred,
                "coord_target": pos,
                "coord_noise": noise,
                "bond_logits": bond_logits,
                "atom_mask": atom_mask,
                "aa_mask": aa_mask,
            }
        return out

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        plan: dict[str, torch.Tensor],
        *,
        n_rounds: int | None = None,
        gumbel_tau: float = 0.0,
        final_mask_ratio: float = 0.0,
        final_coord_noise: float = 0.0,
        compute_r0: bool = False,
        r0_detach_backbone: bool = True,
    ) -> ClosedLoopOutput:
        """Execute R closed-loop geometry refinement rounds + final readout."""
        rcfg = self.refine_cfg
        rounds = rcfg.n_rounds if n_rounds is None else n_rounds
        if not self.has_refine:
            rounds = 0

        atom_mask = batch["atom_mask"].bool()
        bond_gt = batch["bond_gt"].bool()
        pos0 = batch["pos"].float()
        pos = pos0

        r0_prop: torch.Tensor | None = None
        if compute_r0:
            aa0 = aa_mask_from_pos(pos0, bond_gt, atom_mask)
            out0 = self.forward_single_pass(
                batch,
                pos0,
                aa0,
                plan=plan,
                detach_backbone=r0_detach_backbone,
                run_refine_head=False,
                run_aux_heads=False,
            )
            r0_prop = out0["prop"]

        cond: torch.Tensor | None = None
        pos_rounds: list[torch.Tensor] = []
        dtau_rounds: list[torch.Tensor] = []
        head_rounds: list[dict[str, torch.Tensor]] = []

        for r in range(rounds):
            aa = aa_mask_from_pos(pos, bond_gt, atom_mask)
            step_out = self.forward_single_pass(
                batch,
                pos,
                aa,
                plan=plan,
                delta_cond=cond,
                run_refine_head=True,
                gumbel_tau=gumbel_tau,
                run_aux_heads=False,
            )
            if rcfg.head_type == "cartesian":
                pos_prev = pos
                pos = pos + step_out["dpos"].float()
                with torch.no_grad():
                    c0, s0 = batch_torsion_cossin(pos_prev, plan["quads"].long())
                    c1, s1 = batch_torsion_cossin(pos, plan["quads"].long())
                    dtau = angle_wrap(torch.atan2(s1, c1) - torch.atan2(s0, c0))
                    dtau = dtau * plan["quad_mask"].bool().to(dtau.dtype)
            else:
                dtau = step_out["dtau"].float()
                pos = apply_torsion_surgery(
                    pos, plan, dtau, atom_mask, order_mode=rcfg.surgery_order
                )
            pos_rounds.append(pos)
            dtau_rounds.append(dtau)
            head_rounds.append(step_out["head_info"])
            if rcfg.delta_cond:
                cond = accumulate_delta_cond(
                    dtau, plan["quads"], plan["quad_mask"], pos.shape[1], cond
                )
            if rcfg.detach_inter_rounds and r < rounds - 1:
                pos = pos.detach()

        pos_for_readout = pos.detach() if (rcfg.detach_final_pos and rounds > 0) else pos
        aa_final = aa_mask_from_pos(pos_for_readout, bond_gt, atom_mask)
        final_out = self.forward_single_pass(
            batch,
            pos_for_readout,
            aa_final,
            plan=plan,
            mask_ratio=final_mask_ratio,
            coord_noise=final_coord_noise,
            delta_cond=cond,
            run_refine_head=False,
            run_aux_heads=True,
        )
        return ClosedLoopOutput(
            prop=final_out["prop"],
            pos_final=pos,
            pos_rounds=pos_rounds,
            dtau_rounds=dtau_rounds,
            head_rounds=head_rounds,
            r0_prop=r0_prop,
            aux=final_out["aux"],
        )

    def load_pretrained_backbone(self, path: str) -> tuple[list[str], list[str]]:
        """Warm-start backbone weights while validating only refinement/IC keys are missing."""
        payload = torch.load(path, map_location="cpu")
        weights = payload.get("model", payload) if isinstance(payload, dict) else payload
        missing, unexpected = self.load_state_dict(weights, strict=False)
        allowed_prefixes = (
            "refine_head.",
            "bond_head_proj.",
            "delta_cond_proj.",
            "bond_ic_proj.",
            "basis_tors_sin.",
        )
        bad_missing = [k for k in missing if not k.startswith(allowed_prefixes)]
        if bad_missing:
            raise ValueError(f"Checkpoint missing unexpected backbone keys: {bad_missing[:5]}")
        if unexpected:
            raise ValueError(f"Checkpoint has unexpected extra keys: {unexpected[:5]}")
        return list(missing), list(unexpected)
