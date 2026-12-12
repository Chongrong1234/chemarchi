"""Strongly-typed configuration dataclasses, presets, and CLI override parsing."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, TypeVar

from .constants import (
    ATOM_FIELD_SIZES,
    BOND_FIELD_SIZES,
    BOND_THRESHOLD_ALPHA,
    GAP_TARGET_INDEX,
    MAX_BASIN_CLASSES,
    N_ATOM_CLASSES,
    N_BOND_CLASSES,
    N_TARGETS,
    PLANE_TYPE_IDS,
)

T = TypeVar("T")

ALL_EXTERNAL_BASELINE_TRACKS: tuple[str, ...] = (
    "gin_vn",
    "schnet",
    "dimenetpp",
    "spherenet",
    "comenet",
    "painn",
    "et",
    "leftnet",
    "tensornet",
    "visnet",
)
FRAMEWORK_TRACK_ALIASES: dict[str, str] = {
    "chemfix_gnn": "goten",
    "gnn": "goten",
    "chemfix_transformer": "demol",
    "chemfix_tf": "demol",
    "transformer": "demol",
}
ALL_TRAINABLE_TRACKS: tuple[str, ...] = (
    "chemfix_gnn",
    "chemfix_transformer",
    "demol",
    "goten",
    *ALL_EXTERNAL_BASELINE_TRACKS,
)


def normalize_track_name(track: str) -> str:
    """Resolve framework aliases (``chemfix_gnn``, ``chemfix_transformer``) to canonical engine tracks."""
    t = str(track).strip().lower()
    return FRAMEWORK_TRACK_ALIASES.get(t, t)


@dataclass
class RefineConfig:
    """Closed-loop conformation refinement head & iteration hyper-parameters."""

    enabled: bool = True
    head_type: str = "basin"            # "basin" | "cont" | "cartesian"
    hidden_dim: int = 512
    n_classes: int = MAX_BASIN_CLASSES  # Real basin slots 1..C (slot 0 is 'stay')
    delta_limit_deg: float = 30.0       # Within-basin offset range: tanh * 30 deg
    step_limit_deg: float = 60.0        # Per-round total clip: +-60 deg
    cartesian_step_limit: float = 0.5   # Per-round Angstrom shift cap when head_type=='cartesian'
    n_rounds: int = 3                   # Closed-loop refinement iterations (0 = baseline)
    detach_inter_rounds: bool = False   # Keep False so property loss backprops through all rounds
    detach_final_pos: bool = False      # True = two-stage open-loop (0 property grad into refine_head)
    delta_cond: bool = False            # Optional accumulated (sin, cos) history conditioning
    forward_mode: str = "st_gumbel"     # "st_gumbel" | "soft_expectation" | "lock_nearest_basin"
    use_stay_slot: bool = True          # Ablation: allow slot-0 'stay' identity gate
    use_mag_offset: bool = True         # Ablation: enable within-basin continuous offset delta_c
    active_plane_types: tuple[int, ...] = PLANE_TYPE_IDS  # Progressive coverage: e.g. (1,) or (1,2,3)
    surgery_order: str = "topo"         # "topo" (BFS root->leaf) | "reverse" (leaf->root) | "frozen_axis"
    gumbel_tau_start: float = 1.0       # ST-Gumbel initial temperature
    gumbel_tau_end: float = 0.5         # ST-Gumbel final temperature

    def __post_init__(self) -> None:
        if self.head_type not in ("basin", "cont", "cartesian"):
            raise ValueError(
                f"head_type must be 'basin', 'cont', or 'cartesian', got {self.head_type!r}"
            )
        if self.forward_mode not in ("st_gumbel", "soft_expectation", "lock_nearest_basin"):
            raise ValueError(
                "forward_mode must be 'st_gumbel', 'soft_expectation', or 'lock_nearest_basin', "
                f"got {self.forward_mode!r}"
            )
        if self.surgery_order not in ("topo", "reverse", "frozen_axis"):
            raise ValueError(
                "surgery_order must be 'topo', 'reverse', or 'frozen_axis', "
                f"got {self.surgery_order!r}"
            )
        if self.n_classes < 2:
            raise ValueError("n_classes must be >= 2")
        if self.n_rounds < 0:
            raise ValueError("n_rounds must be >= 0")
        self.active_plane_types = tuple(int(t) for t in self.active_plane_types)
        if not self.active_plane_types or any(t not in PLANE_TYPE_IDS for t in self.active_plane_types):
            raise ValueError(
                f"active_plane_types must be a non-empty subset of {PLANE_TYPE_IDS}, "
                f"got {self.active_plane_types!r}"
            )

    @property
    def delta_limit_rad(self) -> float:
        return math.radians(self.delta_limit_deg)

    @property
    def step_limit_rad(self) -> float:
        return math.radians(self.step_limit_deg)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["active_plane_types"] = list(self.active_plane_types)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RefineConfig:
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        if "active_plane_types" in kwargs:
            kwargs["active_plane_types"] = tuple(kwargs["active_plane_types"])
        return cls(**kwargs)


@dataclass
class DeMolModelConfig:
    """Track A: DeMol dual-graph (atom + bond line-graph) Transformer configuration."""

    n_layers: int = 12
    d_atom: int = 768
    d_bond: int = 768
    n_heads: int = 8
    n_kernels: int = 128
    kernel_width: float = 10.0
    ffn_mult: int = 4

    dropout_input: float = 0.0
    dropout_attn: float = 0.1
    dropout_hidden: float = 0.0
    pre_ln: bool = True

    spd_buckets: int = 17
    n_atom_types: int = N_ATOM_CLASSES
    n_bond_types: int = N_BOND_CLASSES
    atom_field_sizes: tuple[int, ...] = ATOM_FIELD_SIZES
    bond_field_sizes: tuple[int, ...] = BOND_FIELD_SIZES
    n_targets: int = N_TARGETS

    per_head_bias: bool = True
    share_structure_encoding: bool = False
    share_cross_encoding: bool = True
    use_endpoint_bias: bool = True
    gradient_checkpointing: bool = False

    pool_modes: tuple[str, ...] = ("mean", "sum")
    cross_ffn: bool = True
    bond_head_rank: int = 0
    coord_target: str = "delta"         # "delta" | "noise"
    bond_threshold_alpha: float = BOND_THRESHOLD_ALPHA

    # Geometry & internal-coordinate enhancements
    min_pair_dist: float = 0.8          # Pairwise distance clamp (Angstrom, 0 = off)
    tors_dual_channel: bool = True      # Chiral-aware (cos, sin) torsion bias for SPD==2
    bond_ic_feats: bool = True          # Explicit internal-coordinate bond feature injection
    bond_ic_n_rbf: int = 16
    use_bond_repr_in_head: bool = True  # Fuse central bond-node representation h_b into refine_head

    def __post_init__(self) -> None:
        if self.d_atom % self.n_heads != 0 or self.d_bond % self.n_heads != 0:
            raise ValueError("d_atom and d_bond must be divisible by n_heads")
        if self.coord_target not in ("delta", "noise"):
            raise ValueError("coord_target must be 'delta' or 'noise'")
        for mode in self.pool_modes:
            if mode not in ("mean", "sum"):
                raise ValueError(f"Unsupported pool mode: {mode!r}")

    @property
    def n_bias_heads(self) -> int:
        return self.n_heads if self.per_head_bias else 1

    @property
    def d_readout(self) -> int:
        return (self.d_atom + self.d_bond) * len(self.pool_modes)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["atom_field_sizes"] = list(self.atom_field_sizes)
        out["bond_field_sizes"] = list(self.bond_field_sizes)
        out["pool_modes"] = list(self.pool_modes)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DeMolModelConfig:
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        for key in ("atom_field_sizes", "bond_field_sizes", "pool_modes"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


@dataclass
class GotenModelConfig:
    """Track B: GotenNet E(3)-equivariant backbone & Atomwise output configuration.

    Defaults align with upstream ``vendor/gotennet/gotennet/configs/model/gotennet.yaml``
    and ``configs/experiment/qm9.yaml`` (``radial_basis='expnorm'``, ``sep_htr=True``,
    ``sep_dir=True``, ``sep_tensor=True``, ``scale_edge=False``, ``readout_mode='atomwise'``).
    """

    n_atom_basis: int = 256
    n_interactions: int = 6
    radial_basis: str = "expnorm"       # "expnorm" | "BesselBasis" | "GaussianRBF"
    n_rbf: int = 64
    cutoff: float = 5.0
    lmax: int = 2
    num_heads: int = 8
    attn_dropout: float = 0.0
    edge_updates: bool = True
    scale_edge: bool = False
    aggr: str = "add"
    sep_htr: bool = True
    sep_dir: bool = True
    sep_tensor: bool = True
    layernorm: str = ""
    steerable_norm: str = ""
    edge_ln: str = ""
    max_neighbors: int = 32
    n_ic_rbf: int = 16
    use_atom_ic_feats: bool = True      # Explicit atom-level internal-coordinate feature injection
    use_equivariant_readout: bool = True  # Steerable spherical tensor X norm compression in readout/head
    readout_mode: str = "atomwise"      # "atomwise" | "graph_mlp" | "dipole" | "electronic_spatial_extent"
    atomwise_reduce: str = "sum"        # "sum" (official Atomwise default) | "mean"
    output_hidden_dim: int = 256
    n_targets: int = N_TARGETS
    pretrained_ckpt: str | None = None

    def __post_init__(self) -> None:
        if self.n_atom_basis % self.num_heads != 0:
            raise ValueError("n_atom_basis must be divisible by num_heads")
        if self.lmax < 1:
            raise ValueError("lmax must be >= 1")
        if self.readout_mode not in (
            "atomwise",
            "graph_mlp",
            "dipole",
            "electronic_spatial_extent",
        ):
            raise ValueError(
                "readout_mode must be 'atomwise', 'graph_mlp', 'dipole', or "
                f"'electronic_spatial_extent', got {self.readout_mode!r}"
            )
        if self.atomwise_reduce not in ("sum", "mean"):
            raise ValueError(f"atomwise_reduce must be 'sum' or 'mean', got {self.atomwise_reduce!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GotenModelConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class BaselineModelConfig:
    """External SOTA 3D equivariant baseline configuration (ViSNet / TensorNet, R=0 RDKit-only)."""

    hidden_channels: int = 256
    num_layers: int = 6
    num_heads: int = 8
    num_rbf: int = 32
    trainable_rbf: bool = False
    activation: str = "silu"
    attn_activation: str = "silu"
    cutoff: float = 5.0
    lmax: int = 2
    max_z: int = 100
    max_neighbors: int = 32
    equivariance_group: str = "O(3)"    # TensorNet: "O(3)" or "SO(3)"
    reduce_op: str = "sum"              # "sum" | "mean"
    readout_mode: str = "atomwise"      # "atomwise" | "dipole"
    dropout: float = 0.0
    n_targets: int = N_TARGETS

    def __post_init__(self) -> None:
        if self.hidden_channels % self.num_heads != 0:
            raise ValueError("hidden_channels must be divisible by num_heads")
        if self.lmax < 1:
            raise ValueError("lmax must be >= 1")
        if self.reduce_op not in ("sum", "mean"):
            raise ValueError(f"reduce_op must be 'sum' or 'mean', got {self.reduce_op!r}")
        if self.readout_mode not in ("atomwise", "dipole"):
            raise ValueError(
                f"readout_mode must be 'atomwise' or 'dipole', got {self.readout_mode!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BaselineModelConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class LossConfig:
    """Multi-task objective, geometry supervision, clash hinge, and r=0 calibration."""

    w_prop: float = 1.0
    w_mask: float = 1.0
    w_coord: float = 1.0
    w_bond: float = 1.0
    prop_mode: str = "mae"              # "mae" | "mse"
    target_indices: tuple[int, ...] = (GAP_TARGET_INDEX,)
    target_weights: tuple[float, ...] | None = None
    bond_pos_weight: float = 0.0
    coord_mode: str = "delta"

    # Closed-loop geometry supervision & regularization
    geom_w_start: float = 1.0
    geom_w_end: float = 0.2
    w_clash: float = 0.05
    clash_dmin: float = 2.0
    r0_calib_w: float = 0.1
    r0_detach_backbone: bool = True

    def __post_init__(self) -> None:
        if self.prop_mode not in ("mae", "mse"):
            raise ValueError("prop_mode must be 'mae' or 'mse'")
        self.target_indices = tuple(int(i) for i in self.target_indices)
        if self.target_weights is None:
            self.target_weights = tuple(1.0 for _ in self.target_indices)
        else:
            self.target_weights = tuple(float(w) for w in self.target_weights)
        if len(self.target_weights) != len(self.target_indices):
            raise ValueError("target_weights and target_indices must have equal length")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["target_indices"] = list(self.target_indices)
        out["target_weights"] = list(self.target_weights or ())
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LossConfig:
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        if "target_indices" in kwargs:
            kwargs["target_indices"] = tuple(kwargs["target_indices"])
        if "target_weights" in kwargs and kwargs["target_weights"] is not None:
            kwargs["target_weights"] = tuple(kwargs["target_weights"])
        return cls(**kwargs)


@dataclass
class TrainConfig:
    """Optimizer, schedule, distributed execution, and checkpointing options."""

    track: str = "demol"                # "demol" | "goten" | "visnet" | "tensornet"
    lr: float = 3e-4
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    grad_clip: float = 5.0

    total_steps: int = 100_000
    warmup_steps: int = 2_000
    min_lr_ratio: float = 0.0
    lr_schedule: str = "linear"         # "linear" (DeMol) | "cosine" | "plateau" (GotenNet)
    min_lr: float = 1e-7
    plateau_factor: float = 0.8
    plateau_patience: int = 15
    standardize_targets: bool = True    # False matches GotenNet qm9.yaml (standardize: false)

    batch_size: int = 32
    accum_steps: int = 1
    num_workers: int = 4

    mask_ratio: float = 0.15
    coord_noise: float = 0.1

    ema_decay: float = 0.999
    amp: str = "bf16"                   # "none" | "bf16" | "fp16"
    early_stop_patience: int = 0
    seed: int = 42
    out_dir: str = "outputs/run"
    log_every: int = 100
    eval_every: int = 1_000
    save_every: int = 5_000

    # Data split variant, external official splits, input geometry & scaling subset controls
    split_variant: str = "default"      # "default" | "random" | "scaffold" | "internal_val"
    val_cache: str | None = None        # Optional external official validation cache (e.g. PCQ 73,545 valid)
    val_plans: str | None = None
    test_cache: str | None = None       # Optional external official test cache (e.g. PCQ 37,742 test-dev)
    test_plans: str | None = None
    input_geom: str = "rdkit"           # "rdkit" | "dft" (training split 3D input geometry)
    eval_input_geom: str | None = None  # "rdkit" | "dft" | None (None defaults to input_geom; set "rdkit" for DFT-train -> RDKit-eval)
    decontaminated_eval_only: bool = False  # Filter val/test by decontaminated_mask.npy (PCQ->M3D/QM9)
    train_subset_size: int = 0          # >0 subsamples train split while locking val/test
    train_subset_seed: int = 42

    # Optional parameter-efficient LoRA fine-tuning
    lora_rank: int = 0                  # >0 enables LoRA adapters and freezes base linear layers
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_train_embeddings: bool = True

    def __post_init__(self) -> None:
        self.track = normalize_track_name(self.track)
        if self.track not in ALL_TRAINABLE_TRACKS:
            raise ValueError(
                f"track must be one of {ALL_TRAINABLE_TRACKS}, got {self.track!r}"
            )
        if self.amp not in ("none", "bf16", "fp16"):
            raise ValueError(f"amp must be 'none', 'bf16', or 'fp16', got {self.amp!r}")
        if self.lr_schedule not in ("linear", "cosine", "plateau"):
            raise ValueError(
                f"lr_schedule must be 'linear', 'cosine', or 'plateau', got {self.lr_schedule!r}"
            )
        if self.input_geom not in ("rdkit", "dft"):
            raise ValueError(f"input_geom must be 'rdkit' or 'dft', got {self.input_geom!r}")
        if self.eval_input_geom is not None and self.eval_input_geom not in ("rdkit", "dft"):
            raise ValueError(
                f"eval_input_geom must be None, 'rdkit', or 'dft', got {self.eval_input_geom!r}"
            )
        if self.lora_rank < 0:
            raise ValueError(f"lora_rank must be >= 0, got {self.lora_rank}")
        self.betas = (float(self.betas[0]), float(self.betas[1]))

    @property
    def effective_eval_input_geom(self) -> str:
        return self.eval_input_geom if self.eval_input_geom is not None else self.input_geom

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["betas"] = list(self.betas)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        if "betas" in kwargs:
            kwargs["betas"] = tuple(kwargs["betas"])
        return cls(**kwargs)


@dataclass
class ExperimentConfig:
    """Top-level reproducible experiment bundle."""

    train: TrainConfig
    refine: RefineConfig
    loss: LossConfig
    demol: DeMolModelConfig
    goten: GotenModelConfig
    baseline: BaselineModelConfig = field(default_factory=BaselineModelConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "train": self.train.to_dict(),
            "refine": self.refine.to_dict(),
            "loss": self.loss.to_dict(),
            "demol": self.demol.to_dict(),
            "goten": self.goten.to_dict(),
            "baseline": self.baseline.to_dict(),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExperimentConfig:
        # Support both new schema ("demol"/"goten"/"baseline") and legacy ("model") key
        demol_dict = data.get("demol") or data.get("model") or {}
        goten_dict = data.get("goten") or {}
        baseline_dict = data.get("baseline") or {}
        return cls(
            train=TrainConfig.from_dict(data.get("train", {})),
            refine=RefineConfig.from_dict(data.get("refine", {})),
            loss=LossConfig.from_dict(data.get("loss", {})),
            demol=DeMolModelConfig.from_dict(demol_dict),
            goten=GotenModelConfig.from_dict(goten_dict),
            baseline=BaselineModelConfig.from_dict(baseline_dict),
        )

    @classmethod
    def load(cls, path_or_dir: str) -> ExperimentConfig:
        path = (
            os.path.join(path_or_dir, "config.json")
            if os.path.isdir(path_or_dir)
            else path_or_dir
        )
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


# ---------------------------------------------------------------------------
# Named presets & key=value override utilities
# ---------------------------------------------------------------------------
DEMOL_PRESETS: dict[str, dict[str, Any]] = {
    "smoke": dict(
        n_layers=2, d_atom=64, d_bond=64, n_heads=4, n_kernels=16, ffn_mult=1,
        share_structure_encoding=True, dropout_attn=0.0, bond_head_rank=16,
    ),
    "small": dict(
        n_layers=4, d_atom=128, d_bond=128, n_heads=8, n_kernels=32, ffn_mult=2,
    ),
    "base": dict(
        n_layers=8, d_atom=384, d_bond=384, n_heads=8, n_kernels=64, ffn_mult=4,
    ),
    "paper": dict(
        n_layers=12, d_atom=768, d_bond=768, n_heads=8, n_kernels=128, ffn_mult=1,
    ),
    "production": dict(
        n_layers=12, d_atom=768, d_bond=768, n_heads=8, n_kernels=128, ffn_mult=4,
    ),
}

GOTEN_PRESETS: dict[str, dict[str, Any]] = {
    "smoke": dict(
        n_atom_basis=64, n_interactions=2, n_rbf=16, num_heads=4, lmax=1, max_neighbors=16,
        output_hidden_dim=64,
    ),
    "small": dict(
        n_atom_basis=256, n_interactions=4, n_rbf=64, num_heads=8, lmax=2, max_neighbors=32,
        output_hidden_dim=256,
    ),
    "base": dict(
        n_atom_basis=256, n_interactions=6, n_rbf=64, num_heads=8, lmax=2, max_neighbors=32,
        output_hidden_dim=256,
    ),
    "large": dict(
        n_atom_basis=384, n_interactions=8, n_rbf=64, num_heads=8, lmax=2, max_neighbors=32,
        output_hidden_dim=384,
    ),
}

BASELINE_PRESETS: dict[str, dict[str, Any]] = {
    "smoke": dict(
        hidden_channels=64, num_layers=2, num_heads=4, num_rbf=16, lmax=1, max_neighbors=16,
    ),
    "small": dict(
        hidden_channels=128, num_layers=4, num_heads=8, num_rbf=32, lmax=2, max_neighbors=32,
    ),
    "base": dict(
        hidden_channels=256, num_layers=6, num_heads=8, num_rbf=32, lmax=2, max_neighbors=32,
    ),
    "large": dict(
        hidden_channels=384, num_layers=8, num_heads=8, num_rbf=64, lmax=2, max_neighbors=32,
    ),
}


def build_preset_config(track: str = "demol", preset: str = "production") -> ExperimentConfig:
    """Build a complete ExperimentConfig from a named model preset."""
    track = normalize_track_name(track)
    train = TrainConfig(track=track)
    refine = RefineConfig(hidden_dim=64 if preset == "smoke" else 512)
    loss = LossConfig()
    baseline = BaselineModelConfig()
    if track == "demol":
        if preset not in DEMOL_PRESETS:
            raise KeyError(f"Unknown DeMol preset {preset!r}; choose from {sorted(DEMOL_PRESETS)}")
        demol = DeMolModelConfig.from_dict(DEMOL_PRESETS[preset])
        goten = GotenModelConfig()
    elif track == "goten":
        if preset not in GOTEN_PRESETS:
            raise KeyError(f"Unknown Goten preset {preset!r}; choose from {sorted(GOTEN_PRESETS)}")
        demol = DeMolModelConfig()
        goten = GotenModelConfig.from_dict(GOTEN_PRESETS[preset])
        refine.hidden_dim = 64 if preset == "smoke" else 256
    elif track in ALL_EXTERNAL_BASELINE_TRACKS:
        if preset not in BASELINE_PRESETS:
            raise KeyError(
                f"Unknown {track} preset {preset!r}; choose from {sorted(BASELINE_PRESETS)}"
            )
        demol = DeMolModelConfig()
        goten = GotenModelConfig()
        baseline = BaselineModelConfig.from_dict(BASELINE_PRESETS[preset])
        if track == "gin_vn":
            baseline.reduce_op = "mean"
        refine.enabled = False
        refine.n_rounds = 0
        loss.w_mask = 0.0
        loss.w_coord = 0.0
        loss.w_bond = 0.0
        loss.geom_w_start = 0.0
        loss.geom_w_end = 0.0
        loss.w_clash = 0.0
        loss.r0_calib_w = 0.0
    else:
        raise ValueError(f"Unsupported track {track!r}")
    return ExperimentConfig(
        train=train, refine=refine, loss=loss, demol=demol, goten=goten, baseline=baseline
    )


def parse_kv_pairs(items: Iterable[str] | None) -> dict[str, str]:
    """Parse ``['lr=1e-4', 'batch_size=32']`` into ``{'lr': '1e-4', ...}``."""
    out: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE override, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in override {item!r}")
        out[key] = value.strip()
    return out


def apply_overrides(obj: T, overrides: Mapping[str, str]) -> T:
    """Apply string ``key=value`` overrides to a config dataclass with type coercion."""
    if not overrides:
        return obj
    field_map = {f.name: f for f in fields(obj)}  # type: ignore[arg-type]
    parsed: dict[str, Any] = {}
    for key, raw in overrides.items():
        if key not in field_map:
            raise KeyError(f"{type(obj).__name__} has no field {key!r}")
        parsed[key] = _cast_value(raw, str(field_map[key].type))
    if isinstance(obj, LossConfig) and "target_indices" in parsed and "target_weights" not in parsed:
        parsed["target_weights"] = None
    if hasattr(obj, "to_dict") and hasattr(type(obj), "from_dict"):
        return type(obj).from_dict({**obj.to_dict(), **parsed})  # type: ignore[attr-defined]
    return replace(obj, **parsed)  # type: ignore[type-var]


def _cast_value(raw: str, type_hint: str) -> Any:
    low = type_hint.lower().strip()
    if "none" in low and raw.strip().lower() in ("none", "null"):
        return None
    if low.startswith("bool"):
        val = raw.strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
        if val in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Cannot parse boolean from {raw!r}")
    if low.startswith("int"):
        return int(raw)
    if low.startswith("float"):
        return float(raw)
    if low.startswith("tuple") or low.startswith("list"):
        inner = "str" if "str" in low else ("float" if "float" in low else "int")
        return tuple(_cast_value(v.strip(), inner) for v in raw.split(",") if v.strip())
    return raw
