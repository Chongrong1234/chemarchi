"""Strongly-typed configuration dataclasses, presets, and CLI override parsing."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields, replace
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
)

T = TypeVar("T")


@dataclass
class RefineConfig:
    """Closed-loop conformation refinement head & iteration hyper-parameters."""

    enabled: bool = True
    head_type: str = "basin"            # "basin" | "cont"
    hidden_dim: int = 512
    n_classes: int = MAX_BASIN_CLASSES  # Real basin slots 1..C (slot 0 is 'stay')
    delta_limit_deg: float = 30.0       # Within-basin offset range: tanh * 30 deg
    step_limit_deg: float = 60.0        # Per-round total clip: +-60 deg
    n_rounds: int = 3                   # Closed-loop refinement iterations (0 = baseline)
    detach_inter_rounds: bool = False   # Keep False so property loss backprops through all rounds
    delta_cond: bool = False            # Optional accumulated (sin, cos) history conditioning
    gumbel_tau_start: float = 1.0       # ST-Gumbel initial temperature
    gumbel_tau_end: float = 0.5         # ST-Gumbel final temperature

    def __post_init__(self) -> None:
        if self.head_type not in ("basin", "cont"):
            raise ValueError(f"head_type must be 'basin' or 'cont', got {self.head_type!r}")
        if self.n_classes < 2:
            raise ValueError("n_classes must be >= 2")
        if self.n_rounds < 0:
            raise ValueError("n_rounds must be >= 0")

    @property
    def delta_limit_rad(self) -> float:
        return math.radians(self.delta_limit_deg)

    @property
    def step_limit_rad(self) -> float:
        return math.radians(self.step_limit_deg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RefineConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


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
    """Track B: GotenNet E(3)-equivariant backbone configuration."""

    n_atom_basis: int = 256
    n_interactions: int = 6
    n_rbf: int = 20
    cutoff: float = 5.0
    lmax: int = 2
    num_heads: int = 8
    attn_dropout: float = 0.0
    max_neighbors: int = 32
    n_ic_rbf: int = 16
    n_targets: int = N_TARGETS
    pretrained_ckpt: str | None = None

    def __post_init__(self) -> None:
        if self.n_atom_basis % self.num_heads != 0:
            raise ValueError("n_atom_basis must be divisible by num_heads")
        if self.lmax < 1:
            raise ValueError("lmax must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GotenModelConfig:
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

    track: str = "demol"                # "demol" | "goten"
    lr: float = 3e-4
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    grad_clip: float = 5.0

    total_steps: int = 100_000
    warmup_steps: int = 2_000
    min_lr_ratio: float = 0.0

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

    def __post_init__(self) -> None:
        if self.track not in ("demol", "goten"):
            raise ValueError(f"track must be 'demol' or 'goten', got {self.track!r}")
        if self.amp not in ("none", "bf16", "fp16"):
            raise ValueError(f"amp must be 'none', 'bf16', or 'fp16', got {self.amp!r}")
        self.betas = (float(self.betas[0]), float(self.betas[1]))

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "train": self.train.to_dict(),
            "refine": self.refine.to_dict(),
            "loss": self.loss.to_dict(),
            "demol": self.demol.to_dict(),
            "goten": self.goten.to_dict(),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExperimentConfig:
        # Support both new schema ("demol"/"goten") and legacy ("model") key
        demol_dict = data.get("demol") or data.get("model") or {}
        goten_dict = data.get("goten") or {}
        return cls(
            train=TrainConfig.from_dict(data.get("train", {})),
            refine=RefineConfig.from_dict(data.get("refine", {})),
            loss=LossConfig.from_dict(data.get("loss", {})),
            demol=DeMolModelConfig.from_dict(demol_dict),
            goten=GotenModelConfig.from_dict(goten_dict),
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
    "smoke": dict(n_atom_basis=64, n_interactions=2, num_heads=4, lmax=1, max_neighbors=16),
    "small": dict(n_atom_basis=128, n_interactions=3, num_heads=4, lmax=1, max_neighbors=24),
    "base": dict(n_atom_basis=256, n_interactions=6, num_heads=8, lmax=2, max_neighbors=32),
    "large": dict(n_atom_basis=384, n_interactions=8, num_heads=8, lmax=2, max_neighbors=32),
}


def build_preset_config(track: str = "demol", preset: str = "production") -> ExperimentConfig:
    """Build a complete ExperimentConfig from a named model preset."""
    train = TrainConfig(track=track)
    refine = RefineConfig(hidden_dim=64 if preset == "smoke" else 512)
    loss = LossConfig()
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
        if preset == "smoke":
            refine.hidden_dim = 64
        else:
            refine.hidden_dim = 256
    else:
        raise ValueError(f"Unsupported track {track!r}")
    return ExperimentConfig(train=train, refine=refine, loss=loss, demol=demol, goten=goten)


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
