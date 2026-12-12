"""Pure-NumPy dihedral geometry, Rodrigues subtree rotation, and basin labeling."""

from __future__ import annotations

import math

import numpy as np

from ..constants import (
    BASIN_CENTERS_DEG,
    BASIN_CENTERS_RAD,
    DEGENERATE_AXIS_ANGLE_DEG,
    PLANE_RING,
    RING_PUCKER_CENTERS_DEG,
    RING_PUCKER_CENTERS_RAD,
)


def wrap_deg(angle_deg: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in degrees to ``[-180, 180)``."""
    if isinstance(angle_deg, np.ndarray):
        return (angle_deg.astype(np.float64) + 180.0) % 360.0 - 180.0
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def wrap_rad(angle_rad: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians to ``(-pi, pi]``."""
    if isinstance(angle_rad, np.ndarray):
        return np.arctan2(np.sin(angle_rad), np.cos(angle_rad))
    return math.atan2(math.sin(float(angle_rad)), math.cos(float(angle_rad)))


def basin_centers_deg(plane_type: int, ring_size: int = 0) -> list[float]:
    """Return basin centers in degrees for ``plane_type`` (1..4)."""
    if plane_type == PLANE_RING:
        if int(ring_size) not in RING_PUCKER_CENTERS_DEG:
            raise KeyError(f"Unsupported ring size {ring_size} for ring puckering plane")
        mag = RING_PUCKER_CENTERS_DEG[int(ring_size)]
        return [mag, -mag]
    if int(plane_type) not in BASIN_CENTERS_DEG:
        raise KeyError(f"Unknown plane_type {plane_type}")
    return list(BASIN_CENTERS_DEG[int(plane_type)])


def basin_centers_rad(plane_type: int, ring_size: int = 0) -> list[float]:
    """Return basin centers in radians for ``plane_type`` (1..4)."""
    if plane_type == PLANE_RING:
        if int(ring_size) not in RING_PUCKER_CENTERS_RAD:
            raise KeyError(f"Unsupported ring size {ring_size} for ring puckering plane")
        mag = RING_PUCKER_CENTERS_RAD[int(ring_size)]
        return [mag, -mag]
    if int(plane_type) not in BASIN_CENTERS_RAD:
        raise KeyError(f"Unknown plane_type {plane_type}")
    return list(BASIN_CENTERS_RAD[int(plane_type)])


def assign_basin_label(tau_deg: float, plane_type: int, ring_size: int = 0) -> tuple[int, float]:
    """Assign 1-based basin class ``1..C`` and signed offset ``delta_rad``.

    Slot 0 is reserved for the 'stay' identity action in ``BasinRefineHead``
    and is never emitted as a supervision target.
    """
    centers = basin_centers_deg(plane_type, ring_size)
    dists = [abs(float(wrap_deg(c - tau_deg))) for c in centers]
    cls0 = int(np.argmin(dists))
    delta_deg = float(wrap_deg(tau_deg - centers[cls0]))
    return cls0 + 1, math.radians(delta_deg)


def compute_dihedral_deg(quad: tuple[int, int, int, int] | np.ndarray, pos: np.ndarray) -> float:
    """Authoritative trainer-convention dihedral angle in degrees for ``(a, f, r, d)``.

    Under this sign convention, rotating ``subtree(r)`` (containing ``d``)
    around unit axis ``normalize(p_r - p_f)`` by ``+theta`` increases ``tau``
    by ``+theta``.
    """
    pts = np.asarray(pos, dtype=np.float64)
    ia, if_, ir, id_ = int(quad[0]), int(quad[1]), int(quad[2]), int(quad[3])
    pa, pf, pr, pd = pts[ia], pts[if_], pts[ir], pts[id_]
    b0 = pa - pf
    b1 = pr - pf
    b2 = pd - pr
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm < 1e-12:
        return 0.0
    b1n = b1 / b1_norm
    v = b0 - float(b0 @ b1n) * b1n
    w = b2 - float(b2 @ b1n) * b1n
    x = float(v @ w)
    y = float(np.cross(b1n, v) @ w)
    return math.degrees(math.atan2(y, x))


def is_axis_degenerate(
    quad: tuple[int, int, int, int] | np.ndarray,
    pos: np.ndarray,
    thresh_deg: float = DEGENERATE_AXIS_ANGLE_DEG,
) -> bool:
    """Return True if either bond angle ``a-f-r`` or ``f-r-d`` is near-collinear."""
    pts = np.asarray(pos, dtype=np.float64)
    pa, pf, pr, pd = (pts[int(i)] for i in quad)
    for p0, p1, p2 in ((pa, pf, pr), (pf, pr, pd)):
        v1 = p0 - p1
        v2 = p2 - p1
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-8 or n2 < 1e-8:
            return True
        cos_ang = float(np.clip((v1 @ v2) / (n1 * n2), -1.0, 1.0))
        ang = math.degrees(math.acos(cos_ang))
        if ang > thresh_deg or ang < (180.0 - thresh_deg):
            return True
    return False


def rodrigues_rotate_numpy(
    pos: np.ndarray,
    pivot: np.ndarray,
    axis: np.ndarray,
    theta_rad: float,
    subtree_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Reference pure-NumPy Rodrigues rotation of ``pos`` around ``(pivot, axis)``."""
    pts = np.asarray(pos, dtype=np.float64)
    piv = np.asarray(pivot, dtype=np.float64)
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / (float(np.linalg.norm(ax)) + 1e-12)
    v = pts - piv
    c = math.cos(float(theta_rad))
    s = math.sin(float(theta_rad))
    rotated = piv + v * c + np.cross(ax, v) * s + np.outer(v @ ax, ax) * (1.0 - c)
    if subtree_mask is None:
        return rotated.astype(pos.dtype, copy=False)
    mask = np.asarray(subtree_mask, dtype=bool)[:, None]
    out = np.where(mask, rotated, pts)
    return out.astype(pos.dtype, copy=False)


def validate_depth_order(
    quads: np.ndarray,
    subs: np.ndarray,
    depths: np.ndarray | None = None,
) -> int:
    """Count SO(3) execution-order violations in a molecule's surgery plan.

    Invariant: if operation ``j``'s rotation axis ``(u_j, v_j)`` lies inside
    operation ``i``'s rotated subtree ``subs[i]``, then ``i`` must execute
    before ``j`` (``i < j``), and when ``depths`` is provided, ``depths[j] > depths[i]``.
    """
    q = quads.shape[0]
    violations = 0
    for i in range(q):
        for j in range(q):
            if i == j:
                continue
            uj, vj = int(quads[j, 1]), int(quads[j, 2])
            if bool(subs[i, uj]) and bool(subs[i, vj]):
                if i > j:
                    violations += 1
                elif depths is not None and not (int(depths[j]) > int(depths[i])):
                    violations += 1
    return violations


def reconstruct_oracle_dft_pos_numpy(
    pos: np.ndarray,
    plan: dict[str, np.ndarray],
) -> np.ndarray:
    """Reconstruct exact DFT-torsion-aligned 3D coordinates via sequential SO(3) surgery.

    For each labeled plane (``quad_basin > 0``) in topological depth order,
    computes ``tau_dft = mu[basin - 1] + delta`` from the current coordinates
    and applies an exact isometric Rodrigues subtree rotation so every active
    plane reaches ``tau_dft`` while preserving all covalent bond lengths and angles.
    """
    curr = np.asarray(pos, dtype=np.float64).copy()
    quads = np.asarray(plan["quad_atoms"], dtype=np.int64).reshape(-1, 4)
    if quads.shape[0] == 0:
        return curr.astype(np.float32)

    subs = np.asarray(plan["quad_sub"], dtype=bool).reshape(quads.shape[0], curr.shape[0])
    qtypes = np.asarray(plan["quad_type"], dtype=np.int64)
    qbasins = np.asarray(plan["quad_basin"], dtype=np.int64)
    qdeltas = np.asarray(plan["quad_delta"], dtype=np.float64)
    qrings = np.asarray(plan["quad_ring"], dtype=np.int64)

    for j in range(quads.shape[0]):
        b_idx = int(qbasins[j])
        if b_idx <= 0:
            continue
        centers = basin_centers_rad(int(qtypes[j]), int(qrings[j]))
        if not (1 <= b_idx <= len(centers)):
            continue
        tau_target_rad = centers[b_idx - 1] + float(qdeltas[j])
        tau_curr_rad = math.radians(compute_dihedral_deg(quads[j], curr))
        dtau_rad = float(wrap_rad(tau_target_rad - tau_curr_rad))
        u, v = int(quads[j, 1]), int(quads[j, 2])
        curr = rodrigues_rotate_numpy(
            curr,
            pivot=curr[u],
            axis=curr[v] - curr[u],
            theta_rad=dtau_rad,
            subtree_mask=subs[j],
        )
    return curr.astype(np.float32)


def sample_basin_conformer_numpy(
    pos: np.ndarray,
    plan: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    jitter_std_deg: float = 8.0,
) -> np.ndarray:
    """Sample a physically valid isometric conformer by drawing calibrated torsion basins."""
    curr = np.asarray(pos, dtype=np.float64).copy()
    quads = np.asarray(plan["quad_atoms"], dtype=np.int64).reshape(-1, 4)
    if quads.shape[0] == 0:
        return curr.astype(np.float32)

    subs = np.asarray(plan["quad_sub"], dtype=bool).reshape(quads.shape[0], curr.shape[0])
    qtypes = np.asarray(plan["quad_type"], dtype=np.int64)
    qrings = np.asarray(plan["quad_ring"], dtype=np.int64)

    for j in range(quads.shape[0]):
        ptype = int(qtypes[j])
        if ptype <= 0:
            continue
        try:
            centers = basin_centers_rad(ptype, int(qrings[j]))
        except KeyError:
            continue
        chosen_center = float(centers[int(rng.integers(0, len(centers)))])
        jitter_rad = math.radians(float(rng.normal(0.0, jitter_std_deg)))
        tau_target_rad = chosen_center + jitter_rad
        tau_curr_rad = math.radians(compute_dihedral_deg(quads[j], curr))
        dtau_rad = float(wrap_rad(tau_target_rad - tau_curr_rad))
        u, v = int(quads[j, 1]), int(quads[j, 2])
        curr = rodrigues_rotate_numpy(
            curr,
            pivot=curr[u],
            axis=curr[v] - curr[u],
            theta_rad=dtau_rad,
            subtree_mask=subs[j],
        )
    return curr.astype(np.float32)
