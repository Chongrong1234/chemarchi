"""Pure-NumPy (+ optional RDKit) inference surgery plan builder for unlabeled 3D conformers.

Enables direct evaluation on SMILES-only official benchmark splits (such as the
73,545-molecule OGB-LSC PCQM4Mv2 ``valid`` and 37,742-molecule ``test-dev`` sets)
without requiring pre-computed DFT ``pairs`` archives.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from ..constants import (
    HYBRID_SP2,
    PLANE_CONJ,
    PLANE_RING,
    PLANE_SP2SP3,
    PLANE_SPSP,
    RING_PUCKER_CENTERS_DEG,
)
from .dihedral import is_axis_degenerate, validate_depth_order
from .graph import component_without_edge, find_simple_rings


def _component_with_blocked_nodes(
    adj_list: list[list[int]],
    start: int,
    blocked_nodes: set[int],
) -> set[int]:
    """Connected component of ``start`` when ``blocked_nodes`` act as cut vertices."""
    seen = {start}
    dq = deque([start])
    while dq:
        curr = dq.popleft()
        for nxt in adj_list[curr]:
            if nxt in seen or nxt in blocked_nodes:
                continue
            seen.add(nxt)
            dq.append(nxt)
    return seen


def build_inference_plan(
    z: list[int] | np.ndarray,
    pos: list[list[float]] | np.ndarray,
    bonds: list[list[int]] | np.ndarray,
    *,
    atom_hybrid: np.ndarray | None = None,
    mol: Any | None = None,
) -> dict[str, np.ndarray]:
    """Construct an SO(3) depth-ordered unlabeled surgery plan directly from ``(z, pos, bonds)``.

    Enumerates all 4 soft heavy-atom plane classes:
      - Type 1 (``conj``): acyclic single bond between two sp2/unsaturated heavy centers
      - Type 2 (``spsp``): acyclic single bond between two sp3/saturated heavy centers
      - Type 3 (``sp2sp3``): acyclic single bond between one sp2 and one sp3 heavy center
      - Type 4 (``ring``): saturated 4..7-membered ring flap around virtual diagonal axis

    All operations are oriented so the smaller subtree is rotated (``+dtau => +tau``)
    and topologically sorted so ``validate_depth_order == 0`` holds strictly.
    """
    z_arr = np.asarray(z, dtype=np.int64)
    pos_arr = np.asarray(pos, dtype=np.float64)
    n = int(z_arr.shape[0])
    empty = {
        "quad_atoms": np.zeros((0, 4), dtype=np.int32),
        "quad_sub": np.zeros((0, n), dtype=bool),
        "quad_type": np.zeros(0, dtype=np.int8),
        "quad_basin": np.zeros(0, dtype=np.int8),
        "quad_delta": np.zeros(0, dtype=np.float32),
        "quad_ring": np.zeros(0, dtype=np.int8),
        "quad_depth": np.zeros(0, dtype=np.int16),
    }
    if n < 4 or len(bonds) == 0:
        return empty

    adj: list[list[int]] = [[] for _ in range(n)]
    heavy_neighbors: list[list[int]] = [[] for _ in range(n)]
    unsat = np.zeros(n, dtype=bool)
    arom_atom = np.zeros(n, dtype=bool)
    edge_orders: dict[tuple[int, int], int] = {}

    for b in bonds:
        u, v = int(b[0]), int(b[1])
        order = int(b[2]) if len(b) > 2 else 1
        key = (min(u, v), max(u, v))
        edge_orders[key] = order
        adj[u].append(v)
        adj[v].append(u)
        if z_arr[u] > 1 and z_arr[v] > 1:
            heavy_neighbors[u].append(v)
            heavy_neighbors[v].append(u)
        if order in (2, 3, 4):
            unsat[u] = True
            unsat[v] = True
        if order == 4:
            arom_atom[u] = True
            arom_atom[v] = True

    if atom_hybrid is not None and len(atom_hybrid) == n:
        is_sp2 = (np.asarray(atom_hybrid, dtype=np.int64) == HYBRID_SP2) | unsat
    elif mol is not None:
        is_sp2 = np.array(
            [str(a.GetHybridization()) == "SP2" or a.GetIsAromatic() for a in mol.GetAtoms()],
            dtype=bool,
        )
        arom_atom = np.array([bool(a.GetIsAromatic()) for a in mol.GetAtoms()], dtype=bool)
    else:
        is_sp2 = unsat

    if mol is not None:
        rings = [tuple(int(x) for x in r) for r in mol.GetRingInfo().AtomRings()]
    else:
        rings = find_simple_rings(adj, max_ring_size=7)

    ring_edges: set[tuple[int, int]] = set()
    for r in rings:
        L = len(r)
        for idx in range(L):
            a, b = r[idx], r[(idx + 1) % L]
            ring_edges.add((min(a, b), max(a, b)))

    raw_ops: list[tuple[tuple[int, int, int, int], np.ndarray, int, int]] = []

    # 1. Acyclic rotatable heavy-atom single bonds (types 1, 2, 3)
    for (u, v), order in sorted(edge_orders.items()):
        if order != 1 or (u, v) in ring_edges:
            continue
        if z_arr[u] <= 1 or z_arr[v] <= 1:
            continue
        nu = [a for a in heavy_neighbors[u] if a != v]
        nv = [d for d in heavy_neighbors[v] if d != u]
        if not nu or not nv:
            continue

        comp_v = component_without_edge(adj, v, (u, v))
        if u in comp_v:
            continue  # Cyclic edge not caught by bounded ring search
        comp_u = set(range(n)) - comp_v

        if len(comp_v) <= len(comp_u):
            f_idx, r_idx = u, v
            side_set = comp_v
            quad = (min(nu), f_idx, r_idx, min(nv))
        else:
            f_idx, r_idx = v, u
            side_set = comp_u
            quad = (min(nv), f_idx, r_idx, min(nu))

        if is_axis_degenerate(quad, pos_arr):
            continue

        u_sp2, v_sp2 = bool(is_sp2[u]), bool(is_sp2[v])
        if u_sp2 and v_sp2:
            ptype = PLANE_CONJ
        elif not u_sp2 and not v_sp2:
            ptype = PLANE_SPSP
        else:
            ptype = PLANE_SP2SP3

        sub_mask = np.zeros(n, dtype=bool)
        for s_i in side_set:
            sub_mask[s_i] = True
        raw_ops.append((quad, sub_mask, ptype, 0))

    # 2. Saturated ring flap virtual-diagonal axes (type 4, sizes 4..7)
    for r in rings:
        L = len(r)
        if L not in RING_PUCKER_CENTERS_DEG:
            continue
        if all(bool(arom_atom[a]) for a in r):
            continue
        has_unsat_ring_bond = any(
            edge_orders.get((min(r[i], r[(i + 1) % L]), max(r[i], r[(i + 1) % L])), 1) != 1
            for i in range(L)
        )
        if has_unsat_ring_bond:
            continue

        ring_set = set(r)
        for corner_i in range(L):
            u = r[corner_i]
            flap = r[(corner_i + 1) % L]
            v = r[(corner_i + 2) % L]
            anchor_other = r[(corner_i + 3) % L]
            flap_comp = _component_with_blocked_nodes(adj, flap, {u, v})
            if flap_comp & (ring_set - {u, flap, v}):
                continue  # Fused/bridged corner cannot flap independently
            # Rotate around v -> u so anchor `flap` is in rotated subtree (+dtau => +tau)
            quad = (anchor_other, v, u, flap)
            if is_axis_degenerate(quad, pos_arr):
                continue
            sub_mask = np.zeros(n, dtype=bool)
            for s_i in flap_comp:
                sub_mask[s_i] = True
            raw_ops.append((quad, sub_mask, PLANE_RING, L))
            break  # 1 canonical decoupled virtual diagonal flap per simple saturated ring

    if not raw_ops:
        return empty

    # 3. Sort strictly by SO(3) subtree containment DAG (outermost -> innermost)
    # Pre-sort by descending subtree atom count so ties naturally place supersets first
    raw_ops.sort(key=lambda item: (-int(item[1].sum()), item[0]))
    q_cnt = len(raw_ops)
    parents: list[list[int]] = [[] for _ in range(q_cnt)]
    indeg = [0] * q_cnt
    children: list[list[int]] = [[] for _ in range(q_cnt)]

    for i in range(q_cnt):
        sub_i = raw_ops[i][1]
        for j in range(q_cnt):
            if i == j:
                continue
            fj, rj = raw_ops[j][0][1], raw_ops[j][0][2]
            if bool(sub_i[fj]) and bool(sub_i[rj]):
                # Avoid cycles if two equal-sized subtrees somehow mutually reference
                sub_j = raw_ops[j][1]
                fi, ri = raw_ops[i][0][1], raw_ops[i][0][2]
                if bool(sub_j[fi]) and bool(sub_j[ri]) and i > j:
                    continue
                children[i].append(j)
                parents[j].append(i)
                indeg[j] += 1

    topo_order: list[int] = []
    depths = [1] * q_cnt
    dq_kahn = deque([i for i in range(q_cnt) if indeg[i] == 0])
    while dq_kahn:
        curr = dq_kahn.popleft()
        topo_order.append(curr)
        for ch in children[curr]:
            depths[ch] = max(depths[ch], depths[curr] + 1)
            indeg[ch] -= 1
            if indeg[ch] == 0:
                dq_kahn.append(ch)

    if len(topo_order) < q_cnt:
        # Defensive fallback: append any remaining indices sorted by smaller subtree last
        rem = [i for i in range(q_cnt) if i not in set(topo_order)]
        for r_i in rem:
            depths[r_i] = max(depths) + 1
            topo_order.append(r_i)

    quad_atoms = np.asarray([raw_ops[i][0] for i in topo_order], dtype=np.int32)
    quad_sub = np.stack([raw_ops[i][1] for i in topo_order])
    quad_type = np.asarray([raw_ops[i][2] for i in topo_order], dtype=np.int8)
    quad_ring = np.asarray([raw_ops[i][3] for i in topo_order], dtype=np.int8)
    quad_depth = np.asarray([depths[i] for i in topo_order], dtype=np.int16)

    if validate_depth_order(quad_atoms, quad_sub, quad_depth) != 0:
        # Strictly enforce monotonic increasing depth if any non-tree containment exists
        quad_depth = np.arange(1, q_cnt + 1, dtype=np.int16)

    return {
        "quad_atoms": quad_atoms,
        "quad_sub": quad_sub,
        "quad_type": quad_type,
        "quad_basin": np.zeros(q_cnt, dtype=np.int8),  # 0 = unlabeled inference plane
        "quad_delta": np.zeros(q_cnt, dtype=np.float32),
        "quad_ring": quad_ring,
        "quad_depth": quad_depth,
    }
