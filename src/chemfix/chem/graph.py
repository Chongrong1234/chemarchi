"""Pure-NumPy molecular graph algorithms and covalent-radius bond perception."""

from __future__ import annotations

from collections import deque

import numpy as np

from ..constants import BOND_THRESHOLD_ALPHA, COVALENT_RADII, DEFAULT_COVALENT_RADIUS


def covalent_radius(z: np.ndarray) -> np.ndarray:
    """Vectorized covalent radius lookup (Angstrom) for atomic numbers ``z``."""
    z_arr = np.asarray(z, dtype=np.int64)
    out = np.full(z_arr.shape, DEFAULT_COVALENT_RADIUS, dtype=np.float32)
    for zi, radius in COVALENT_RADII.items():
        out[z_arr == zi] = radius
    return out


def pairwise_distances(pos: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix ``(N, N)`` for 3D coordinates ``(N, 3)``."""
    pts = np.asarray(pos, dtype=np.float64)
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sqrt((diff * diff).sum(axis=-1)).astype(np.float32)


def perceive_bonds(
    pos: np.ndarray,
    atomic_numbers: np.ndarray,
    alpha: float = BOND_THRESHOLD_ALPHA,
) -> np.ndarray:
    """Perceive covalent bonds where ``d_ij <= alpha * (r_i + r_j)``.

    Returns an ``(M, 2)`` int32 array of canonical pairs with ``i < j``.
    """
    pts = np.asarray(pos, dtype=np.float32)
    z = np.asarray(atomic_numbers, dtype=np.int64)
    n = z.shape[0]
    if n < 2:
        return np.zeros((0, 2), dtype=np.int32)
    radii = covalent_radius(z)
    thresh = alpha * (radii[:, None] + radii[None, :])
    dist = pairwise_distances(pts)
    adj = dist <= thresh
    np.fill_diagonal(adj, False)
    iu, ju = np.triu_indices(n, k=1)
    keep = adj[iu, ju]
    if not np.any(keep):
        return np.zeros((0, 2), dtype=np.int32)
    return np.stack([iu[keep], ju[keep]], axis=1).astype(np.int32)


def adjacency_from_pairs(pairs: np.ndarray, n_atoms: int) -> np.ndarray:
    """Build boolean ``(N, N)`` adjacency matrix from ``(M, 2)`` bond pairs."""
    adj = np.zeros((n_atoms, n_atoms), dtype=bool)
    p = np.asarray(pairs, dtype=np.int64)
    if p.size > 0:
        i, j = p[:, 0], p[:, 1]
        adj[i, j] = True
        adj[j, i] = True
    return adj


def shortest_path_distances(adj: np.ndarray, unreachable: int = 16) -> np.ndarray:
    """All-pairs shortest-path distances via BFS; unreachable pairs get ``unreachable``."""
    adj_b = np.asarray(adj, dtype=bool)
    n = adj_b.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.int8)
    spd = np.full((n, n), unreachable, dtype=np.int8)
    neighbors = [np.flatnonzero(adj_b[i]).tolist() for i in range(n)]
    for src in range(n):
        spd[src, src] = 0
        dq = deque([src])
        while dq:
            u = dq.popleft()
            next_d = int(spd[src, u]) + 1
            if next_d >= unreachable:
                continue
            for v in neighbors[u]:
                if spd[src, v] == unreachable:
                    spd[src, v] = next_d
                    dq.append(v)
    return spd


def shared_atom_matrix(pairs: np.ndarray) -> np.ndarray:
    """Line-graph adjacency: ``(M, M)`` shared atom index between bond pairs, ``-1`` if none."""
    p = np.asarray(pairs, dtype=np.int64)
    m = p.shape[0]
    if m == 0:
        return np.zeros((0, 0), dtype=np.int16)
    i0, i1 = p[:, 0], p[:, 1]
    shared = np.full((m, m), -1, dtype=np.int16)
    for left, right in ((i0, i0), (i0, i1), (i1, i0), (i1, i1)):
        hit = left[:, None] == right[None, :]
        cand = np.broadcast_to(left[:, None], (m, m))
        shared = np.where(hit & (shared < 0), cand, shared).astype(np.int16)
    np.fill_diagonal(shared, -1)
    return shared


def component_without_edge(
    adj_list: list[list[int]],
    start: int,
    blocked_edge: tuple[int, int],
) -> set[int]:
    """Connected component reachable from ``start`` when ``blocked_edge`` is removed."""
    u, v = blocked_edge
    seen = {start}
    dq = deque([start])
    while dq:
        curr = dq.popleft()
        for nxt in adj_list[curr]:
            if nxt in seen or (curr == u and nxt == v) or (curr == v and nxt == u):
                continue
            seen.add(nxt)
            dq.append(nxt)
    return seen


def find_simple_rings(adj_list: list[list[int]], max_ring_size: int = 8) -> list[tuple[int, ...]]:
    """Pure-Python chordless cycle finder up to ``max_ring_size`` (fallback when RDKit absent)."""
    n = len(adj_list)
    found: dict[frozenset[int], tuple[int, ...]] = {}
    for start in range(n):
        if len(adj_list[start]) < 2:
            continue
        # BFS / bounded DFS for shortest cycles through each neighbor pair
        stack: list[tuple[int, list[int]]] = [(nb, [start, nb]) for nb in adj_list[start] if nb > start]
        while stack:
            curr, path = stack.pop()
            for nxt in adj_list[curr]:
                if nxt == start and len(path) >= 3:
                    if path[-1] > path[1]:  # canonical direction
                        key = frozenset(path)
                        # Check chordless (no non-adjacent ring shortcuts for small SSSR approximation)
                        is_chordless = True
                        L = len(path)
                        for idx_a in range(L):
                            for idx_b in range(idx_a + 2, L):
                                if idx_a == 0 and idx_b == L - 1:
                                    continue
                                if path[idx_b] in adj_list[path[idx_a]]:
                                    is_chordless = False
                                    break
                            if not is_chordless:
                                break
                        if is_chordless and key not in found:
                            found[key] = tuple(path)
                elif nxt > start and nxt not in path and len(path) < max_ring_size:
                    stack.append((nxt, [*path, nxt]))
    return list(found.values())
