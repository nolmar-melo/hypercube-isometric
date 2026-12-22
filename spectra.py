#!/usr/bin/env python3
"""
Computation of the isometric and contractive spectra
    H^(inf,k) = { t(L) : L : R^k -> R^m isometry,    some m },
    H~(inf,k) = { t(L) : L : R^k -> R^m contraction, some m },
and of the edge-free isometric spectrum E(k) (Section 3 of the paper),
where t(L) = |{ x in {0,1}^k : Lx in {0,1}^m }|.

Reduction (Section 7 of the paper)
----------------------------------
Let T be the captured set and B a subset of T that is a basis of span T.
The images Lb (b in B) are 0/1 vectors. Up to a permutation of the
coordinates of R^m they are described by the Venn cell sizes
    x_S = #coordinates lying exactly in the supports of Lb, b in S
(S a nonempty subset of B). For v = sum_b a_b b in span B, the coordinate of
Lv in a cell S is sum_{b in S} a_b, so T only depends on which cells are
nonempty:
    T = { v in span B ∩ {0,1}^k : sum_{b in S} a_b in {0,1} for all cells S used }.
  * isometry:    Gram(Lb) = Gram(b), i.e. sum_{S ∋ i,j} x_S = <b_i, b_j>;
  * contraction: Gram(b) - Gram(Lb) is positive semidefinite; for a fixed
                 set of used cells, x_S = 1 is the best choice.
Outside span B the map is extended generically on new coordinates, which
captures no new point. Enumerating B (up to permutation of coordinates) and
the cell patterns is therefore exhaustive.

Each value found is confirmed by building an explicit map and recounting
its captured set over all of {0,1}^k. Membership tests use floating point
with tolerance 1e-9 (all data are small rationals); the explicit examples
used in proofs are re-checked in exact arithmetic by verify_examples.py.
Values that do NOT appear rely on the exhaustiveness of the search; the
paper uses them only as data, never in a proof.

For contractions the script also reports whether every value is attained
with m = 1 (a single functional of norm <= 1), as stated in Section 7.

Run:  python3 spectra.py 5          (k = 2..5, about 15 seconds)
"""
import itertools
import sys
import numpy as np

TOL = 1e-9


def cube(k):
    return np.array(list(itertools.product((0, 1), repeat=k)), float)


def permutation_tables(k):
    P = cube(k)
    weights = 2 ** np.arange(k - 1, -1, -1)
    return [(P[:, list(p)] @ weights).astype(int)
            for p in itertools.permutations(range(k))]


def bases(k, P):
    """Independent sets B of nonzero cube points, up to coordinate permutation."""
    tables = permutation_tables(k)
    level = [()]
    for r in range(1, k + 1):
        new = {}
        for B in level:
            for v in range(1, 2 ** k):
                if v in B:
                    continue
                C = B + (v,)
                if np.linalg.matrix_rank(P[list(C)]) < r:
                    continue
                key = min(tuple(sorted(int(t[b]) for b in C)) for t in tables)
                new.setdefault(key, key)
        level = list(new.values())
        yield r, level


def span_points(B, P):
    """Indices and B-coefficients of the cube points lying in span B."""
    M = P[list(B)].T
    a, *_ = np.linalg.lstsq(M, P.T, rcond=None)
    inside = np.linalg.norm(M @ a - P.T, axis=0) < TOL
    return np.flatnonzero(inside), a[:, inside].T


def captured_in_span(idx, coef, cells, r):
    if not cells:
        return idx
    Ind = np.array([[(S >> i) & 1 for S in cells] for i in range(r)], float)
    V = coef @ Ind
    ok = ((np.abs(V) < TOL) | (np.abs(V - 1) < TOL)).all(axis=1)
    return idx[ok]


def count_captured(L, P):
    img = P @ L.T
    return int(((np.abs(img) < TOL) | (np.abs(img - 1) < TOL)).all(axis=1).sum())


def edge_free(points, k):
    S = set(int(p) for p in points)
    return not any((p ^ (1 << i)) in S for p in S for i in range(k))


# ---------------- isometries ----------------
def isometric_cells(G):
    """{tuple of used cells: multiplicities x} for exact Gram G."""
    r = len(G)
    cells = sorted(range(1, 2 ** r), key=lambda S: -bin(S).count("1"))
    pairs = [(i, j) for i in range(r) for j in range(i, r)]
    cover = [set() for _ in range(len(cells) + 1)]
    for t in range(len(cells) - 1, -1, -1):
        S = cells[t]
        cover[t] = cover[t + 1] | {(i, j) for i, j in pairs
                                   if (S >> i) & 1 and (S >> j) & 1}
    R = [row[:] for row in G]
    out = {}

    def dfs(t, x):
        if not {(i, j) for i, j in pairs if R[i][j] > 0} <= cover[t]:
            return
        if t == len(cells):
            used = tuple(S for S in cells if x.get(S))
            if used not in out or sum(x.values()) < sum(out[used].values()):
                out[used] = dict(x)
            return
        S = cells[t]
        mem = [i for i in range(r) if (S >> i) & 1]
        for val in range(min(R[i][j] for i in mem for j in mem), -1, -1):
            for i in mem:
                for j in mem:
                    R[i][j] -= val
            if val:
                x[S] = val
            dfs(t + 1, x)
            x.pop(S, None)
            for i in mem:
                for j in mem:
                    R[i][j] += val

    dfs(0, {})
    return out


def build_isometry(B, x, P, k, rng):
    r = len(B)
    cols = [S for S in sorted(x) for _ in range(x[S])]
    W = np.array([[(S >> i) & 1 for S in cols] for i in range(r)], float)
    Bm = P[list(B)]
    L1 = (np.linalg.pinv(Bm) @ W).T
    d = k - r
    if d == 0:
        return [L1]
    Qc = np.linalg.svd(Bm)[2][r:].T              # orthonormal basis of complement
    options = [np.array([[1.0]]), np.array([[-1.0]])] if d == 1 else []
    Rot, _ = np.linalg.qr(rng.standard_normal((max(d, 2), max(d, 2))))
    options.append(Rot[:, :d])
    return [np.vstack([L1, Rm @ Qc.T]) for Rm in options]


def isometric_spectrum(k, only_edge_free=False):
    P = cube(k)
    rng = np.random.default_rng(0)
    found = {}
    for r, Bs in bases(k, P):
        for B in Bs:
            G = [[bin(a & b).count("1") for b in B] for a in B]
            idx, coef = span_points(B, P)
            for cells, x in isometric_cells(G).items():
                T = captured_in_span(idx, coef, cells, r)
                if only_edge_free and not edge_free(T, k):
                    continue
                found.setdefault(len(T), (B, x))
    for t, (B, x) in found.items():                # confirm each value
        ok = False
        for L in build_isometry(B, x, P, k, rng):
            assert np.allclose(L.T @ L, np.eye(k), atol=1e-8)
            ok = ok or count_captured(L, P) == t
        assert ok, f"isometric witness for t={t} failed"
    return sorted(set(found) | {1})                # 1: generic isometry


# ---------------- contractions ----------------
def contractive_cells(G):
    r = len(G)
    G = np.array(G, float)
    cells = list(range(1, 2 ** r))
    ind = {S: np.array([(S >> i) & 1 for i in range(r)], float) for S in cells}
    out = []

    def dfs(t, used, GW):
        if t == len(cells):
            out.append(tuple(used))
            return
        dfs(t + 1, used, GW)
        S = cells[t]
        GW2 = GW + np.outer(ind[S], ind[S])
        if np.linalg.eigvalsh(G - GW2)[0] >= -TOL:
            dfs(t + 1, used + [S], GW2)

    dfs(0, [], np.zeros((r, r)))
    return out


def contractive_spectrum(k):
    P = cube(k)
    rng = np.random.default_rng(0)
    found = {}
    for r, Bs in bases(k, P):
        for B in Bs:
            G = [[bin(a & b).count("1") for b in B] for a in B]
            idx, coef = span_points(B, P)
            for cells in contractive_cells(G):
                t = len(captured_in_span(idx, coef, cells, r))
                m = max(1, len(cells) + (1 if r < k else 0))
                if t not in found or m < found[t][2]:
                    found[t] = (B, cells, m)
    for t, (B, cells, _) in found.items():         # confirm each value
        r = len(B)
        W = np.array([[(S >> i) & 1 for S in cells] for i in range(r)], float)
        Bm = P[list(B)]
        L = (np.linalg.pinv(Bm) @ W).T.reshape(len(cells), k)
        if r < k:
            u = np.linalg.svd(Bm)[2][r:].T @ rng.standard_normal(k - r)
            L = np.vstack([L, 1e-3 * u / np.linalg.norm(u)])
        if L.shape[0] == 0:
            L = np.zeros((1, k))
        assert np.linalg.norm(L, 2) <= 1 + 1e-8
        assert count_captured(L, P) == t, f"contractive witness for t={t} failed"
        found[t] = (B, cells, L.shape[0])           # m of the verified witness
    # t = 1: the functional x -> eps*<u,x> (u generic, eps small) has m = 1
    min_m = {t: found[t][2] for t in found}
    min_m[1] = 1
    return sorted(min_m), min_m


if __name__ == "__main__":
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    E = {0: [1], 1: [1]}
    for k in range(2, K + 1):
        iso, E[k] = isometric_spectrum(k), isometric_spectrum(k, True)
        con, min_m = contractive_spectrum(k)
        print(f"k = {k}")
        print(f"  isometric   H^(inf,{k}) = {iso}")
        print(f"  edge-free   E({k})       = {E[k]}")
        print(f"  contractive H~(inf,{k}) = {con}")
        print(f"  every contractive value attained with m = 1: "
              f"{all(v == 1 for v in min_m.values())}")
        # consistency with Corollary 3.3: H^(inf,k) = union_j 2^(k-j) E(j)
        union = sorted({2 ** (k - j) * s for j in range(k + 1) for s in E[j]})
        print(f"  Corollary 3.3 (decomposition) consistent: {union == iso}")
