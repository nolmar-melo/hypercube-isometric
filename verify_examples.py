#!/usr/bin/env python3
"""
Exact verification (rational arithmetic, SymPy) of every explicit example
used in the paper "The third and fourth largest intersection sizes of
isometric subspaces with the hypercube".

For a linear map L : R^k -> R^m, the captured set is
    T(L) = { x in {0,1}^k : L x in {0,1}^m }.

Run:  python3 verify_examples.py
"""
import itertools
from math import comb
from sympy import Matrix, Rational, eye

half, third = Rational(1, 2), Rational(1, 3)


def cube(k):
    return [Matrix(x) for x in itertools.product((0, 1), repeat=k)]


def captured(L):
    k = L.shape[1]
    return [tuple(x) for x in cube(k) if all(v in (0, 1) for v in L * x)]


def is_isometry(L):
    return L.T * L == eye(L.shape[1])


def operator_norm_sq(L):
    # largest eigenvalue of L^T L, computed exactly
    return max((L.T * L).eigenvals().keys())


def edge_free(T):
    S = set(T)
    return not any(
        tuple(x[:i] + (1 - x[i],) + x[i + 1:]) in S
        for x in S for i in range(len(x)))


def word(x):
    return "".join(map(str, x))


def check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        raise SystemExit(1)


# Proposition 2.3(3): the 3x3 orthogonal map Q captures {0, e1+e2, e1+e3}
Q = third * Matrix([[1, 2, 2], [2, 1, -2], [2, -2, 1]])
check("Q is orthogonal", is_isometry(Q))
check("Q captures exactly {000, 110, 101}",
      sorted(captured(Q)) == sorted([(0, 0, 0), (1, 1, 0), (1, 0, 1)]))

# Remark 2.4: non-canonical isometry R^2 -> R^4 capturing 2 = 2^{k-1} points
R = half * Matrix([[1, 1], [1, 1], [1, -1], [-1, 1]])
check("Remark map is an isometry", is_isometry(R))
check("Remark map captures exactly {00, 11}",
      sorted(captured(R)) == [(0, 0), (1, 1)])

# Proposition 5.1: isometry R^5 -> R^6 capturing exactly 11 points
L11 = third * Matrix([
    [-1, 1, 1, 1, 2],
    [1, -1, -1, 2, 1],
    [2, 1, 1, 1, -1],
    [1, -1, 2, -1, 1],
    [1, 2, -1, -1, 1],
    [-1, 1, 1, 1, -1]])
T11 = captured(L11)
expected = ["00000", "00011", "00101", "01001", "01110", "10010",
            "10100", "10111", "11000", "11011", "11101"]
check("6x5 map is an isometry", is_isometry(L11))
check("6x5 map captures exactly the 11 listed points",
      sorted(map(word, T11)) == expected)
check("the 11 captured points are edge-free", edge_free(T11))

# Remark 5.4: twisted isometry R^4 -> R^4 capturing exactly the even
# vectors (shows that d >= 5 is needed in Lemma 5.2, and 8 is in E(4))
f = [Matrix([1 if i == j else 0 for i in range(4)]) for j in range(4)]
img = {(0, 1): f[2] + f[3], (2, 3): f[0] + f[1]}       # the twist
for a, b in itertools.combinations(range(4), 2):
    img.setdefault((a, b), f[a] + f[b])
P = lambda a, b: img[(min(a, b), max(a, b))]
cols = []
for a in range(4):
    b, c = [x for x in range(4) if x != a][:2]
    cols.append(half * (P(a, b) + P(a, c) - P(b, c)))
M = Matrix.hstack(*cols)
even4 = sorted(x for x in itertools.product((0, 1), repeat=4) if sum(x) % 2 == 0)
check("twisted map is an isometry", is_isometry(M))
check("twisted map captures exactly the 8 even vectors of {0,1}^4",
      sorted(captured(M)) == even4)

# Proposition 6.1: L = (1/r)(1,...,1) is a contraction when r^2 >= k and
# captures 1 + C(k, r) points
for k in range(1, 10):
    for r in range(1, k + 1):
        if r * r < k:
            continue
        L = Matrix([[Rational(1, r)] * k])
        assert operator_norm_sq(L) <= 1
        assert len(captured(L)) == 1 + comb(k, r), (k, r)
check("1 + C(k,r) in H~(k+1,k) for all 1 <= k <= 9, r^2 >= k", True)

# Corollary 6.2: 7 * 2^(k-4) in H~(k+1,k) for k = 4..8
for k in range(4, 9):
    L = Matrix([[half] * 4 + [0] * (k - 4)])
    assert operator_norm_sq(L) <= 1
    assert len(captured(L)) == 7 * 2 ** (k - 4), k
check("7 * 2^(k-4) in H~(k+1,k) for k = 4..8", True)

print("\nAll explicit examples verified in exact arithmetic.")
