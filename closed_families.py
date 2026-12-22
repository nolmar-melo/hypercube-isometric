#!/usr/bin/env python3
"""
Exhaustive check of the combinatorial lemma on [5] (Lemma 5.14 in the paper; its cases are Lemmas 5.7, 5.8 and 5.13).

A family F of subsets of [5] = {1,...,5} is called *closed* if
  (F1) the empty set is in F,
  (F2) F contains no set of size 1,
  (F3) A, B in F and A, B disjoint      =>  A u B in F,
  (F4) A, B in F and B a subset of A    =>  A \\ B in F.

Lemma.  If F is closed, then |F| <= 11 or F is the family of all
even-size subsets of [5] (|F| = 16).

The script lists ALL closed families (not only up to symmetry), checks the
lemma, and prints the statistics used in the three cases of its proof.
Subsets are encoded as 5-bit integers.

Run:  python3 closed_families.py
"""
import itertools
from collections import defaultdict

N = 5
FULL = (1 << N) - 1
CANDIDATES = [s for s in range(1, FULL + 1) if bin(s).count("1") >= 2]
PERMS = list(itertools.permutations(range(N)))
size = lambda s: bin(s).count("1")


def closure(F):
    F = set(F) | {0}
    changed = True
    while changed:
        changed = False
        for a in list(F):
            for b in list(F):
                if a & b == 0 and (a | b) not in F:
                    F.add(a | b); changed = True
                if a & b == b and (a ^ b) not in F:
                    F.add(a ^ b); changed = True
    return frozenset(F)


def apply(p, s):
    return sum(1 << p[i] for i in range(N) if s >> i & 1)


def canonical(F):
    return min(tuple(sorted(apply(p, s) for s in F)) for p in PERMS)


def all_closed_families():
    """Breadth-first search: every closed family is reached from {0} by
    adding one of its members at a time and taking the closure (the closure
    of a subfamily of a closed family stays inside it). We search up to
    symmetry and then expand each orbit."""
    start = closure([])
    reps = {canonical(start): start}
    frontier = [start]
    while frontier:
        new = []
        for F in frontier:
            for s in CANDIDATES:
                if s in F:
                    continue
                G = closure(F | {s})
                if any(size(x) == 1 for x in G):      # violates (F2)
                    continue
                c = canonical(G)
                if c not in reps:
                    reps[c] = G
                    new.append(G)
        frontier = new
    families = set()
    for F in reps.values():
        for p in PERMS:
            families.add(frozenset(apply(p, s) for s in F))
    return families


def counts(F):
    return [sum(1 for s in F if size(s) == i) for i in range(N + 1)]


def check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        raise SystemExit(1)


if __name__ == "__main__":
    fams = all_closed_families()
    even = frozenset(s for s in range(FULL + 1) if size(s) % 2 == 0)
    print(f"number of closed families on [5]: {len(fams)}")
    sizes = sorted({len(F) for F in fams})
    print(f"possible sizes: {sizes}")
    check("every closed family has size <= 11 or is the even family",
          all(len(F) <= 11 or F == even for F in fams))
    check("size 11 is attained", 11 in sizes)

    # Case 1 of the proof: [5] in F
    c1 = [F for F in fams if FULL in F]
    check("Case 1 ([5] in F): f4 = 0, f3 = f2 and |F| <= 10",
          all(counts(F)[4] == 0 and counts(F)[3] == counts(F)[2]
              and len(F) <= 10 for F in c1))

    # Case 2: [5] not in F, f3 = 0
    c2 = [F for F in fams if FULL not in F and counts(F)[3] == 0]
    check("Case 2 ([5] not in F, f3 = 0): |F| >= 12 only for the even family",
          all(len(F) <= 11 or F == even for F in c2))

    # Case 3: [5] not in F, f3 >= 1
    c3 = [F for F in fams if FULL not in F and counts(F)[3] >= 1]
    check("Case 3: every 2-set of F meets every 3-set of F in one element",
          all(size(a & b) == 1 for F in c3 for a in F if size(a) == 2
              for b in F if size(b) == 3))
    check("Case 3: f2 + f3 + f4 <= 10",
          all(sum(counts(F)[2:5]) <= 10 for F in c3))
    table = defaultdict(lambda: [0, 0, 0])
    for F in c3:
        c = counts(F)
        t = table[c[2]]
        t[0] = max(t[0], c[3]); t[1] = max(t[1], c[4])
        t[2] = max(t[2], c[2] + c[3] + c[4])
    print("\nCase 3 statistics (maximum over all closed families):")
    print("  f2   max f3   max f4   max f2+f3+f4")
    for f2 in sorted(table):
        a, b, c = table[f2]
        print(f"  {f2:2d}   {a:6d}   {b:6d}   {c:12d}")
    print("\nLemma 5.14 verified.")
