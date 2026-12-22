# hypercube-isometric

Code accompanying the paper

> N. Melo and W. D. Sellin, *The third and fourth largest intersection sizes of
> isometric subspaces with the hypercube* (2026).

For a linear map `L : R^k -> R^m`, let `t(L)` be the number of points
`x in {0,1}^k` with `Lx in {0,1}^m`. The paper studies the possible values of
`t(L)` when `L` is an isometry or a contraction. None of the proofs in the paper
depends on this code; the scripts are an independent check.

## Scripts

| Script | What it does | Time |
|---|---|---|
| `verify_examples.py` | Checks, in exact rational arithmetic (SymPy), every explicit map used in the paper: that it is an isometry or a contraction, and that it captures exactly the stated points. | seconds |
| `closed_families.py` | Lists all closed families of subsets of `{1,...,5}` and checks Lemma 5.14 (and the bounds used in each case of its proof). | seconds |
| `spectra.py` | Computes the isometric spectrum, the edge-free spectrum `E(k)` and the contractive spectrum for `k <= 5` by the finite search of Section 7, and reproduces Table 1. | ~15 s |

Each script prints `[PASS]`/`[FAIL]` lines and a summary.

## Running

Requires Python 3.8 or later.

```sh
pip install -r requirements.txt
python3 verify_examples.py
python3 closed_families.py
python3 spectra.py
```

## Notes

- `spectra.py` uses floating point with tolerance `1e-9` to test membership
  (all data are small rationals). Every value it finds is confirmed by building
  an explicit map. Values that do *not* appear in its output rely on the
  exhaustiveness of the search and are not used in any proof.
- Result numbers (Lemma 5.14, Table 1, Section 7) refer to the arXiv version of
  the paper.

## License

MIT, see [LICENSE](LICENSE).
