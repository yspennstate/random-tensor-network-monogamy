"""The two-vertex graph with a bridge: monogamy fails for every q > 2.

Checks, in exact rational arithmetic, the formulas for the four partition functions against a sum over all
edge subsets (random cluster form), the identity behind the first order term, and the sign for several q.
Standard library only.
"""
import itertools
from fractions import Fraction as Fr

edges = [(0, 4), (2, 4), (1, 5), (3, 5), (4, 5)]          # terminals 0..3, bulk vertices 4 and 5


def cluster_sum(F, v, w, q):
    """sum over edge subsets of weight * q^(clusters without terminal) * [no cluster joins F to the rest]"""
    total = Fr(0)
    for bits in itertools.product((0, 1), repeat=5):
        label = list(range(6))
        for (a, b), on in zip(edges, bits):
            if on:
                old, new = label[a], label[b]
                label = [new if x == old else x for x in label]
        if {label[t] for t in F} & {label[t] for t in range(4) if t not in F}:
            continue
        weight = Fr(1)
        for k, on in enumerate(bits):
            if on:
                weight *= w if k == 4 else v
        total += weight * q ** len(set(label) - set(label[:4]))
    return total


def formulas(v, w, q):
    t = 1 + v
    M, N = q + 2 * v + v * v, q + 2 * v
    A, B, K = t ** 4 + q - 1, 2 * t * t + q - 2, t ** 3 + t + q - 2
    Z0, Zsame, Zsplit, Zs = M * M + w * A, M * M + w * B, N * N + w * B, M * N + w * K
    return Z0, Zsame, Zsplit, Zs, (A + B) * N * N + 2 * B * M * M - 4 * K * M * N


for q in (Fr(1, 2), Fr(1), Fr(2), Fr(21, 10), Fr(3), Fr(8)):
    for v in (Fr(1, 3), Fr(1), Fr(4)):
        w = Fr(1, 1000)
        Z0, Zsame, Zsplit, Zs, f = formulas(v, w, q)
        assert cluster_sum((), v, w, q) == Z0
        assert cluster_sum((0, 2), v, w, q) == Zsame
        assert cluster_sum((0, 1), v, w, q) == Zsplit == cluster_sum((0, 3), v, w, q)
        for r in range(4):
            assert cluster_sum((r,), v, w, q) == Zs
        assert f == v ** 4 * q * (q - 2)
        gap = Zs ** 4 - Z0 * Zsame * Zsplit ** 2          # negative means monogamy fails
        print('q=%-5s v=%-4s monogamy %s' % (q, v, 'fails' if gap < 0 else 'holds'))
print('formulas and the identity f = v^4 q (q-2) agree exactly')
