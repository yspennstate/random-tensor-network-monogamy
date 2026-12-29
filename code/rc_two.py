"""Random cluster monogamy with two bulk vertices: exact positivity certificate.

Boundary points a, b, c, d; bulk vertex u joined to x with weight p_x, bulk vertex v with weight r_x,
u joined to v with weight w.  (Edges between boundary points cancel out of I3.)
  Z(F) = Zu(F) Zv(F) + w B(F)
  Zu(F) = q - 2 + prod_{x in F}(1+p_x) + prod_{x not in F}(1+p_x)
  B(F)  = q - 2 + prod_{x in F}(1+p_x)(1+r_x) + prod_{x not in F}(1+p_x)(1+r_x)
margin = Za Zb Zc Zd - Z0 Zab Zac Zad, non-negative means I3 <= 0.
The margin is expanded exactly: a dense integer array with one axis for each of the eight p and r
(exponents 0..4) and one for q, one power of w at a time.  Every monomial in w, p, r then has a
coefficient that is a polynomial in q, which is tested for positivity on [0, 2] in the Bernstein basis.
"""
import itertools
import random
import sys
from fractions import Fraction
from math import comb, lcm

import numpy as np

QD = 9
SHAPE = (5,) * 8 + (QD,)
POINTS = 'abcd'
SUBSETS = {'': (), 'a': (0,), 'b': (1,), 'c': (2,), 'd': (3,), 'ab': (0, 1), 'ac': (0, 2), 'ad': (0, 3)}


def times_one_plus(P, axis):
    """P * (1 + x_axis)."""
    out = P.copy()
    hi = [slice(None)] * P.ndim
    lo = [slice(None)] * P.ndim
    hi[axis] = slice(1, None)
    lo[axis] = slice(None, -1)
    out[tuple(hi)] += P[tuple(lo)]
    return out


def times_star(P, F, axes_of):
    """P * (q - 2 + prod_{F} + prod_{not F}), each product over (1 + x) for the listed axes."""
    out = -2 * P
    out[..., 1:] += P[..., :-1]
    for group in (F, tuple(i for i in range(4) if i not in F)):
        term = P
        for i in group:
            for axis in axes_of(i):
                term = times_one_plus(term, axis)
        out += term
    return out


def times_A(P, F):
    P = times_star(P, F, lambda i: (i,))
    return times_star(P, F, lambda i: (4 + i,))


def times_B(P, F):
    return times_star(P, F, lambda i: (i, 4 + i))


def product(names, chosen):
    P = np.zeros(SHAPE, dtype=np.int32)
    P[(0,) * 9] = 1
    for index, name in enumerate(names):
        F = SUBSETS[name]
        P = times_B(P, F) if index in chosen else times_A(P, F)
    return P


def coefficient(k):
    total = np.zeros(SHAPE, dtype=np.int32)
    for chosen in itertools.combinations(range(4), k):
        total += product(('a', 'b', 'c', 'd'), chosen)
        total -= product(('', 'ab', 'ac', 'ad'), chosen)
    return total


def bernstein_matrix(n):
    scale = lcm(*[comb(n, i) for i in range(n + 1)])
    M = [[scale // comb(n, i) * comb(j, i) * 2 ** i if i <= j else 0 for i in range(QD)] for j in range(n + 1)]
    return M, scale


def certify(total):
    """Number of monomials not certified non-negative on 0 <= q <= 2, and number of non-zero monomials."""
    cells = total.reshape(-1, QD)
    cells = cells[np.any(cells != 0, axis=1)].astype(np.int64)
    count = len(cells)
    for n in (8, 12, 16):
        M, _ = bernstein_matrix(n)
        bad = np.zeros(len(cells), dtype=bool)
        for row in M:
            value = np.zeros(len(cells), dtype=np.int64)
            for i, m in enumerate(row):
                if m:
                    value += m * cells[:, i]
            bad |= value < 0
        cells = cells[bad]
        if not len(cells):
            break
    return len(cells), count, cells


def evaluate(total, point, q):
    powers = [[x ** e for e in range(5)] for x in point]
    out = Fraction(0)
    for index in np.argwhere(total != 0):
        term = Fraction(int(total[tuple(index)])) * q ** int(index[8])
        for axis in range(8):
            term *= powers[axis][index[axis]]
        out += term
    return out


def brute(F, p, r, w, q):
    edges = [(x, 'u', p[i]) for i, x in enumerate(POINTS)] + [(x, 'v', r[i]) for i, x in enumerate(POINTS)]
    edges.append(('u', 'v', w))
    inside = {POINTS[i] for i in F}
    total = Fraction(0)
    for eta in itertools.product((0, 1), repeat=len(edges)):
        label = {x: x for x in 'abcduv'}
        value = Fraction(1)
        for (x, y, weight), on in zip(edges, eta):
            if on:
                value *= weight
                old, new = label[x], label[y]
                for z in label:
                    if label[z] == old:
                        label[z] = new
        if any(label[x] == label[y] for x in inside for y in POINTS if y not in inside):
            continue
        inner = {label['u'], label['v']} - {label[x] for x in POINTS}
        total += value * q ** len(inner)
    return total


def check_formula():
    rng = random.Random(3)
    wrong = 0
    for trial in range(6):
        p = [Fraction(rng.randint(1, 20), 7) for _ in range(4)]
        r = [Fraction(rng.randint(1, 20), 7) for _ in range(4)]
        w, q = Fraction(rng.randint(1, 20), 7), Fraction(rng.randint(1, 20), 10)
        for name, F in SUBSETS.items():
            parts = []
            for weights in (p, r):
                inside = outside = Fraction(1)
                for i in range(4):
                    if i in F:
                        inside *= 1 + weights[i]
                    else:
                        outside *= 1 + weights[i]
                parts.append(q - 2 + inside + outside)
            inside = outside = Fraction(1)
            for i in range(4):
                if i in F:
                    inside *= (1 + p[i]) * (1 + r[i])
                else:
                    outside *= (1 + p[i]) * (1 + r[i])
            wrong += parts[0] * parts[1] + w * (q - 2 + inside + outside) != brute(F, p, r, w, q)
    print('Z(F) against the sum over edge sets: mismatches', wrong, flush=True)


def contract(total, point, q):
    """Value of the expanded array at integer arguments, modulo 2**64 (int64 wraps, and both sides are exact)."""
    value = total.astype(np.int64)
    for x in point:
        value = np.tensordot(np.array([x ** e for e in range(5)], dtype=np.int64), value, axes=(0, 0))
    return int(sum(int(value[i]) * q ** i for i in range(QD))) % 2 ** 64


def verify_expansion(trials=3):
    rng = random.Random(17)
    points = []
    for trial in range(trials):
        points.append(([rng.randint(2, 99) for _ in range(4)], [rng.randint(2, 99) for _ in range(4)],
                       rng.randint(2, 99), rng.randint(2, 9)))
    sums = [0] * trials
    for k in range(5):
        total = coefficient(k)
        for i, (p, r, w, q) in enumerate(points):
            sums[i] += w ** k * contract(total, p + r, q)
    wrong = 0
    for value, (p, r, w, q) in zip(sums, points):
        z = {name: brute(F, p, r, w, q) for name, F in SUBSETS.items()}
        margin = z['a'] * z['b'] * z['c'] * z['d'] - z[''] * z['ab'] * z['ac'] * z['ad']
        wrong += (value - int(margin)) % 2 ** 64 != 0
    print('expansion against the sum over edge sets: trials %d, mismatches %d' % (trials, wrong))


if __name__ == '__main__':
    check_formula()
    if sys.argv[1:] == ['verify']:
        verify_expansion()
        sys.exit()
    failures = 0
    for k in [int(x) for x in sys.argv[1:]] or range(5):
        total = coefficient(k)
        bad, count, cells = certify(total)
        failures += bad
        print('w^%d: monomials %d, largest coefficient %d, not certified %d'
              % (k, count, int(np.abs(total).max()), bad), flush=True)
        for row in cells[:4]:
            print('    q coefficients', row.tolist())
        del total
    print('not certified in all:', failures)
