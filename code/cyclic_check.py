"""Five region cyclic inequality for the exact order two entropy, sites of three pieces.  Pure Python, small memory.

Six parties 0..4 (the regions) and 5 (everything else).  ell[p]: weight of dictator terms of party p.
zeta[T]: weight of perfect tensor sites with one piece in each party of the triple T.
S(X) = abar(X) - ln cosh z(X) + const.   Q = sum of S(3 consecutive) - sum of S(2 consecutive) - S(all five) >= 0 ?
"""
import itertools
import math
import random

TRIPLES = list(itertools.combinations(range(6), 3))
SETS = [frozenset((i, (i + 1) % 5, (i + 2) % 5)) for i in range(5)]
SETS += [frozenset((i, (i + 1) % 5)) for i in range(5)] + [frozenset(range(5)), frozenset()]
SIGN = [1] * 5 + [-1] * 6 + [1]        # the last entry normalises S(empty) = 0: 5 - 6 + 1 = 0

ELL = [[-1 if p in X else 1 for p in range(6)] for X in SETS]
MAJ, BAR = [], []
for X in SETS:
    n = [sum(q in X for q in T) for T in TRIPLES]
    MAJ.append([1 if k <= 1 else -1 for k in n])
    BAR.append([2.0 if 1 <= k <= 2 else 0.0 for k in n])   # nu (1/2 + [..]) with nu = 2 zeta, constants cancel
ROWS = list(zip(ELL, MAJ, BAR, SIGN))


def lncosh(z):
    z = abs(z)
    return z + math.log1p(math.exp(-2 * z)) - math.log(2)


def Q(w):
    ell, zeta = w[:6], w[6:]
    nz = [(i, v) for i, v in enumerate(zeta) if v]
    out = 0.0
    for e, m, b, s in ROWS:
        z = sum(x * y for x, y in zip(e, ell))
        bar = 0.0
        for i, v in nz:
            z += m[i] * v
            bar += b[i] * v
        out += s * (bar - lncosh(z))
    return out


rng = random.Random(7)
best = (1e9, None)
for trial in range(40000):
    scale = rng.choice((0.2, 0.5, 1, 2, 4))
    keep = rng.choice((1, 2, 3, 5))
    w = [rng.expovariate(1 / scale) if rng.random() < 0.4 else 0.0 for _ in range(6)] + [0.0] * 20
    for i in rng.sample(range(20), keep):
        w[6 + i] = rng.expovariate(1 / scale)
    q = Q(w)
    if q < best[0]:
        best = (q, w)
print('random: smallest Q', best[0])
q, w = best
step = 1.0
for it in range(6000):
    v = list(w)
    for _ in range(rng.choice((1, 2))):
        i = rng.randrange(26)
        v[i] = max(0.0, v[i] + rng.gauss(0, step))
    r = Q(v)
    if r < q - 1e-12:
        q, w = r, v
    if it % 500 == 499:
        step *= 0.75
print('after descent: smallest Q', q)
print('ell', [round(x, 3) for x in w[:6]])
print('zeta', {TRIPLES[i]: round(x, 3) for i, x in enumerate(w[6:]) if x > 1e-9})
