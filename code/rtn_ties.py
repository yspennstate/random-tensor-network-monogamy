"""Five region cyclic inequality on networks with tied couplings (integers times ln(D)/2)."""
import math
import random
import time
from itertools import product

SETS = [frozenset((i, (i + 1) % 5, (i + 2) % 5)) for i in range(5)] + [frozenset((i, (i + 1) % 5)) for i in range(5)]
SETS += [frozenset(range(5)), frozenset()]
SIGN = [1] * 5 + [-1] * 6 + [1]
MASKS = [sum(1 << r for r in X) for X in SETS]
rng = random.Random(17)
best, start, n = (1e9, None), time.time(), 0
while time.time() - start < 80:
    n += 1
    k = rng.choice((2, 3, 3, 4, 5, 6))
    unit = 0.5 * math.log(rng.choice((2, 2, 3, 7, 64)))
    p = rng.choice((0.4, 0.7, 1.0))
    edges = [(i, j, rng.choice((1, 1, 2))) for i in range(k) for j in range(i + 1, k) if rng.random() < p]
    bound = [(rng.randrange(k), r, rng.choice((1, 1, 1, 2))) for r in range(6)]
    bound += [(rng.randrange(k), rng.randrange(6), 1) for _ in range(rng.choice((0, 1, 3, 6)))]
    Z = [0.0] * 12
    for s in product((-1, 1), repeat=k):
        base = sum(w * s[i] * s[j] for i, j, w in edges)
        g = [0] * 6
        for i, r, w in bound:
            g[r] += w * s[i]
        total = sum(g)
        for x, mask in enumerate(MASKS):
            e = base + total - 2 * sum(g[r] for r in range(5) if mask >> r & 1)
            Z[x] += math.exp(e * unit)
    q = -sum(sg * math.log(z) for sg, z in zip(SIGN, Z))
    if q < best[0]:
        best = (q, k, unit, edges, bound)
    if q < -1e-9:
        break
print('networks', n, 'smallest value', best[0])
if best[0] < -1e-9:
    print(best[1:])
