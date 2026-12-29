"""Is the four-spin coefficient of ln Z nonpositive for every ferromagnetic Ising network?

Order two average purity of a random tensor network: Z(s) = sum over bulk spins of exp(sum J sigma sigma), boundary
spins s fixed by the region.  Monogamy of -ln Z on three regions A, B, C (D the rest) is
c = (1/16) sum_s x y z w ln Z(s) <= 0.  Exact, pure Python, small memory.
"""
import math
import random
import time
from itertools import combinations, product

BOUND = 4


def make(k):
    nodes = BOUND + k
    pairs = [p for p in combinations(range(nodes), 2) if not (p[0] < BOUND and p[1] < BOUND)]
    states = list(product((-1, 1), repeat=nodes))
    signs = [s[0] * s[1] * s[2] * s[3] for s in states]
    keys = [sum((s[i] > 0) << i for i in range(BOUND)) for s in states]
    prods = [[s[i] * s[j] for s in states] for i, j in pairs]
    return pairs, signs, keys, prods


def coefficient(J, data):
    pairs, signs, keys, prods = data
    energy = [0.0] * len(signs)
    for coupling, row in zip(J, prods):
        if coupling:
            energy = [e + coupling * r for e, r in zip(energy, row)]
    top = max(energy)
    Z = [0.0] * (1 << BOUND)
    for e, key in zip(energy, keys):
        Z[key] += math.exp(e - top)
    return sum((1 if bin(key).count('1') % 2 == 0 else -1) * math.log(z) for key, z in enumerate(Z)) / 16


rng = random.Random(3)
cache = {k: make(k) for k in (1, 2, 3, 4, 5)}
best = (-1e9, None, None)
start, trials = time.time(), 0
while time.time() - start < 45:
    trials += 1
    k = rng.choice((2, 2, 3, 3, 4, 5))
    data = cache[k]
    scale = rng.choice((0.1, 0.4, 1.0, 2.5))
    density = rng.choice((0.3, 0.5, 0.8))
    J = [rng.expovariate(1 / scale) if rng.random() < density else 0.0 for _ in data[0]]
    c = coefficient(J, data)
    if c > best[0]:
        best = (c, k, J)
print('random trials', trials, 'largest c', best[0], 'bulk', best[1], flush=True)

c, k, J = best
data = cache[k]
step, start = 0.6, time.time()
it = 0
while time.time() - start < 40:
    it += 1
    V = list(J)
    for _ in range(rng.choice((1, 1, 2, 3))):
        i = rng.randrange(len(V))
        V[i] = max(0.0, V[i] + rng.gauss(0, step))
    r = coefficient(V, data)
    if r > c + 1e-13:
        c, J = r, V
    if it % 400 == 0:
        step = max(0.02, step * 0.8)
print('after ascent', it, 'largest c', c)
print({data[0][i]: round(v, 3) for i, v in enumerate(J) if v > 1e-6})
