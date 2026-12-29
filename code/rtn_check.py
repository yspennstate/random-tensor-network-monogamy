"""(1) the single-site moments of the rotated four-copy set; (2) the two rotated identities on random networks;
(3) five-region cyclic inequality on random ferromagnetic networks.  Pure Python."""
import math
import random
import time
from itertools import product

# (1)
M = [[(1 if k != r else -1) for r in range(4)] for k in range(4)]          # J - 2I
U = [tuple(sum(M[k][r] * s[k] for k in range(4)) / 2 for r in range(4)) for s in product((-1, 1), repeat=4)]
low = min(sum(math.prod(u[r] ** m[r] for r in range(4)) for u in U) for m in product(range(9), repeat=4))
print('smallest single site moment, exponents 0..8:', low, ' distinct points:', len(set(U)))


# (2)  Z(flips) directly against the rotated sums, two bulk spins
def Z(flip, J, h):
    total = 0.0
    for s in product((-1, 1), repeat=len(h)):
        e = sum(J[i][j] * s[i] * s[j] for i in range(len(h)) for j in range(i + 1, len(h)))
        e += sum(h[i][r] * (-1 if r in flip else 1) * s[i] for i in range(len(h)) for r in range(4))
        total += math.exp(e)
    return total


def rotated(sign, J, h):
    total = 0.0
    for us in product(U, repeat=len(h)):
        e = sum(J[i][j] * sum(a * b for a, b in zip(us[i], us[j])) for i in range(len(h)) for j in range(i + 1, len(h)))
        e += 2 * sum(h[i][r] * (sign if r == 0 else 1) * us[i][r] for i in range(len(h)) for r in range(4))
        total += math.exp(e)
    return total


rng = random.Random(1)
worst = 0.0
for _ in range(20):
    J = [[rng.random() for _ in range(2)] for _ in range(2)]
    h = [[rng.random() for _ in range(4)] for _ in range(2)]
    rhs = math.prod(Z({r}, J, h) for r in range(4))
    lhs = math.prod(Z(f, J, h) for f in (set(), {0, 1}, {0, 2}, {0, 3}))
    worst = max(worst, abs(rotated(1, J, h) / rhs - 1), abs(rotated(-1, J, h) / lhs - 1))
    assert lhs <= rhs * (1 + 1e-12)
print('largest relative error of the two identities:', worst)

# (3)
SETS = [frozenset((i, (i + 1) % 5, (i + 2) % 5)) for i in range(5)]
SIGN = [1] * 5
SETS += [frozenset((i, (i + 1) % 5)) for i in range(5)] + [frozenset(range(5))]
SIGN += [-1] * 6


def q5(J, h):
    n = len(h)
    states = list(product((-1, 1), repeat=n))
    base = [sum(J[i][j] * s[i] * s[j] for i in range(n) for j in range(i + 1, n)) for s in states]
    fields = [[sum(h[i][r] * s[i] for i in range(n)) for r in range(6)] for s in states]

    def lnz(X):
        es = [b + sum(-f[r] if r in X else f[r] for r in range(6)) for b, f in zip(base, fields)]
        top = max(es)
        return top + math.log(sum(math.exp(e - top) for e in es))

    zero = lnz(frozenset())
    return sum(s * (zero - lnz(X)) for X, s in zip(SETS, SIGN))     # holographic: >= 0


def draw(k):
    scale = rng.choice((0.2, 0.6, 1.5, 4.0))
    J = [[rng.expovariate(1 / scale) if rng.random() < 0.6 else 0.0 for _ in range(k)] for _ in range(k)]
    h = [[rng.expovariate(1 / scale) if rng.random() < 0.35 else 0.0 for _ in range(6)] for _ in range(k)]
    return J, h


best, start, n = (1e9, None), time.time(), 0
while time.time() - start < 35:
    n += 1
    J, h = draw(rng.choice((2, 2, 3, 3, 4, 5)))
    q = q5(J, h)
    if q < best[0]:
        best = (q, J, h)
q, J, h = best
step, start = 0.5, time.time()
it = 0
while time.time() - start < 30:
    it += 1
    J2 = [row[:] for row in J]
    h2 = [row[:] for row in h]
    for _ in range(rng.choice((1, 2, 3))):
        T = rng.choice((J2, h2, h2))
        a, b = rng.randrange(len(T)), rng.randrange(len(T[0]))
        T[a][b] = max(0.0, T[a][b] + rng.gauss(0, step))
    r = q5(J2, h2)
    if r < q - 1e-12:
        q, J, h = r, J2, h2
    if it % 500 == 0:
        step = max(0.02, step * 0.8)
print('five regions: random', n, 'then ascent', it, 'smallest value', q, 'bulk spins', len(h))
if q < -1e-9:
    print('J', [[round(v, 3) for v in row] for row in J])
    print('h', [[round(v, 3) for v in row] for row in h])
