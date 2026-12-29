"""Is monogamy special to the Ising weight?  Random cluster model with cluster weight q, exact enumeration.

Four terminals and three bulk vertices.  P(F) = probability that no open path joins the terminal set F to the
other terminals, clusters that touch no terminal carrying the weight q.  For integer q >= 2 this is the ratio of
Potts partition functions with two boundary colours; q = 2 is the average purity of a random tensor network.
Monogamy reads  P(1) P(2) P(3) P(4) >= P(12) P(13) P(14).  numpy only.
"""
import itertools

import numpy as np

T, B = 4, 3
edges = [(t, T + b) for t in range(T) for b in range(B)] + [(T + i, T + j) for i, j in itertools.combinations(range(B), 2)]
E = len(edges)
sets = [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (0, 3)]
sign = np.array([1, 1, 1, 1, -1, -1, -1])

omega = ((np.arange(2 ** E)[:, None] >> np.arange(E)) & 1).astype(np.float64)
compatible = np.zeros((2 ** E, len(sets)), dtype=bool)
internal = np.zeros(2 ** E)
for w in range(2 ** E):
    parent = list(range(T + B))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for k, (a, b) in enumerate(edges):
        if w >> k & 1:
            parent[find(a)] = find(b)
    roots = [find(v) for v in range(T + B)]
    terminal_roots = set(roots[:T])
    internal[w] = len(set(roots) - terminal_roots)
    for m, F in enumerate(sets):
        inside = {roots[t] for t in F}
        outside = {roots[t] for t in range(T) if t not in F}
        compatible[w, m] = not (inside & outside)
C = compatible.astype(np.float64)


def slack(p, q):
    lw = omega @ np.log(p) + (1 - omega) @ np.log1p(-p) + internal * np.log(q)
    weight = np.exp(lw - lw.max())
    prob = weight @ C / weight.sum()
    logs = np.log(prob)
    return float(sign @ logs), float(np.abs(logs).max())


def draw(rng):
    x = rng.random(E)
    kind = rng.integers(3)
    if kind == 0:
        p = x
    elif kind == 1:
        p = x ** 4                      # weak bonds
    else:
        p = 1 - x ** 4                  # strong bonds
    p = np.clip(p, 1e-9, 1 - 1e-9)
    p[rng.random(E) < 0.25] = 1e-9      # delete some edges
    return p


if __name__ == '__main__':
    import time
    rng = np.random.default_rng(7)
    for q in (2.0, 1.0, 1.5, 3.0, 8.0, 50.0, 0.5):
        worst, best_p, start, n = np.inf, None, time.time(), 0
        while time.time() - start < 6:
            if best_p is None or n % 3 == 0:
                p = draw(rng)
            else:
                p = np.clip(best_p + rng.normal(0, 0.05, E) * (rng.random(E) < 0.3), 1e-9, 1 - 1e-9)
            value, scale = slack(p, q)
            score = value / max(scale, 1e-12)
            if scale > 1e-4 and score < worst:
                worst, best_p = score, p
            n += 1
        print('q=%g  trials %d  smallest slack / largest |ln P| = %.3e  raw %.3e' % (q, n, worst, slack(best_p, q)[0]), flush=True)
