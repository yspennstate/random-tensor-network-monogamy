"""Percolation, four points: which candidate lemmas survive?  Uses the exact enumeration of rc_mmi.

f(A) = ln P(every point of A is joined to none of the other three); N = all four separate;
E(pairing) = ln P(no path between the two pairs).
  conj : sum_x f(x) >= sum_pairings E
  vdbhk: E(ab|cd) + f(N) <= f(ab) + f(cd)            (negative correlation given a separation)
  L2   : sum_pairs f(xy) <= sum_x f(x) + 3 f(N)      (conj follows from vdbhk and L2)
"""
import itertools
import time

import numpy as np

import rc_mmi as r

T = 4
pairings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
# partition of the terminals for every edge set
labels = []
for w in range(2 ** r.E):
    parent = list(range(r.T + r.B))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for k, (a, b) in enumerate(r.edges):
        if w >> k & 1:
            parent[find(a)] = find(b)
    labels.append(tuple(find(t) for t in range(T)))

events = {}
for x in range(T):
    events['f%d' % x] = [all(lab[x] != lab[y] for y in range(T) if y != x) for lab in labels]
for x, y in itertools.combinations(range(T), 2):
    events['f%d%d' % (x, y)] = [a and b for a, b in zip(events['f%d' % x], events['f%d' % y])]
events['N'] = [len(set(lab)) == T for lab in labels]
for k, (s, t) in enumerate(pairings):
    events['E%d' % k] = [all(lab[i] != lab[j] for i in s for j in t) for lab in labels]
names = list(events)
M = np.array([events[n] for n in names], dtype=float).T


def logs(p):
    lw = r.omega @ np.log(p) + (1 - r.omega) @ np.log1p(-p)
    w = np.exp(lw - lw.max())
    return dict(zip(names, np.log(w @ M / w.sum())))


rng = np.random.default_rng(3)
worst = {'conj': (np.inf, None), 'vdbhk': (np.inf, None), 'L2': (np.inf, None)}
start, n, best = time.time(), 0, None
while time.time() - start < 80:
    p = r.draw(rng) if best is None or n % 2 == 0 else np.clip(best + rng.normal(0, 0.06, r.E) * (rng.random(r.E) < 0.3), 1e-9, 1 - 1e-9)
    v = logs(p)
    scale = max(max(abs(x) for x in v.values()), 1e-12)
    if scale > 1e-4:
        conj = sum(v['f%d' % x] for x in range(T)) - sum(v['E%d' % k] for k in range(3))
        vd = min(v['f%d%d' % s] + v['f%d%d' % t] - v['E%d' % k] - v['N'] for k, (s, t) in enumerate(pairings))
        l2 = sum(v['f%d' % x] for x in range(T)) + 3 * v['N'] - sum(v['f%d%d' % q] for q in itertools.combinations(range(T), 2))
        for key, val in (('conj', conj), ('vdbhk', vd), ('L2', l2)):
            if val / scale < worst[key][0]:
                worst[key] = (val / scale, p.copy())
                if key == 'L2':
                    best = p.copy()
    n += 1
print('trials', n, {k: float('%.3e' % v[0]) for k, v in worst.items()})
