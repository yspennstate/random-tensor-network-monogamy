"""For which cluster weights q does monogamy survive?  Batched hill climbing over edge probabilities.

Graphs: four terminals and B = 1, 2, 3 bulk vertices, all terminal-bulk and bulk-bulk edges.
score = (ln P1 P2 P3 P4 - ln P12 P13 P14) / (largest |ln P|); a negative score breaks monogamy.  numpy only.
"""
import itertools
import sys
import time

import numpy as np

T = 4
sets = [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (0, 3)]
sign = np.array([1, 1, 1, 1, -1, -1, -1.0])


def build(B):
    edges = [(t, T + b) for t in range(T) for b in range(B)] + [(T + i, T + j) for i, j in itertools.combinations(range(B), 2)]
    E = len(edges)
    omega = ((np.arange(2 ** E)[:, None] >> np.arange(E)) & 1).astype(np.float64)
    C = np.zeros((2 ** E, len(sets)))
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
        internal[w] = len(set(roots) - set(roots[:T]))
        for m, F in enumerate(sets):
            C[w, m] = not ({roots[t] for t in F} & {roots[t] for t in range(T) if t not in F})
    return omega, C, internal


def scores(x, q, graph):
    """x: batch of logits of the edge probabilities"""
    omega, C, internal = graph
    lw = x @ omega.T + internal * np.log(q)
    weight = np.exp(lw - lw.max(axis=1, keepdims=True))
    prob = weight @ C / weight.sum(axis=1, keepdims=True)
    logs = np.log(prob)
    scale = np.abs(logs).max(axis=1)
    value = logs @ sign
    return np.where(scale > 1e-3, value / np.maximum(scale, 1e-300), np.inf), value


def search(q, graph, E, seconds, batch, rng):
    best, best_x, raw = np.inf, None, 0.0
    start, step = time.time(), 0
    while time.time() - start < seconds:
        if best_x is None or step % 40 == 0:
            current, current_x = np.inf, None
        if current_x is None:
            x = rng.normal(0, 4, (batch, E))
        else:
            x = current_x + rng.normal(0, rng.choice([0.1, 0.4, 1.5]), (batch, E)) * (rng.random((batch, E)) < 0.4)
        x = np.clip(x, -18, 18)
        s, v = scores(x, q, graph)
        k = int(np.argmin(s))
        if s[k] < current:
            current, current_x = s[k], x[k]
        if s[k] < best:
            best, best_x, raw = float(s[k]), x[k].copy(), float(v[k])
        step += 1
    return best, raw, best_x


if __name__ == '__main__':
    rng = np.random.default_rng(11)
    for B, batch, seconds in ((1, 4000, 3), (2, 256, 4), (3, 16, 5)):
        graph = build(B)
        E = graph[0].shape[1]
        for q in [float(a) for a in sys.argv[1:]] or [1.0, 2.0, 2.2, 3.0, 4.0]:
            best, raw, best_x = search(q, graph, E, seconds, batch, rng)
            print('B=%d q=%g  smallest score %.3e  raw %.3e' % (B, q, best, raw), flush=True)
            if best < -1e-7:
                print('     p =', np.round(1 / (1 + np.exp(-best_x)), 4).tolist(), flush=True)
