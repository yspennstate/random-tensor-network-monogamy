"""Searches for a graph breaking the four point percolation inequality, and two stronger forms of it.

Points 0, 1, 2, 3 are the marked ones, the others are bulk.  Every bulk vertex has degree at least three.
  search: gradient ascent in the edge probabilities on ln(right side) - ln(left side)
  coefficients: every coefficient of left - right in the edge weights p/(1-p), on graphs with at most nine edges
  colourings: the coefficients with every multiplicity equal to 1 or 3, on graphs with up to sixteen edges
All counts and seeds are fixed, so a rerun prints the same lines.  Takes some minutes; about 200 MB of memory.
"""
import itertools

import numpy as np

SETS = [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (0, 3)]
SIGN = np.array([-1, -1, -1, -1, 1, 1, 1.0])


def indicators(n, edges):
    """for every set of open edges: is each set in SETS cut off from the other marked points?"""
    E = len(edges)
    w = np.arange(1 << E, dtype=np.int64)
    bits = [((w >> k) & 1).astype(bool) for k in range(E)]
    lab = np.empty((n, 1 << E), dtype=np.int8)
    lab[:] = np.arange(n, dtype=np.int8)[:, None]
    changed = True
    while changed:
        changed = False
        for k, (a, b) in enumerate(edges):
            m = np.where(bits[k], np.minimum(lab[a], lab[b]), 127).astype(np.int8)
            na, nb = np.minimum(lab[a], m), np.minimum(lab[b], m)
            if (na != lab[a]).any() or (nb != lab[b]).any():
                changed = True
                lab[a], lab[b] = na, nb
    ind = np.empty((len(SETS), 1 << E), dtype=bool)
    for i, F in enumerate(SETS):
        ok = np.ones(1 << E, dtype=bool)
        for s in F:
            for t in range(4):
                if t not in F:
                    ok &= lab[s] != lab[t]
        ind[i] = ok
    return ind


def weights(p):
    w = np.ones(1)
    for pk in p:  # bit k of the index of a configuration is edge k
        w = np.concatenate([w * (1 - pk), w * pk])
    return w


def random_graph(rng, n, E):
    pairs = list(itertools.combinations(range(n), 2))
    while True:
        edges = [pairs[i] for i in rng.choice(len(pairs), size=E, replace=False)]
        deg = np.zeros(n, int)
        root = list(range(n))

        def find(a):
            while root[a] != a:
                a = root[a]
            return a

        for a, b in edges:
            deg[a] += 1
            deg[b] += 1
            root[find(a)] = find(b)
        if (deg[4:] >= 3).all() and (deg[:4] >= 1).all() and len({find(v) for v in range(n)}) == 1:
            return [(int(a), int(b)) for a, b in edges]


def structured():
    cube = [(a, a ^ 1 << k) for a in range(8) for k in range(3) if a < a ^ 1 << k]
    name = {0: 0, 3: 1, 5: 2, 6: 3, 1: 4, 2: 5, 4: 6, 7: 7}
    yield 8, [(name[a], name[b]) for a, b in cube]
    g = {(0, 0): 0, (2, 2): 1, (0, 2): 2, (2, 0): 3, (0, 1): 4, (1, 0): 5, (1, 1): 6, (1, 2): 7, (2, 1): 8}
    yield 9, [(g[a], g[b]) for a in g for b in g if a < b and abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1]
    yield 8, [(i, 4 + i) for i in range(4)] + [(4 + i, 4 + (i + 1) % 4) for i in range(4)] + [(4, 6), (5, 7)]
    yield 8, [(t, 4 + b) for t in range(4) for b in range(4)]
    yield 7, [(t, 4 + b) for t in range(4) for b in range(3)] + [(4, 5), (5, 6), (4, 6)]


def climb(rng, ind, E, steps):
    """Adam ascent on the excess ln(right/left) over the largest |ln P|; returns the best value met"""
    omega = np.empty((1 << E, E), dtype=np.float32)
    for k in range(E):
        omega[:, k] = np.arange(1 << E) >> k & 1
    ind = ind.astype(np.float32)
    x = rng.normal(0, 1.5, E)
    m, v, best = np.zeros(E), np.zeros(E), -np.inf
    for step in range(1, steps + 1):
        p = 1 / (1 + np.exp(-x))
        joint = ind * weights(p).astype(np.float32)
        P = joint.sum(axis=1, dtype=np.float64)
        dP = (joint @ omega).astype(np.float64) - np.outer(P, p)
        logs = np.log(P)
        excess, scale, k = logs @ SIGN, -logs.min(), int(np.argmin(logs))
        g = (SIGN / P) @ dP / max(scale, 1e-3)
        if scale > 1e-3:
            g += excess / scale ** 2 * dP[k] / P[k]
        if scale > 1e-2 and excess / scale > best:
            best, at = excess / scale, p
        m = 0.9 * m + 0.1 * g
        v = 0.99 * v + 0.01 * g * g
        x = np.clip(x + 0.2 * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.99 ** step)) + 1e-9), -9, 9)
    return best, at


def search(count):
    rng = np.random.default_rng(1)
    graphs = list(structured())
    for _ in range(count):
        n = int(rng.integers(7, 11))
        E = int(rng.integers(max(13, (3 * (n - 4) + 5) // 2), 17))
        graphs.append((n, random_graph(rng, n, E)))
    single = double = -np.inf
    for n, edges in graphs:
        ind = indicators(n, edges)
        for _ in range(2):
            value, p = climb(rng, ind, len(edges), 120)
            logs = np.log(ind.astype(np.float64) @ weights(p))  # the same point again in double precision
            single = max(single, value)
            double = max(double, logs @ SIGN / -logs.min())
    print('search: %d graphs with 3 to 6 bulk vertices and 10 to 16 edges; largest excess over largest |ln P|: '
          '%.1e in the single precision ascent, %.1e on recomputing in double precision'
          % (len(graphs), single, double), flush=True)


def coefficients(edges, n):
    """exact coefficients of left - right in the edge weights, by a discrete Fourier transform on Z_5^E"""
    E = len(edges)
    ind = indicators(n, edges)
    V = np.stack([np.ones(5), np.exp(2j * np.pi * np.arange(5) / 5)], axis=1)

    def values(vec):
        a = vec.reshape((2,) * E).astype(np.complex128)
        for axis in range(E):
            a = np.moveaxis(np.tensordot(V, a, axes=(1, axis)), 0, axis)
        return a

    left = values(ind[0])
    for i in range(1, 4):
        left *= values(ind[i])
    right = values(np.ones(1 << E))
    for i in range(4, 7):
        right *= values(ind[i])
    left -= right
    del right
    c = np.fft.fftn(left) / 5 ** E
    assert np.abs(c.imag).max() < 0.2 and np.abs(c.real - np.rint(c.real)).max() < 0.2
    return np.rint(c.real)


def positivity(count):
    rng = np.random.default_rng(7)
    low = 0
    for _ in range(count):
        n = int(rng.integers(7, 9))
        edges = random_graph(rng, n, int(rng.integers((3 * (n - 4) + 5) // 2, 10)))
        low = min(low, coefficients(edges, n).min())
    print('coefficients: %d graphs with 3 or 4 bulk vertices and at most 9 edges; smallest coefficient of '
          'left - right: %d' % (count, low), flush=True)


def ranked_zeta(f, E, rank):
    F = np.zeros((E + 1, 1 << E), dtype=np.int64)
    F[rank, np.arange(1 << E)] = f
    for k in range(E):
        a = F.reshape(E + 1, -1, 2, 1 << k)
        a[:, :, 1, :] += a[:, :, 0, :]
    return F


def disjoint_count(funs, E, rank, sign):
    """sum of the product of the functions over the ways of splitting the edges into disjoint sets"""
    P = ranked_zeta(funs[0], E, rank)
    for f in funs[1:]:
        F, Q = ranked_zeta(f, E, rank), np.zeros_like(P)
        for i in range(E + 1):
            Q[i:] += P[i] * F[:E + 1 - i]
        P = Q
    return int((P[E] * sign).sum())


def colour_counts(E, ind, mask):
    """mask: the edges of multiplicity three, where the chosen copy is the one in which the edge is closed"""
    w = np.arange(1 << E)
    rank = np.zeros(1 << E, dtype=np.int64)
    for k in range(E):
        rank += w >> k & 1
    sign = 1 - 2 * ((E - rank) % 2)
    state = w ^ mask
    single = disjoint_count([ind[i][state] for i in range(4)], E, rank, sign)
    pair = disjoint_count([ind[i][state] for i in range(4, 7)] + [np.ones(1 << E, dtype=np.int64)], E, rank, sign)
    return single, pair


def check_transform():
    edges = [(0, 4), (1, 4), (2, 5), (3, 5), (4, 5), (0, 2), (1, 3)]
    ind, E = indicators(6, edges), len(edges)
    for mask in (0, 0b1010010):
        direct = [0, 0]
        for code in range(4 ** E):
            S = [0, 0, 0, 0]
            for k in range(E):
                S[code >> 2 * k & 3] |= 1 << k
            direct[0] += all(ind[i][S[i] ^ mask] for i in range(4))
            direct[1] += all(ind[4 + i][S[i] ^ mask] for i in range(3))
        assert tuple(direct) == colour_counts(E, ind, mask)


def colourings(count):
    check_transform()
    rng = np.random.default_rng(5)
    failures = patterns = 0
    for _ in range(count):
        n = int(rng.integers(7, 11))
        E = int(rng.integers(max(12, (3 * (n - 4) + 5) // 2), 17))
        ind = indicators(n, random_graph(rng, n, E))
        for t in range(4):
            single, pair = colour_counts(E, ind, 0 if t == 0 else int(rng.integers(1 << E)))
            failures += single < pair
            patterns += 1
    print('colourings: %d graphs with 3 to 6 bulk vertices and 12 to 16 edges, %d patterns of multiplicities 1 '
          'and 3; failures: %d' % (count, patterns, failures), flush=True)


if __name__ == '__main__':
    colourings(60)
    positivity(40)
    search(150)
