"""Noisy legs: exact average purity two ways, the two partial trace inequalities, and monogamy.  numpy only.

One uniformly random vertex with three legs of dimension 2; each leg then passes through a random channel.
E[psi psi* (x) psi psi*] = (1 + F)/(D(D+1)), so E Tr rho_X^2 is computed by summing over matrix units, exactly,
and compared with the Ising sum over g = identity or exchange.
"""
import itertools

import numpy as np

rng = np.random.default_rng(2)
d, legs, D = 2, 3, 8


def channel(out, kraus):
    a = rng.standard_normal((kraus * out, d)) + 1j * rng.standard_normal((kraus * out, d))
    q, _ = np.linalg.qr(a)                     # isometry d -> kraus*out
    return q.reshape(kraus, out, d)


def images(K):
    """images[i][j] = N(|i><j|)"""
    return [[sum(np.outer(k[:, i], k[:, j].conj()) for k in K) for j in range(d)] for i in range(d)]


def weights(E, out):
    mixed = sum(E[i][i] for i in range(d)) / d
    pair = sum(np.vdot(E[i][j], E[i][j]).real for i in range(d) for j in range(d)) / d ** 2
    single = np.vdot(mixed, mixed).real
    # key: (operator at the vertex, operator at the output), 1 = exchange
    return {(0, 0): 1.0, (1, 1): pair, (1, 0): 1.0 / d, (0, 1): single}


def reduced_images(E, keep):
    """Tr(N(a) N(b)) if the leg is in the region, Tr N(a) Tr N(b) if not"""
    def f(i, j, k, l):
        a, b = E[i][j], E[k][l]
        return np.trace(a @ b) if keep else np.trace(a) * np.trace(b)
    return f


def direct(Es, X):
    fs = [reduced_images(E, r in X) for r, E in enumerate(Es)]
    index = list(itertools.product(range(d), repeat=legs))
    total = 0
    for i in index:
        for k in index:
            # E psi_i conj(psi_j) psi_k conj(psi_l): j = i, l = k  or  j = k, l = i
            for j, l in {(i, k), (k, i)}:
                weight = 2 if (j, l) == (i, k) and (j, l) == (k, i) else 1
                total += weight * np.prod([fs[r](i[r], j[r], k[r], l[r]) for r in range(legs)])
    return total.real / (D * (D + 1))


def ising(Ws, X):
    total = 0.0
    for g in (0, 1):
        term = 1.0
        for r, W in enumerate(Ws):
            term *= d ** 2 * W[(g, int(r in X))]
        total += term
    return total / (D * (D + 1))


worst_ineq, worst_mmi, worst_diff = np.inf, -np.inf, 0.0
for trial in range(40):
    Es, Ws = [], []
    for r in range(legs):
        out = int(rng.integers(2, 4))
        E = images(channel(out, int(rng.integers(1, 4))))
        Es.append(E)
        Ws.append(weights(E, out))
    subsets = [s for n in range(4) for s in itertools.combinations(range(3), n)]
    Z = {s: direct(Es, s) for s in subsets}
    worst_diff = max(worst_diff, max(abs(Z[s] / ising(Ws, s) - 1) for s in subsets))
    S = {s: -np.log(Z[s] / Z[()]) for s in subsets}
    i3 = S[(0,)] + S[(1,)] + S[(2,)] - S[(0, 1)] - S[(0, 2)] - S[(1, 2)] + S[(0, 1, 2)]
    worst_mmi = max(worst_mmi, i3)
    for W in Ws:
        pair, single = W[(1, 1)], W[(0, 1)]
        worst_ineq = min(worst_ineq, d * pair - single, d * single - pair)
print('largest relative gap between the two computations', worst_diff)
print('smallest slack in the two partial trace inequalities', worst_ineq)
print('largest I3 over the trials', worst_mmi)
