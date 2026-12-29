"""Percolation on a tree with four marked points: check the factorisation of the margin exactly.

Edges: a-u, c-u, b-v, d-v with probabilities ta, tc, tb, td, and u-v with probability k.
margin = prod_x P(x joined to none of the others) - prod_pairings P(no path between the two pairs).
Claim: margin = k s1 m1 s2 m2 K with the polynomials below, and K >= 0.
"""
import itertools
import random
from fractions import Fraction

EDGES = [('a', 'u'), ('b', 'v'), ('c', 'u'), ('d', 'v'), ('u', 'v')]
PAIRINGS = [('ab', 'cd'), ('ac', 'bd'), ('ad', 'bc')]


def components(state):
    lab = {x: x for x in 'abcduv'}
    for (x, y), on in zip(EDGES, state):
        if on:
            old, new = lab[x], lab[y]
            for z in lab:
                if lab[z] == old:
                    lab[z] = new
    return lab


STATES = [(s, components(s)) for s in itertools.product((0, 1), repeat=5)]


def margin(probs):
    weights = []
    for state, lab in STATES:
        w = Fraction(1)
        for p, on in zip(probs, state):
            w *= p if on else 1 - p
        weights.append((w, lab))
    left = right = Fraction(1)
    for x in 'abcd':
        left *= sum(w for w, lab in weights if all(lab[x] != lab[y] for y in 'abcd' if y != x))
    for p, q in PAIRINGS:
        right *= sum(w for w, lab in weights if all(lab[x] != lab[y] for x in p for y in q))
    return left - right


def formula(ta, tb, tc, td, k):
    s1, m1 = ta * tc, (1 - ta) * (1 - tc)
    s2, m2 = tb * td, (1 - tb) * (1 - td)
    h1, h2 = 1 - s1 - m1, 1 - s2 - m2
    g1, g2 = 1 - m1, 1 - m2
    big = ((1 - s1) * (1 - s2) + k * (4 + 2 * h1 + 2 * h2 + s1 * m1 + s2 * m2)
           - k ** 2 * g1 * g2 * (4 + h1 + h2) + k ** 3 * g1 ** 2 * g2 ** 2)
    return k * s1 * m1 * s2 * m2 * big, big


rng = random.Random(5)
bad = 0
low = None
for trial in range(1500):
    probs = [Fraction(rng.randint(0, 20), 20) for _ in range(5)]
    value, big = formula(*probs)
    if value != margin(probs):
        bad += 1
    low = big if low is None else min(low, big)
print('trials', trial + 1, 'mismatches', bad, 'smallest K', float(low))

# the intermediate formulas as the paper states them
wrong = 0
for trial in range(300):
    ta, tb, tc, td, k = (Fraction(rng.randint(0, 20), 20) for _ in range(5))
    ws = []
    for state, lab in STATES:
        w = Fraction(1)
        for p, on in zip((ta, tb, tc, td, k), state):
            w *= p if on else 1 - p
        ws.append((w, lab))
    alone = lambda x: sum(w for w, lab in ws if all(lab[x] != lab[y] for y in 'abcd' if y != x))
    split = lambda p, q: sum(w for w, lab in ws if all(lab[x] != lab[y] for x in p for y in q))
    z1, x1 = ta * tc, (1 - ta) * (1 - tc)
    z2, x2 = tb * td, (1 - tb) * (1 - td)
    c1, c2 = 1 - z1 - x1, 1 - z2 - x2
    g = (1 - x1) * (1 - x2)
    e1 = ta * td * (1 - tb) * (1 - tc) + tb * tc * (1 - ta) * (1 - td)
    e2 = ta * tb * (1 - tc) * (1 - td) + tc * td * (1 - ta) * (1 - tb)
    ok = [alone('a') == 1 - z1 - k * ta * (1 - tc) * (1 - x2),
          alone('a') * alone('c') == (1 - z1) ** 2 - k * (1 - z1) * c1 * (1 - x2) + k ** 2 * z1 * x1 * (1 - x2) ** 2,
          split('ac', 'bd') == 1 - k * g,
          sorted([split('ab', 'cd'), split('ad', 'bc')]) == sorted([(1 - z1) * (1 - z2) - k * e1, (1 - z1) * (1 - z2) - k * e2]),
          e1 + e2 == c1 * c2,
          e1 * e2 == z2 * x2 * c1 ** 2 + z1 * x1 * c2 ** 2 - 4 * z1 * x1 * z2 * x2]
    wrong += not all(ok)
print('intermediate formulas, trials', trial + 1, 'failures', wrong)
