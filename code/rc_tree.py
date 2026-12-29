"""Random cluster monogamy on the tree with two middle points: expand the margin exactly.

Legs a, c at u and b, d at v with weights va, vc, vb, vd, bridge weight w.
Z(F) = Zu(F) Zv(F) + w (q - 2 + prod_{x in F}(1 + vx) + prod_{x not in F}(1 + vx)).
margin = Za Zb Zc Zd - Z0 Zac Zab Zad  (non-negative means monogamy).
The formula for Z(F) is checked against the sum over all edge sets, then the margin is expanded and each
monomial in va, vb, vc, vd, w gets a coefficient that is a polynomial in q.
"""
import itertools
import random
from fractions import Fraction

NAMES = ('va', 'vb', 'vc', 'vd', 'w', 'q')


def var(name):
    return {tuple(int(n == name) for n in NAMES): 1}


def const(c):
    return {(0,) * len(NAMES): c} if c else {}


def add(*ps):
    out = {}
    for p in ps:
        for k, v in p.items():
            out[k] = out.get(k, 0) + v
    return {k: v for k, v in out.items() if v}


def neg(p):
    return {k: -v for k, v in p.items()}


def mul(*ps):
    out = const(1)
    for p in ps:
        new = {}
        for k1, v1 in out.items():
            for k2, v2 in p.items():
                k = tuple(x + y for x, y in zip(k1, k2))
                new[k] = new.get(k, 0) + v1 * v2
        out = {k: v for k, v in new.items() if v}
    return out


V = {x: var('v' + x) for x in 'abcd'}
W, Q = var('w'), var('q')


def side(F, x, y):
    z = add(Q, V[x], V[y])
    return z if (x in F) != (y in F) else add(z, mul(V[x], V[y]))


def Z(F):
    inside = mul(*[add(const(1), V[x]) for x in 'abcd' if x in F])
    outside = mul(*[add(const(1), V[x]) for x in 'abcd' if x not in F])
    return add(mul(side(F, 'a', 'c'), side(F, 'b', 'd')), mul(W, add(Q, const(-2), inside, outside)))


EDGES = [('a', 'u'), ('b', 'v'), ('c', 'u'), ('d', 'v'), ('u', 'v')]


def brute(F, weights, q):
    total = Fraction(0)
    for eta in itertools.product((0, 1), repeat=5):
        lab = {x: x for x in 'abcduv'}
        value = Fraction(1)
        for (x, y), on, wt in zip(EDGES, eta, weights):
            if on:
                value *= wt
                old, new = lab[x], lab[y]
                for z in lab:
                    if lab[z] == old:
                        lab[z] = new
        if any(lab[x] == lab[y] for x in F for y in 'abcd' if y not in F):
            continue
        inner = {lab['u'], lab['v']} - {lab[x] for x in 'abcd'}
        total += value * q ** len(inner)
    return total


def value(p, point):
    out = Fraction(0)
    for k, c in p.items():
        term = Fraction(c)
        for e, x in zip(k, point):
            term *= x ** e
        out += term
    return out


rng = random.Random(7)
wrong = 0
for trial in range(200):
    va, vb, vc, vd, w, q = (Fraction(rng.randint(1, 30), 10) for _ in range(6))
    for F in ('', 'a', 'b', 'c', 'd', 'ab', 'ac', 'ad'):
        wrong += value(Z(F), (va, vb, vc, vd, w, q)) != brute(F, (va, vb, vc, vd, w), q)
print('Z(F) against the sum over edge sets: mismatches', wrong)

margin = add(mul(Z('a'), Z('b'), Z('c'), Z('d')), neg(mul(Z(''), Z('ac'), Z('ab'), Z('ad'))))
common = (1, 1, 1, 1, 1)
assert all(all(k[i] >= common[i] for i in range(5)) for k in margin), 'not divisible by va vb vc vd w'
quot = {}
for k, c in margin.items():
    mono = tuple(k[i] - common[i] for i in range(5))
    quot.setdefault(mono, {})[k[5]] = c
print('monomials after dividing by va vb vc vd w:', len(quot))


def bernstein(poly, degree):
    """Coefficients of poly(q) on [0, 2] in the basis (q/2)^j (1 - q/2)^(degree - j), up to positive factors."""
    from math import comb
    power = [poly.get(i, 0) * 2 ** i for i in range(degree + 1)]
    return [sum(Fraction(comb(j, i), comb(degree, i)) * power[i] for i in range(j + 1)) for j in range(degree + 1)]


negative = []
for mono, poly in sorted(quot.items()):
    degree = max(poly)
    coeffs = bernstein(poly, degree)
    for extra in range(1, 9):
        if min(coeffs) >= 0:
            break
        coeffs = bernstein(poly, degree + extra)
    if min(coeffs) < 0:
        samples = [sum(c * Fraction(i, 20) ** e for e, c in poly.items()) for i in range(41)]
        negative.append((mono, dict(poly), float(min(samples))))
print('monomials whose coefficient is not certified non-negative on 0 <= q <= 2:', len(negative))
for item in negative[:25]:
    print('  ', item)

# independent sampling, straight from the sum over edge sets, q in (0, 2]
low = None
rng = random.Random(11)
for trial in range(300):
    va, vb, vc, vd, w = (Fraction(rng.randint(1, 60), rng.randint(1, 10)) for _ in range(5))
    q = Fraction(rng.randint(1, 20), 10)
    z = {F: brute(F, (va, vb, vc, vd, w), q) for F in ('', 'a', 'b', 'c', 'd', 'ab', 'ac', 'ad')}
    gap = z['a'] * z['b'] * z['c'] * z['d'] / (z[''] * z['ab'] * z['ac'] * z['ad']) - 1
    low = gap if low is None else min(low, gap)
print('sampled margins, trials', trial + 1, 'smallest ratio minus one', float(low))
