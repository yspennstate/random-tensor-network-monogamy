"""Figures for the random tensor network paper.  Small exact sums and a small sample; run: python rtn_figs.py OUTDIR"""
import itertools
import math
import os
import random
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1]
BLUE, ORANGE, GREEN, GREY = '#1f5a96', '#c8641e', '#2f7d4f', '#777777'
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def entropy(bulk, edges, legs, X, D):
    """-ln(E Tr rho_X^2 / E (Tr rho)^2): legs are (vertex, region letter), every bond dimension D."""
    def z(Y):
        total = 0.0
        for g in itertools.product((0, 1), repeat=bulk):
            differ = sum(g[i] != g[j] for i, j in edges) + sum(g[v] != (r in Y) for v, r in legs)
            total += D ** (-differ)
        return total
    return -math.log(z(X) / z(''))


def i3(net, D):
    S = lambda X: entropy(*net, X, D)
    return S('A') + S('B') + S('C') - S('AB') - S('AC') - S('BC') + S('ABC')


NETS = [('one tensor', (1, [], [(0, 'A'), (0, 'B'), (0, 'C'), (0, 'D')])),
        ('two tensors', (2, [(0, 1)], [(0, 'A'), (0, 'B'), (1, 'C'), (1, 'D')])),
        ('ring of four', (4, [(0, 1), (1, 2), (2, 3), (3, 0)], [(0, 'A'), (1, 'B'), (2, 'C'), (3, 'D')]))]


def fig_networks():
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1))
    places = [[(0, 0)], [(-0.45, 0), (0.45, 0)], [(-0.45, 0.45), (0.45, 0.45), (0.45, -0.45), (-0.45, -0.45)]]
    ends = [[(-1, 1), (1, 1), (1, -1), (-1, -1)], [(-1.1, 0.7), (-1.1, -0.7), (1.1, 0.7), (1.1, -0.7)],
            [(-1.1, 1.1), (1.1, 1.1), (1.1, -1.1), (-1.1, -1.1)]]
    for ax, (name, (bulk, edges, legs)), pos, out in zip(axes, NETS, places, ends):
        for i, j in edges:
            ax.plot(*zip(pos[i], pos[j]), color='black', lw=1.2, zorder=1)
        for (v, r), end in zip(legs, out):
            ax.plot(*zip(pos[v], end), color=GREY, lw=1.2, zorder=1)
            ax.text(end[0] * 1.18, end[1] * 1.18, r, ha='center', va='center')
        ax.scatter(*zip(*pos), s=150, color=BLUE, zorder=2)
        ax.set_title(name, fontsize=9)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect('equal')
        ax.axis('off')
    save(fig, 'networks')


def fig_bond():
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    exps = np.linspace(0.25, 8, 120)
    for (name, net), colour in zip(NETS, (BLUE, ORANGE, GREEN)):
        ys = [-i3(net, 2 ** e) / (e * math.log(2)) for e in exps]
        ax.plot(exps, ys, color=colour, label=name)
        ds = range(1, 9)
        ax.plot(list(ds), [-i3(net, 2 ** e) / (e * math.log(2)) for e in ds], 'o', ms=3.5, color=colour)
    for level in (1, 2):
        ax.axhline(level, color=GREY, lw=0.6, ls=':')
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel(r'$\log_2 D$')
    ax.set_ylabel(r'$-I_3\,/\,\ln D$')
    ax.legend(frameon=False)
    save(fig, 'bond')


def renyi2(psi, X):
    """psi: array with one axis per leg; X: axes kept"""
    rest = [a for a in range(psi.ndim) if a not in X]
    m = psi.transpose(list(X) + rest).reshape(int(np.prod([psi.shape[a] for a in X])), -1)
    g = m @ m.conj().T
    return -math.log(np.vdot(g, g).real / np.trace(g).real ** 2)


def instance_i3(psi):
    S = lambda *X: renyi2(psi, X)
    return S(0) + S(1) + S(2) - S(0, 1) - S(0, 2) - S(1, 2) + S(0, 1, 2)


def fig_samples():
    rng = np.random.default_rng(5)
    gauss = lambda shape: rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), sharey=False)
    for ax, D in zip(axes, (2, 4)):
        values = np.array([instance_i3(np.einsum('abk,kcd->abcd', gauss((D, D, D)), gauss((D, D, D))))
                           for _ in range(2500)]) / math.log(D)
        ax.hist(values, bins=60, color=ORANGE)
        ax.axvline(0, color='black', lw=0.8)
        ax.axvline(i3(NETS[1][1], D) / math.log(D), color=BLUE, lw=1.4)
        ax.set_title('bond dimension %d: %.1f%% above zero' % (D, 100 * (values > 0).mean()), fontsize=9)
        ax.set_xlabel(r'$I_3/\ln D$ of one sample')
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
    save(fig, 'samples')


SETS = [frozenset((i, (i + 1) % 5, (i + 2) % 5)) for i in range(5)] + [frozenset((i, (i + 1) % 5)) for i in range(5)]
SETS += [frozenset(range(5))]
SIGN = [1] * 5 + [-1] * 6


def cyclic(rng):
    k = rng.choice((2, 3, 4, 5))
    scale = rng.choice((0.2, 0.6, 1.5, 4.0))
    J = [(i, j, rng.expovariate(1 / scale)) for i in range(k) for j in range(i + 1, k) if rng.random() < 0.6]
    h = [(rng.randrange(k), r, rng.expovariate(1 / scale)) for r in range(6)]
    states = list(itertools.product((-1, 1), repeat=k))

    def lnz(X):
        es = [sum(w * s[i] * s[j] for i, j, w in J) + sum(w * s[i] * (-1 if r in X else 1) for i, r, w in h)
              for s in states]
        top = max(es)
        return top + math.log(sum(math.exp(e - top) for e in es))

    zero = lnz(frozenset())
    value = sum(s * (zero - lnz(X)) for X, s in zip(SETS, SIGN))
    return value / scale


def fig_five():
    rng = random.Random(8)
    values = [cyclic(rng) for _ in range(1500)]
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    values = np.array(values)
    values[(values < 0) & (values > -1e-9)] = 0      # rounding
    ax.hist(np.clip(values, -0.5, 8), bins=68, range=(-0.5, 8), color=GREEN)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_xlabel('five region cyclic combination, divided by the coupling scale')
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    save(fig, 'five')
    print('smallest five region value', min(values))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fig_networks()
    fig_bond()
    fig_samples()
    fig_five()
    print('figures written')
