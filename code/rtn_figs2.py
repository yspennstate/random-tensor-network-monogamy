"""Further figures for the random tensor network paper.  Run: python rtn_figs2.py OUTDIR [name ...]

Everything is an exact sum except 'fraction', 'spread', 'isometries' and 'sampling', which draw random tensors
with fixed seeds.  numpy and matplotlib only.
"""
import itertools
import math
import os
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
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight', dpi=80)
    plt.close(fig)
    print(name, flush=True)


# ---------------------------------------------------------------- the Ising sum
def states(n):
    return 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)


def lnz(n, bonds, legs, X, fields=()):
    """bonds (i, j, J); legs (vertex, letter, J); fields (vertex, h); legs in X have boundary spin -1"""
    s = states(n)
    e = np.zeros(2 ** n)
    for i, j, J in bonds:
        e += J * s[:, i] * s[:, j]
    for v, r, J in legs:
        e += J * (-1 if r in X else 1) * s[:, v]
    for v, h in fields:
        e += h * s[:, v]
    top = e.max()
    return top + math.log(np.exp(e - top).sum())


NETS = {'one tensor': (1, [], [(0, 'A'), (0, 'B'), (0, 'C'), (0, 'D')]),
        'two tensors': (2, [(0, 1)], [(0, 'A'), (0, 'B'), (1, 'C'), (1, 'D')]),
        'ring of four': (4, [(0, 1), (1, 2), (2, 3), (3, 0)], [(0, 'A'), (1, 'B'), (2, 'C'), (3, 'D')])}
COLOURS = (BLUE, ORANGE, GREEN)


def entropy(name, X, D):
    n, bonds, legs = NETS[name]
    J = math.log(D) / 2
    b = [(i, j, J) for i, j in bonds]
    lg = [(v, r, J) for v, r in legs]
    return lnz(n, b, lg, '') - lnz(n, b, lg, X)


def mutual(S, a, b):
    return S(a) + S(b) - S(''.join(sorted(a + b)))


def tripartite(S):
    return S('A') + S('B') + S('C') - S('AB') - S('AC') - S('BC') + S('ABC')


def draw_graph(ax, pos, edges, color='black'):
    for a, b in edges:
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=color, lw=1.2, zorder=1)


def clean(ax, lim=None):
    ax.set_aspect('equal')
    ax.axis('off')
    if lim:
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)


# ---------------------------------------------------------------- pictures of the setting
def fig_setting():
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    pos = {(i, j): (i, j) for i in range(4) for j in range(3)}
    draw_graph(ax, pos, [((i, j), (i + 1, j)) for i in range(3) for j in range(3)]
               + [((i, j), (i, j + 1)) for i in range(4) for j in range(2)])
    legs = [((i, 2), (i, 2.7)) for i in range(4)] + [((i, 0), (i, -0.7)) for i in range(4)]
    legs += [((0, 1), (-0.7, 1)), ((3, 1), (3.7, 1))]
    for k, (a, b) in enumerate(legs):
        inside = k in (0, 1, 2, 8)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=ORANGE if inside else GREY, lw=2.6 if inside else 1.2)
    ax.scatter(*zip(*pos.values()), s=170, color=BLUE, zorder=2)
    ax.text(0.5, 3.0, r'region $X$', color=ORANGE, ha='center')
    ax.annotate(r'link state $\varphi_e$', xy=(1.5, 2.04), xytext=(1.85, 3.0), ha='center', fontsize=8,
                arrowprops=dict(arrowstyle='->', lw=0.8), zorder=3)
    ax.text(3.12, 0.12, r'$T_x$', fontsize=9)
    ax.set_xlim(-1, 4)
    ax.set_ylim(-1, 3.3)
    clean(ax)
    save(fig, 'setting')


def magnetisation(width, D):
    """exact mean spin of a width x width grid by transfer between columns; boundary -1 on part of the edge"""
    J = math.log(D) / 2
    s = states(width)
    inside = np.zeros(width)
    inside[: width // 2 + 1] = 1
    columns = []
    for c in range(width):
        field = np.zeros(width)
        field[0] += J * (-1 if c < width - 2 else 1)          # bottom edge
        field[-1] += J                                          # top edge
        if c == 0:
            field += J * (1 - 2 * inside)
        if c == width - 1:
            field += J
        e = s @ field + J * (s[:, :-1] * s[:, 1:]).sum(axis=1)
        columns.append(np.exp(e - e.max()))
    T = np.exp(J * (s @ s.T))
    T /= T.max()
    forward, backward = [columns[0]], [np.ones(len(s))]
    for c in range(1, width):
        v = columns[c] * (T @ forward[-1])
        forward.append(v / v.sum())
    for c in range(width - 2, -1, -1):
        v = T @ (columns[c + 1] * backward[-1])
        backward.append(v / v.sum())
    backward = backward[::-1]
    grid = np.zeros((width, width))
    for c in range(width):
        p = forward[c] * backward[c]
        grid[:, c] = (p / p.sum()) @ s
    return grid


def fig_wall():
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3))
    for ax, D in zip(axes, (2, 4, 32)):
        im = ax.imshow(magnetisation(8, D), origin='lower', cmap='RdBu', vmin=-1, vmax=1)
        ax.set_title('bond dimension %d' % D, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.8, label='mean spin')
    save(fig, 'wall')


def fig_entropy():
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    e = np.linspace(0.3, 9, 100)
    for X, colour, cut in (('A', BLUE, 1), ('AB', ORANGE, 2), ('AC', GREEN, 2)):
        ax.plot(e, [entropy('ring of four', X, 2 ** x) / (x * math.log(2)) for x in e], color=colour,
                ls='--' if X == 'AC' else '-', label='$S(%s)$' % X)
        ax.axhline(cut, color=GREY, lw=0.6, ls=':')
    ax.set_xlabel(r'$\log_2 D$')
    ax.set_ylabel(r'$S\,/\,\ln D$')
    ax.legend(frameon=False)
    save(fig, 'entropy')


def fig_mutual():
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    e = np.linspace(0.3, 9, 100)
    for name, colour in zip(NETS, COLOURS):
        ys, zs = [], []
        for x in e:
            S = lambda X: entropy(name, X, 2 ** x)
            ys.append(mutual(S, 'A', 'B') / (x * math.log(2)))
            zs.append(mutual(S, 'A', 'C') / (x * math.log(2)))
        ax.plot(e, ys, color=colour, label=name + ', $I(A:B)$')
        ax.plot(e, zs, color=colour, ls='--', label=name + ', $I(A:C)$')
    ax.set_xlabel(r'$\log_2 D$')
    ax.set_ylabel(r'$I\,/\,\ln D$')
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, 'mutual')


def weights(name, D):
    S = lambda X: entropy(name, X, D)
    letters = 'ABCD'
    w = {}
    for a, b in itertools.combinations(letters, 2):
        w[a + b] = mutual(S, a, b) / 2
    return w, -tripartite(S) / 2


def fig_graph():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0))
    pos = {'A': (-1, 1), 'B': (1, 1), 'C': (1, -1), 'D': (-1, -1), 'o': (0, 0)}
    for ax, D in zip(axes, (2, 64)):
        w, nu = weights('two tensors', D)
        unit = math.log(D)
        for key, value in w.items():
            a, b = key
            ax.plot(*zip(pos[a], pos[b]), color=BLUE, lw=0.4 + 5 * value / unit, alpha=0.6)
            t = 0.33 if key in ('AC', 'BD') else 0.5
            xy = (1 - t) * np.array(pos[a]) + t * np.array(pos[b])
            ax.text(*xy, '%.2f' % (value / unit), fontsize=7, ha='center', va='center',
                    bbox=dict(fc='white', ec='none', pad=0.5))
        for r in 'ABCD':
            ax.plot(*zip(pos[r], pos['o']), color=ORANGE, lw=0.4 + 5 * nu / unit, ls='--')
            ax.text(pos[r][0] * 1.18, pos[r][1] * 1.18, r, ha='center', va='center')
        ax.text(0, -0.28, r'$\nu=%.2f$' % (nu / unit), color=ORANGE, fontsize=8, ha='center', zorder=4,
                bbox=dict(fc='white', ec='none', pad=0.6))
        ax.scatter(*zip(*pos.values()), s=60, color='black', zorder=3)
        ax.set_title('D = %d (weights in units of ln D)' % D, fontsize=9)
        clean(ax, 1.4)
    save(fig, 'graph')


def fig_weights():
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    e = np.linspace(0.3, 9, 100)
    data = [weights('ring of four', 2 ** x) for x in e]
    for label, f, colour, ls in (('$w_{AB}$', lambda d: d[0]['AB'], BLUE, '-'), ('$w_{AC}$', lambda d: d[0]['AC'], ORANGE, '-'),
                                 (r'$\nu$', lambda d: d[1], GREEN, '--')):
        ax.plot(e, [f(d) / (x * math.log(2)) for d, x in zip(data, e)], color=colour, ls=ls, label=label)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel(r'$\log_2 D$')
    ax.set_ylabel('weight / ln D')
    ax.legend(frameon=False)
    save(fig, 'weights')


def fig_spins():
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5))
    pos = {0: (-0.5, 0), 1: (0.5, 0), 'A': (-1.3, 0.7), 'B': (-1.3, -0.7), 'C': (1.3, 0.7), 'D': (1.3, -0.7)}
    edges = [(0, 1), (0, 'A'), (0, 'B'), (1, 'C'), (1, 'D')]
    for ax, spins in zip(axes, (False, True)):
        draw_graph(ax, pos, edges)
        ax.scatter(*zip(pos[0], pos[1]), s=260, color=BLUE, zorder=2)
        for r in 'ABCD':
            x, y = pos[r]
            sign = '-1' if r in 'AB' else '+1'
            ax.text(x * 1.4, y * 1.38, '%s\n$s=%s$' % (r, sign) if spins else r, ha='center', va='center', fontsize=8,
                    color=ORANGE if spins and r in 'AB' else 'black')
        if spins:
            ax.text(*pos[0], r'$\sigma_1$', color='white', ha='center', va='center')
            ax.text(*pos[1], r'$\sigma_2$', color='white', ha='center', va='center')
            ax.text(0, 0.12, '$J$', ha='center')
        else:
            ax.text(*pos[0], '$T_1$', color='white', ha='center', va='center')
            ax.text(*pos[1], '$T_2$', color='white', ha='center', va='center')
            ax.text(0, 0.12, r'$\varphi$', ha='center')
        ax.set_title('Ising spins with boundary signs' if spins else 'random tensor network', fontsize=9)
        clean(ax, 2.0)
    save(fig, 'spins')


def fig_link():
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    lam = np.linspace(0, 1, 301)
    for D, colour in zip((2, 3, 6), COLOURS):
        p = lam ** 2 + (1 - lam) ** 2 / (D - 1)
        ax.plot(lam, -0.5 * np.log(p), color=colour, label='dimension %d' % D)
        ax.plot(1 / D, math.log(D) / 2, 'o', color=colour, ms=4)
    ax.set_xlabel('one Schmidt weight of the link state (the others equal)')
    ax.set_ylabel('coupling $J$')
    ax.legend(frameon=False)
    save(fig, 'link')


# ---------------------------------------------------------------- pictures of the proof
E = np.ones((4, 4)) - 2 * np.eye(4)


def fig_signs():
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6))
    for ax, M, title in ((axes[0], E, r'$Z_1Z_2Z_3Z_4$'), (axes[1], E @ np.diag([-1, 1, 1, 1]), r'$Z_\emptyset Z_{12}Z_{13}Z_{14}$')):
        ax.imshow(M, cmap='RdBu', vmin=-1.6, vmax=1.6)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, '+' if M[i, j] > 0 else '-', ha='center', va='center', color='white', fontsize=13)
        ax.set_xticks(range(4), ['group %d' % r for r in range(1, 5)], fontsize=7)
        ax.set_yticks(range(4), ['copy %d' % k for k in range(1, 5)], fontsize=7)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    save(fig, 'signs')


POINTS = [E @ np.array(s) / 2 for s in itertools.product((1, -1), repeat=4)]


def fig_points():
    pts = np.array(sorted(POINTS, key=lambda u: (np.count_nonzero(u) != 4, -abs(u.sum()), tuple(-u)))).T
    fig, ax = plt.subplots(figsize=(6.3, 1.9))
    ax.imshow(pts, cmap='RdBu', vmin=-2.4, vmax=2.4, aspect='auto')
    for i in range(4):
        for j in range(16):
            v = int(pts[i, j])
            ax.text(j, i, str(v), ha='center', va='center', fontsize=7, color='white' if v else 'black')
    ax.set_yticks(range(4), ['$u_%d$' % r for r in range(1, 5)])
    ax.set_xticks(range(16), [str(k) for k in range(1, 17)], fontsize=7)
    ax.set_xlabel('the sixteen points of $U$')
    save(fig, 'points')


def moment(m):
    return sum(np.prod(u ** np.array(m)) for u in POINTS)


def fig_moments():
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.5))
    size = 7
    for ax, (m3, m4) in zip(axes, ((0, 0), (1, 1), (0, 1))):
        M = np.array([[moment((a, b, m3, m4)) for b in range(size)] for a in range(size)])
        assert M.min() >= 0
        ax.imshow(np.log10(1 + M), cmap='Blues', origin='lower', vmin=0, vmax=4)
        for a in range(size):
            for b in range(size):
                ax.text(b, a, '%d' % M[a, b], ha='center', va='center', fontsize=5,
                        color='white' if M[a, b] > 80 else 'black')
        ax.set_title('$m_3=%d$, $m_4=%d$' % (m3, m4), fontsize=9)
        ax.set_xlabel('$m_2$')
        ax.set_xticks(range(size))
        ax.set_yticks(range(size))
    axes[0].set_ylabel('$m_1$')
    fig.tight_layout()
    save(fig, 'moments')


def random_four(rng, n, scale):
    bonds = [(i, j, rng.exponential(scale)) for i in range(n) for j in range(i + 1, n)]
    legs = [(i, r, rng.exponential(scale)) for i in range(n) for r in '1234' if rng.random() < 0.7]
    return bonds, legs


def fig_gap():
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    scales = np.logspace(-1.3, 0.8, 40)
    for seed in range(25):
        ys = []
        for scale in scales:
            rng = np.random.default_rng(100 + seed)
            bonds, legs = random_four(rng, 4, 1.0)
            bonds = [(i, j, J * scale) for i, j, J in bonds]
            legs = [(i, r, J * scale) for i, r, J in legs]
            z = {X: lnz(4, bonds, legs, X) for X in ('', '1', '2', '3', '4', '12', '13', '14')}
            diff = z['1'] + z['2'] + z['3'] + z['4'] - z[''] - z['12'] - z['13'] - z['14']
            ys.append(diff)
        ax.plot(scales, ys, color=BLUE, lw=0.7, alpha=0.6)
        assert min(ys) > -1e-9
    ax.set_xscale('log')
    ax.set_yscale('symlog', linthresh=1e-4)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel('common factor of all couplings')
    ax.set_ylabel(r'$\ln$ right side $-\ln$ left side')
    save(fig, 'gap')


def fig_derivative():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4))
    h = np.linspace(-4, 4, 400)
    t = np.tanh(h)
    axes[0].plot(h, -2 * (1 - t * t) * (1 - 3 * t * t), color=ORANGE)
    axes[0].axhline(0, color='black', lw=0.8)
    axes[0].set_title(r'fourth derivative of $\ln\cosh h$', fontsize=9)
    axes[0].set_xlabel('$h$')
    g = np.linspace(0.01, 3, 200)
    for ratios, colour in (((1, 1, 1, 1), BLUE), ((2, 1, 1, 0.5), ORANGE), ((3, 3, 0.3, 0.3), GREEN)):
        ys = []
        for x in g:
            hs = x * np.array(ratios)
            f = lambda signs: math.log(math.cosh(float(np.dot(signs, hs))))
            d = sum(np.prod(s) * f(s) for s in itertools.product((1, -1), repeat=4)) / 16
            ys.append(d)
        axes[1].plot(g, ys, color=colour, label=','.join('%g' % r for r in ratios))
    axes[1].axhline(0, color='black', lw=0.8)
    axes[1].set_title('fourth difference, one spin', fontsize=9)
    axes[1].set_xlabel('coupling')
    axes[1].legend(frameon=False, fontsize=7, title='fields in ratio', title_fontsize=7)
    fig.tight_layout()
    save(fig, 'derivative')


# ---------------------------------------------------------------- noise
def choi(kraus, d=2):
    phi = np.eye(d).reshape(d * d) / math.sqrt(d)
    rho = np.outer(phi, phi.conj())
    return sum(np.kron(np.eye(d), k) @ rho @ np.kron(np.eye(d), k).conj().T for k in kraus)


def fields(tau, d=2):
    out = tau.shape[0] // d
    P = np.trace(tau @ tau).real
    second = np.einsum('iaib->ab', tau.reshape(d, out, d, out))
    P2 = np.trace(second @ second).real
    return (math.log(d * P / P2) / 4, math.log(d * P2 / P) / 4, math.log(1 / (d * P * P2)) / 4)


PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]


def depolarise(p):
    return [math.sqrt(1 - 3 * p / 4) * PAULI[0]] + [math.sqrt(p) / 2 * s for s in PAULI[1:]]


def damp(p):
    return [np.diag([1, math.sqrt(1 - p)]), np.array([[0, math.sqrt(p)], [0, 0]])]


def dephase(p):
    return [math.sqrt(1 - p / 2) * PAULI[0], math.sqrt(p / 2) * PAULI[3]]


def fig_fields():
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.3), sharey=True)
    ps = np.linspace(0, 1, 101)
    for ax, (name, channel) in zip(axes, (('depolarising', depolarise), ('dephasing', dephase), ('amplitude damping', damp))):
        data = np.array([fields(choi(channel(p))) for p in ps])
        for k, (label, colour, ls) in enumerate((('$J$', BLUE, '-'), ('$h$', ORANGE, '-'), ("$h'$", GREEN, '--'))):
            ax.plot(ps, data[:, k], color=colour, ls=ls, label=label)
        assert data[:, 0].min() > -1e-12 and data[:, 1].min() > -1e-12
        ax.axhline(0, color='black', lw=0.6)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel('noise strength')
    axes[0].legend(frameon=False)
    save(fig, 'fields')


def noisy_entropy(name, X, p, channel):
    """D = 2, the channel acts on every leg"""
    n, bonds, legs = NETS[name]
    J, h, hp = fields(choi(channel(p)))
    Jb = math.log(2) / 2
    b = [(i, j, Jb) for i, j in bonds]
    lg = [(v, r, J) for v, r in legs]
    fl = [(v, h) for v, r in legs]
    extra = lambda Y: sum(hp * (-1 if r in Y else 1) for v, r in legs)
    return lnz(n, b, lg, '', fl) + extra('') - lnz(n, b, lg, X, fl) - extra(X)


def noise_figure(quantity, label, name_out):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    ps = np.linspace(0, 1, 101)
    for ax, (cname, channel) in zip(axes, (('depolarising', depolarise), ('amplitude damping', damp))):
        for name, colour in zip(NETS, COLOURS):
            ys = [quantity(lambda X: noisy_entropy(name, X, p, channel)) for p in ps]
            ax.plot(ps, ys, color=colour, label=name)
        ax.axhline(0, color='black', lw=0.8)
        ax.set_title(cname + ' on every leg, D = 2', fontsize=9)
        ax.set_xlabel('noise strength')
    axes[0].set_ylabel(label)
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, name_out)


def fig_noisyi3():
    noise_figure(tripartite, '$I_3$', 'noisyi3')


def fig_noisymutual():
    noise_figure(lambda S: mutual(S, 'A', 'B'), '$I(A:B)$', 'noisymutual')


# ---------------------------------------------------------------- samples
def gauss(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def renyi2(psi, X):
    rest = [a for a in range(psi.ndim) if a not in X]
    m = psi.transpose(list(X) + rest).reshape(int(np.prod([psi.shape[a] for a in X])), -1)
    g = m @ m.conj().T
    return -math.log(np.vdot(g, g).real / np.trace(g).real ** 2)


def sample_i3(psi):
    S = lambda *X: renyi2(psi, X)
    return S(0) + S(1) + S(2) - S(0, 1) - S(0, 2) - S(1, 2) + S(0, 1, 2)


def draw_state(rng, name, D):
    if name == 'one tensor':
        return gauss(rng, (D,) * 4)
    return np.einsum('abk,kcd->abcd', gauss(rng, (D,) * 3), gauss(rng, (D,) * 3))


def fig_fraction():
    rng = np.random.default_rng(21)
    fig, ax = plt.subplots(figsize=(5.0, 2.5))
    dims = (2, 3, 4, 5)
    for name, colour in zip(('one tensor', 'two tensors'), COLOURS):
        frac = [100 * np.mean([sample_i3(draw_state(rng, name, D)) > 0 for _ in range(600)]) for D in dims]
        ax.plot(dims, frac, 'o-', color=colour, label=name)
    ax.set_xticks(dims)
    ax.set_xlabel('bond dimension $D$')
    ax.set_ylabel('samples with $I_3>0$ (%)')
    ax.legend(frameon=False)
    save(fig, 'fraction')


def fig_spread():
    rng = np.random.default_rng(22)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
    dims = (2, 3, 4, 5, 6)
    for ax, name in zip(axes, ('one tensor', 'two tensors')):
        q = np.array([np.quantile([sample_i3(draw_state(rng, name, D)) / math.log(D) for _ in range(500)],
                                  (0.05, 0.5, 0.95)) for D in dims])
        exact = [tripartite(lambda X: entropy(name, X, D)) / math.log(D) for D in dims]
        ax.fill_between(dims, q[:, 0], q[:, 2], color=ORANGE, alpha=0.25, label='5% to 95% of samples')
        ax.plot(dims, q[:, 1], color=ORANGE, label='median sample')
        ax.plot(dims, exact, 'o-', color=BLUE, label='from average purity')
        ax.axhline(0, color='black', lw=0.8)
        ax.set_title(name, fontsize=9)
        ax.set_xticks(dims)
        ax.set_xlabel('$D$')
    axes[0].set_ylabel(r'$I_3/\ln D$')
    axes[0].legend(frameon=False, fontsize=7, loc='upper right')
    axes[0].set_ylim(top=0.62)
    fig.tight_layout()
    save(fig, 'spread')


def fig_isometries():
    """a fixed isometry C^4 -> (C^2)^4 after one random vertex: average purity is exact"""
    rng = np.random.default_rng(23)

    def information(V):
        P = V @ V.conj().T

        def purity(A):
            rest = [a for a in range(4) if a not in A]
            total = 0.0
            for keep, drop in ((list(A), rest), (rest, list(A))):
                t = P.reshape((2,) * 8).transpose(keep + drop + [4 + a for a in keep] + [4 + a for a in drop])
                t = t.reshape(2 ** len(keep), 2 ** len(drop), 2 ** len(keep), 2 ** len(drop))
                r = np.einsum('ikjk->ij', t)
                total += np.vdot(r, r).real
            return total / 20

        S = lambda *X: -math.log(purity(X))
        return S(0) + S(1) + S(2) - S(0, 1) - S(0, 2) - S(1, 2) + S(0, 1, 2)

    values = [information(np.linalg.qr(gauss(rng, (16, 4)))[0]) for _ in range(3000)]
    code = np.zeros((16, 4))
    for k, pair in enumerate(((0, 15), (3, 12), (5, 10), (6, 9))):
        code[list(pair), k] = 1 / math.sqrt(2)
    special = information(code)
    assert abs(special - math.log(128 / 125)) < 1e-12
    fig, ax = plt.subplots(figsize=(5.0, 2.4))
    ax.hist(values, bins=60, color=ORANGE)
    ax.axvline(0, color='black', lw=0.8)
    ax.axvline(special, color=BLUE, lw=1.4)
    ax.text(special, ax.get_ylim()[1] * 0.9, ' code isometry', color=BLUE, fontsize=8)
    ax.set_xlabel('$I_3$ for a random fixed isometry')
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    save(fig, 'isometries')
    print('isometries: fraction positive', np.mean(np.array(values) > 0), 'range', min(values), max(values))


def fig_sampling():
    rng = np.random.default_rng(24)
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    D = 2
    sets = [((0,), 1), ((1,), 1), ((2,), 1), ((0, 1), -1), ((0, 2), -1), ((1, 2), -1), ((0, 1, 2), 1)]
    M = 4000
    for run in range(6):
        num = np.zeros(7)
        den = 0.0
        ys = []
        for k in range(M):
            psi = draw_state(rng, 'two tensors', D)
            norm = np.vdot(psi, psi).real
            den += norm ** 2
            num += [math.exp(-renyi2(psi, X)) * norm ** 2 for X, _ in sets]
            if k >= 19 and (k + 1) % 20 == 0:
                ys.append(sum(-sign * math.log(v / den) for v, (_, sign) in zip(num, sets)))
        ax.plot(np.arange(20, M + 1, 20), ys, lw=0.8, color=ORANGE, alpha=0.8)
    exact = tripartite(lambda X: entropy('two tensors', X, D))
    ax.axhline(exact, color=BLUE, lw=1.4)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xscale('log')
    ax.set_xlabel('number of random tensor pairs')
    ax.set_ylabel('estimate of $I_3$')
    save(fig, 'sampling')


# ---------------------------------------------------------------- other cluster weights
def two_vertex(q, v, w):
    t = 1 + v
    M, N = q + 2 * v + v * v, q + 2 * v
    A, B, K = t ** 4 + q - 1, 2 * t * t + q - 2, t ** 3 + v + q - 1
    return -np.log((M * N + w * K) ** 4 / ((M * M + w * A) * (M * M + w * B) * (N * N + w * B) ** 2))


def fig_twovertex():
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    pos = {0: (-0.5, 0), 1: (0.5, 0), 'a': (-1.3, 0.7), 'c': (-1.3, -0.7), 'b': (1.3, 0.7), 'd': (1.3, -0.7)}
    draw_graph(ax, pos, [(0, 1), (0, 'a'), (0, 'c'), (1, 'b'), (1, 'd')])
    ax.scatter(*zip(pos[0], pos[1]), s=200, color=BLUE, zorder=2)
    for r in 'abcd':
        ax.scatter(*pos[r], s=40, color='black', zorder=2)
        ax.text(pos[r][0] * 1.17, pos[r][1] * 1.17, '$%s$' % r, ha='center', va='center')
    ax.text(0, 0.12, '$w$', ha='center')
    for x, y in ((-0.95, 0.5), (-0.95, -0.55), (0.95, 0.5), (0.95, -0.55)):
        ax.text(x, y, '$v$', ha='center')
    clean(ax, 1.65)
    ax.set_ylim(-1, 1)
    save(fig, 'twovertex')


def fig_plane():
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.4), sharey=True)
    v = np.logspace(-1.5, 1.8, 220)
    w = np.logspace(-2.5, 1.8, 220)
    VV, WW = np.meshgrid(v, w)
    for ax, q in zip(axes, (2, 3, 8)):
        Z = two_vertex(q, VV, WW)
        ax.contourf(VV, WW, (Z > 1e-12).astype(float), levels=(-0.5, 0.5, 1.5), colors=('#cfe0f2', '#f3c6a5'))
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title('$q=%d$' % q, fontsize=9)
        ax.set_xlabel('leg weight $v$')
    axes[0].set_ylabel('bridge weight $w$')
    axes[2].text(0.15, 0.03, '$I_3>0$', color='#8a3d0c')
    axes[0].text(0.15, 0.3, r'$I_3\leq 0$', color=BLUE)
    save(fig, 'plane')


def fig_threshold():
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ws = np.logspace(-2.5, 0.5, 80)
    for v, colour in zip((0.5, 1.0, 4.0), COLOURS):
        out = []
        for w in ws:
            lo, hi = 2.0, 400.0
            if two_vertex(hi, v, w) <= 0:
                out.append(np.nan)
                continue
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if two_vertex(mid, v, w) > 0 else (mid, hi)
            out.append(hi)
        ax.plot(ws, out, color=colour, label='$v=%g$' % v)
    ax.axhline(2, color='black', lw=0.8, ls=':')
    ax.set_xscale('log')
    ax.set_ylim(1.8, 9)
    ax.set_xlabel('bridge weight $w$')
    ax.set_ylabel('$q$ at which $I_3$ changes sign')
    ax.legend(frameon=False)
    save(fig, 'threshold')


def fig_percolation():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rc_mmi
    rng = np.random.default_rng(25)
    values = []
    for _ in range(600):
        p = rc_mmi.draw(rng)
        value, scale = rc_mmi.slack(p, 1.0)
        if scale > 1e-4:
            values.append(value / scale)
    fig, ax = plt.subplots(figsize=(5.0, 2.4))
    ax.hist(values, bins=60, color=GREEN)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_xlabel(r'$(\ln$ left $-\ln$ right$)$ / largest $|\ln\mathbb{P}|$, percolation')
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    save(fig, 'percolation')
    print('percolation: smallest', min(values), 'of', len(values))


ALL = ['setting', 'spins', 'link', 'wall', 'entropy', 'mutual', 'graph', 'weights', 'signs', 'points', 'moments', 'gap',
       'derivative', 'fields', 'noisyi3', 'noisymutual', 'fraction', 'spread', 'isometries', 'sampling', 'twovertex',
       'plane', 'threshold', 'percolation']

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for name in sys.argv[2:] or ALL:
        globals()['fig_' + name]()
