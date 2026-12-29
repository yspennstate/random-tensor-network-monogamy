"""I3 / w on the two-vertex graph as a function of the cluster weight q.  Run: python rc_fig.py OUTDIR"""
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

v = 1.0
q = np.linspace(0.05, 6, 400)
t = 1 + v
M, N = q + 2 * v + v * v, q + 2 * v
A, B, K = t ** 4 + q - 1, 2 * t * t + q - 2, t ** 3 + t + q - 2

fig, ax = plt.subplots(figsize=(6.4, 3.6))
for w, color, style in ((0.01, '#0072B2', '-'), (1.0, '#D55E00', '-.'), (5.0, '#009E73', ':')):
    i3 = -np.log((M * N + w * K) ** 4 / ((M * M + w * A) * (M * M + w * B) * (N * N + w * B) ** 2))
    ax.plot(q, i3 / w, style, color=color, lw=1.8, label='w = %g' % w)
ax.plot(q, q * (q - 2) * v ** 4 / (M * N) ** 2, '--', color='black', lw=1, label='first order in w')
ax.axhline(0, color='0.6', lw=0.8)
ax.axvline(2, color='0.6', lw=0.8)
ax.set_xlabel('cluster weight q   (q = 2 is the Ising model)')
ax.set_ylabel(r'$I_3 / w$')
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(sys.argv[1], 'q.pdf'))
fig.savefig(os.path.join(sys.argv[1], 'q.png'), dpi=110)
print('ok')
