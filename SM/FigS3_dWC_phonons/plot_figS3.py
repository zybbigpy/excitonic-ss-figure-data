"""SM Fig. S3: acoustic phonons of the dWC (density block, TDHFB) at lambda=1.5, m_h/m_e=0.5, for six d/a.

Factorized gate D/a=20, N=18 mesh, N_G=37. The two acoustic branches vanish at Gamma by the translation Ward
identity of the dWC; Gamma itself is not computed. Labels of d/a < d_X = 0.383 are drawn in violet.

Data (data/dwc_density_modes/): one file per (d/a, q) on Gamma-M-K-Gamma with the positive density-block modes
omega_Ry, residuals_Ry and the minimum Hessian eigenvalue hessian_min_Ry.
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO/'common'))
from rs_common import *   # noqa: F401,F403
import panels as _panels, redblue
redblue.patch(_panels)
from panels import axes_inches
from redblue import BLUE, PURPLE
HERE = Path(__file__).resolve().parent   # rs_common also defines HERE
MODES = HERE/'data'/'dwc_density_modes'
D_X = 0.383
N = 18
PATH = ([[i, 0] for i in range(N // 2 + 1)] + [[N // 2 - j, 2 * j] for j in range(1, N // 6 + 1)]
        + [[i, i] for i in range(N // 3 - 1, -1, -1)])
b = np.array([[1.0, -1 / np.sqrt(3)], [1.0, 1 / np.sqrt(3)]])
pts = np.array([np.array(q) / N @ b for q in PATH])
X = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]


def load(d):
    rows = []
    for i, q in enumerate(PATH):
        if q == [0, 0]:
            continue
        x = json.load(open(MODES / f'dWC_d{d:g}_rs20_N18G37_q{q[0]}_{q[1]}.json'))
        assert not x.get('unstable') and max(x['residuals_Ry']) < 1e-8
        rows.append((X[i], sorted(1e3 * w for w in x['omega_Ry'] if w > 0)))
    return rows


DS = (0.5, 0.385, 0.38, 0.365, 0.35, 0.345)
PWW, PHH, X0, Y0, DX, DY = 1.45, 1.10, .52, .36, 1.62, 1.42
W, H = X0 + 2*DX + PWW + .12, Y0 + DY + PHH + .25
fig = plt.figure(figsize=(W, H))
ax = [axes_inches(fig, [X0 + c*DX, Y0 + (1-r)*DY, PWW, PHH]) for r in range(2) for c in range(3)]
ncol = 3
for a, d in zip(ax, DS):
    rows = load(d)
    hmin = min(json.load(open(MODES / f'dWC_d{d:g}_rs20_N18G37_q{q[0]}_{q[1]}.json'))['hessian_min_Ry']
               for q in PATH if q != [0, 0])
    nb = 2                              # acoustic branches only
    for k in range(nb):
        xs = [x for x, _ in rows]; ys = [v[k] for _, v in rows]
        if k < 2:                       # acoustic: Ward zeros at both Gamma ends
            xs = [X[0]] + xs + [X[-1]]; ys = [0.0] + ys + [0.0]
        a.plot(xs, ys, '-', color=BLUE if k < 2 else '0.35', lw=.9, marker='o', ms=1.5)
    a.set_xticks([X[0], X[9], X[12], X[-1]]); a.set_xticklabels(['Γ', 'M', 'K', 'Γ']); a.set_xlim(X[0], X[-1])
    for xx in (X[9], X[12]):
        a.axvline(xx, color='0.85', lw=0.5, zorder=0)
    a.text(1.0, 1.035, f'$d/a={d:g}$', transform=a.transAxes, ha='right', va='bottom', fontsize=8, color=PURPLE if d < D_X else 'k')
for a in ax: a.set_ylim(0, 14); a.set_yticks([0, 4, 8, 12])
for a in ax[::ncol]:
    a.set_ylabel(r'$\hbar\omega$ (mRy)')
for i, a in enumerate(ax):
    a.tick_params(pad=2)
    if i % 3: a.set_yticklabels([])
    if i < 3: a.set_xticklabels([])
for a, l in zip(ax, 'abcdef'):
    panel_title(fig, a, l)
redblue.arial_kpoints(fig)
out = REPO/'output'/'FigS3.pdf'
out.parent.mkdir(exist_ok=True)
fig.savefig(out); plt.close(fig)
print(out)
