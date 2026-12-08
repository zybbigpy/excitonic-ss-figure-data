"""Fig. 5: collective modes at lambda=1.5, m_h/m_e=0.5 on a 30x30 k mesh (TDHFB, factorized gate D/a=20).

(a-c) TDHFB poles of the EC (d/a=0.25), SS(K) (d/a=0.365, nu=0.79) and dWC (d/a=0.50) along Gamma-M-K-Gamma;
      lines are the gapless branches (1, 3, 2), gray dots the other low-lying modes.
(d-f) every positive SS(K) mode, colour and size = relative spectral weight in the density, mass-current and
      phase channels, W^l_O / sum_l' W^l'_O at each q.

Data (data/):
  tdhfb_modes.json      per phase: path, path_distance, path_ticks, positive_poles_mRy, guide_mRy, zero_count
  ss_probes/*.npz       per q on the path: omega_Ry, positive (mask), weight_{rho_plus, j_mass, O_phi}
"""
import sys, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE/'data'
sys.path.insert(0, str(REPO/'common'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import redblue, manuscript_style
from bzpath import path_points
LABELS = ('EC', 'SS', 'dWC')
from panels import horizontal_colorbar

data = json.loads((DATA/'tdhfb_modes.json').read_text())
meta = data['SS']
P = path_points(30)
CH = [('rho_plus', 'density'), ('j_mass', 'mass current'), ('O_phi', 'phase')]
E, W = [], {c: [] for c, _ in CH}
for i in range(1, 30):
    q = P[i]
    z = np.load(DATA/f'ss_probes/SS_N30_q{q[0]}_{q[1]}.npz')
    pos = z['positive']
    e = z['omega_Ry'].real[pos]*1e3
    assert np.allclose(np.sort(e), np.sort(meta['positive_poles_mRy'][i]), atol=1e-9)
    E.append(e)
    for c, _ in CH:
        w = z['weight_'+c][pos]
        W[c].append(w/w.sum())

manuscript_style.use()
FW, FH = 7.0, 3.15
fig, axes = plt.subplots(2, 3, figsize=(FW, FH))
fig.subplots_adjust(left=.225, right=.825, bottom=.072, top=.925, wspace=.10, hspace=.40)
for ax in axes.flat:
    ax.tick_params(axis='both', length=2.2, pad=2)


def frame(ax, x, ticks, ymax, yticks, title, vline_top=1.0):
    for t in ticks[1:-1]:
        ax.axvline(x[t], ymax=vline_top, color='.83', lw=.5, zorder=0)
    ax.axhline(0, color='.55', ls='--', lw=.65, zorder=0)
    ax.set(xlim=(0, x[-1]), ylim=(-.025*ymax, ymax), yticks=yticks,
           xticks=x[ticks], xticklabels=['Γ', 'M', 'K', 'Γ'])
    ax.set_title(title, loc='left', fontsize=8, pad=3)


# Row 1: collective modes of EC, SS(K), dWC
largest = max(max(p) for panel in data.values() for p in panel['positive_poles_mRy'] if p)
ymax1 = 30.   # clips one EC gapped pole at K
titles = dict(EC='EC', SS='SS(K)', dWC='dWC')
dist = dict(EC=.25, SS=.365, dWC=.5)
for i, (ax, label) in enumerate(zip(axes[0], LABELS)):
    panel = data[label]
    x, lines = np.array(panel['path_distance']), np.array(panel['guide_mRy'])
    for xp, poles in zip(x, panel['positive_poles_mRy']):
        ax.plot(np.full(len(poles), xp), poles, '.', color='.6', ms=1.8, zorder=1)
    for j in range(panel['zero_count']):
        ax.plot(x, lines[:, j], marker='o', ls='-', color=redblue.PHASE_COLORS[label], ms=1.25, lw=.7, zorder=3)
    frame(ax, x, panel['path_ticks'], ymax1, np.arange(0, ymax1+1, 10), f'({"abc"[i]}) {titles[label]}')
    ax.text(1, 1.02, rf'$d/a={dist[label]:g}$', transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5)
    if i:
        ax.tick_params(labelleft=False)

# Row 2: probe-resolved SS(K) modes
x, guide, ticks = np.array(meta['path_distance']), np.array(meta['guide_mRy']), meta['path_ticks']
from matplotlib.colors import ListedColormap
ramp = ListedColormap(plt.get_cmap('magma')(np.linspace(.90, .10, 256)), name='magma_r_trunc')   # residue colour ramp
EDGE_MIN = .15
WMAX = 1.0
norm = Normalize(0, WMAX, clip=True)
ymax2 = 17.5
for k, (ax, (c, label)) in enumerate(zip(axes[1], CH)):
    for j in range(guide.shape[1]):
        ax.plot(x, guide[:, j], ls='-', color='.72', lw=.6, zorder=2)
    for i in range(29):
        xi = np.full(len(E[i]), x[i+1])
        ax.plot(xi, E[i], '.', color='.6', ms=1.8, zorder=1)
        w = W[c][i]
        ax.scatter(xi, E[i], s=1.0+11*np.minimum(w/WMAX, 1), c=w, cmap=ramp, norm=norm,
                   edgecolors='.2', linewidths=np.where(w >= EDGE_MIN, .15, 0.), zorder=3)
    frame(ax, x, ticks, ymax2, [0, 5, 10, 15], f'({"def"[k]}) {label}')
    if k:
        ax.tick_params(labelleft=False)
for ax in axes[:, 0]:
    ax.set_ylabel(r'$\hbar\omega$ (mRy)', labelpad=3)
bb = axes[1, 2].get_position()
rect = [bb.x1*FW-.55, bb.y1*FH+.115, .55, .035]   # above (f), right-aligned, as in Fig. 4(e)
cb = horizontal_colorbar(fig, ScalarMappable(norm=norm, cmap=ramp), rect, [0, .5, 1], 'Weight')
redblue.arial_kpoints(fig)
out = REPO/'output'/'Fig5.pdf'
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=600)
print(out)
