"""Fig. 3: thermodynamic criterion for the SS at lambda=1.5, m_h/m_e=0.5 (factorized gate kernel, D/a=20).

(a) mu_cr - xi_X(K) from the TDHFB pair sector of the dWC versus d/a (line), compared with Delta_X from the
    HFB SS(K), the x -> 0 slope of [E_SS(x) - E_dWC]/x (crosses).
(b) TDHFB pair-removal spectrum mu_cr - xi_X(P) of the dWC along Gamma-M-K-Gamma at several d/a, 2 mu_X = mu_cr.

Data (data/):
  tdhfb_dwc_pair_spectra.json  per d/a: TDHFB pair spectrum of the dWC on the N=18 path ('pair'[q]['removal_cr'], mRy)
  hfb_delta_x.json             per d/a: Delta_X from the HFB SS(K) energies (field 'Delta_X', mRy)
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / 'data'
sys.path.insert(0, str(REPO / 'common'))
import manuscript_style, redblue
from redblue import PURPLE, RED, PHASE_FILL, tint

manuscript_style.use()
S = {round(v['d'], 4): v for v in json.load(open(DATA / 'tdhfb_dwc_pair_spectra.json'))}
D_SE, D_X = 0.351, 0.383   # EC-SS and SS-dWC boundaries along this cut (phase diagram, HFB Delta_X = 0)


N = 18
PATH = ([[i, 0] for i in range(N // 2 + 1)] + [[N // 2 - j, 2 * j] for j in range(1, N // 6 + 1)]
        + [[i, i] for i in range(N // 3 - 1, -1, -1)])
bvec = np.array([[1.0, -1 / np.sqrt(3)], [1.0, 1 / np.sqrt(3)]])
pts = np.array([np.array(q) / N @ bvec for q in PATH])
XP = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
DB = 0.385

fig, (a, b) = plt.subplots(1, 2, figsize=(3.375, 1.95))
fig.subplots_adjust(left=.13, right=.915, bottom=.2, top=.96, wspace=.45)

# (a) criterion vs d/a: TDHF at K and HFB Delta_X
xmax = 0.6
for lo, hi, ph in [(0.33, D_SE, 'EC'), (D_SE, D_X, 'SS'), (D_X, xmax, 'dWC')]:
    a.axvspan(lo, hi, color=PHASE_FILL[ph], lw=0, zorder=0, alpha=.55)
ds = [d for d in sorted(S) if d <= xmax and S[d]['pair'].get('[6, 6]')]
a.plot(ds, [S[d]['pair']['[6, 6]']['removal_cr'][0] for d in ds], '-o', color=PURPLE, lw=.9, ms=1.8,
       label=r'$\mu_{\rm cr}-\xi_X(\mathrm{K})$, TDHFB', zorder=3)
dh = ds                                            # an HFB fit at every TDHF separation
SF = {r['d']: r['Delta_X'] for r in json.load(open(DATA / 'hfb_delta_x.json'))['rows']}
CROSS = [SF[d] for d in dh]
a.plot(dh, CROSS, 'x', color='k', ms=3.2, mew=.7, label=r'slope of $\mathcal{E}_{\rm SS}(x)$, HFB', zorder=4)
a.axhline(0, color='k', ls='--', lw=.45)
a.set(xlim=(0.34, xmax), ylim=(-8, 29), xticks=[0.4, 0.5, 0.6], yticks=[0, 10, 20])
a.set_xlabel(r'$d/a$', labelpad=1)
a.set_ylabel(r'$\Delta_X$ (mRy)', labelpad=2)
a.legend(loc='upper left', fontsize=6.3, handlelength=1.4, handletextpad=.4, borderpad=.25, labelspacing=.25,
         frameon=True, facecolor='white', edgecolor='none', framealpha=1)
a.text((D_SE + D_X) / 2, 0.45, 'SS', transform=a.get_xaxis_transform(), color=PURPLE, fontsize=7, ha='center', va='center')
a.text(0.52, 0.1, 'dWC', transform=a.get_xaxis_transform(), color=RED, fontsize=7, ha='center', va='bottom')

# (b) TDHF pair-removal spectrum along the path, several d
DBS = [d for d in (0.365, 0.375, 0.385, 0.4) if all(S[d]['pair'].get(str(q)) for q in PATH)]
for d in DBS:
    col = tint(PURPLE, 0.6 * (d - 0.365) / (D_X - 0.365)) if d < D_X else tint(RED, 0.55 * (0.4 - d) / (0.4 - D_X))
    y = [S[d]['pair'][str(q)]['removal_cr'][0] for q in PATH]
    b.plot(XP, y, '-o', color=col, lw=.8, ms=1.4, zorder=3)
    b.text(XP[-1] * 1.02, y[-1], f'{d:.3f}', color=col, fontsize=6.3, va='center', ha='left', clip_on=False)
# separations without the full path: Gamma, M, K only
IDX = {'[0, 0]': [0, len(PATH) - 1], '[9, 0]': [9], '[6, 6]': [12]}
for d in (0.365, 0.375, 0.385, 0.4):
    if d in DBS: continue
    col = tint(PURPLE, 0.6 * (d - 0.365) / (D_X - 0.365)) if d < D_X else tint(RED, 0.55 * (0.4 - d) / (0.4 - D_X))
    xs, ys = [], []
    for q, ii in IDX.items():
        for k in ii: xs.append(XP[k]); ys.append(S[d]['pair'][q]['removal_cr'][0])
    o = np.argsort(xs)
    b.plot(np.array(xs)[o], np.array(ys)[o], ':o', color=col, lw=.6, ms=1.8, zorder=3)
    b.text(XP[-1] * 1.02, ys[1], f'{d:.3f}', color=col, fontsize=6.3, va='center', ha='left', clip_on=False)
b.axhline(0, color='k', ls='--', lw=.45)
for t_ in (XP[9], XP[12]):
    b.axvline(t_, ymax=.86, color='.65', ls='--', lw=.4)
b.set(xlim=(0, XP[-1]), ylim=(-3.8, 5.8), yticks=[-2, 0, 2, 4],
      xticks=[XP[0], XP[9], XP[12], XP[-1]], xticklabels=['Γ', 'M', 'K', 'Γ'])
b.set_ylabel(r'$\hbar\omega$ (mRy)', labelpad=2)
b.text(1.02, 0.97, r'$d/a$', transform=b.transAxes, ha='left', va='top', fontsize=6.3)
b.text(.05, .965, r'$2\mu_X=\mu_{\rm cr}$', transform=b.transAxes, ha='left', va='top', fontsize=7, zorder=5)
for ax in (a, b):
    ax.tick_params(axis='both', length=2.2, pad=2, labelsize=7)
for ax, l in ((a, '(a)'), (b, '(b)')):
    box = ax.get_position()
    fig.text(box.x0 - 0.115, box.y1 + 0.005, l, fontsize=8, ha='left', va='top')
redblue.arial_kpoints(fig)
out = REPO / 'output' / 'Fig3.pdf'
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=600)
print(out)
