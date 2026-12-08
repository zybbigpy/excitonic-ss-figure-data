"""SM Fig. S2: criterion boundary versus energy boundary near the dWC edge of Fig. 1(b) (lambda = 1.5).

(a) Delta_X versus d/a for several m_h/m_e: TDHFB of the dWC (lines) and HFB of the SS(K) (squares).
(b) d/a at Delta_X = 0 versus m_h/m_e, with the SS|dWC and EC|dWC brackets of the Fig. 1(b) grid.

Method A (dWC only):  Delta_X^A = mu_cr - max_P xi_X(P),  xi_X(P) = 2 mu_mid - hbar omega^rem_P(mu_mid)
Method B (HFB SS at nu = 1-x):  Delta_X^B = s(0+),  s(x) = [e(x) - e_dWC]/x

Data (data/):
  dwc_scan/scf_*.json       dWC HFB at each (m_h/m_e, d/a): mu_cr, mu_mid, xi_N, ...  (mRy)
  dwc_scan/pair_*_q*.json   TDHFB pair-sector poles of the dWC at q = Gamma, M, K (omega_Ry, metric_norms)
  dwc_tdhfb_mh0.5.json      TDHFB pair spectra of the dWC at m_h/m_e = 0.5 (d/a scan)
  hfb_ss_energies.json      HFB SS energies e(x) at vacancy fractions x and their slope analysis ('analysis')
The printed table lists both methods at every point.
"""
import sys, json, glob
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO/'common'))
from rs_common import *   # noqa: F401,F403  main-text style (Arial, 8 pt)
import panels as _panels, redblue
redblue.patch(_panels)
from panels import axes_inches
from redblue import BLUE, RED, PURPLE, tint
PHASE_FILL = redblue.PHASE_FILL
HERE = Path(__file__).resolve().parent   # rs_common also defines HERE
DATA = HERE/'data'
QN = {(0, 0): 'Γ', (9, 0): 'M', (6, 6): 'K'}
# Fig. 1(b) grid (lambda = 1.5): last non-dWC point, first dWC point, phase below
BRACKET = {0.1: (0.25, 0.30, 'SS'), 0.15: (0.30, 0.35, 'SS'), 0.2: (0.35, 0.365, 'SS'), 0.3: (0.365, 0.40, 'SS'), 0.4: (0.365, 0.40, 'SS'),
           0.5: (0.38, 0.385, 'SS'), 0.65: (0.365, 0.40, 'SS'), 0.8: (0.365, 0.40, 'EC'), 1.0: (0.365, 0.40, 'EC')}

# ---------------------------------------------------------------- method A
rowsA = {}
for f in sorted(glob.glob(str(DATA / 'dwc_scan/scf_*.json'))):
    s = json.load(open(f)); m, d = s['m'], s['d']
    r = dict(m=m, d=d, mu_cr=s['mu_cr_direct_mRy'], xi_N=s['xi_N_mRy'], muX_mid=s['muX_mid_mRy'], Delta_N=s['Delta_N_mRy'],
             dE_archive=s['energy_minus_archive_Ry'], k_top_e=s['k_top_e'], k_bottom_h=s['k_bottom_h'], xiX={}, xiXp={}, closed={}, yweight={})
    stem = Path(f).stem.replace('scf_', 'pair_')
    for qv, q in QN.items():
        g = DATA / f'dwc_scan/{stem}_q{qv[0]}_{qv[1]}.json'
        if not g.exists(): continue
        x = json.load(open(g))
        if x.get('unstable'):
            r['closed'][q] = dict(hessian_max_mRy=1e3 * x['hessian_max_over_shift_Ry'], at_shift_mRy=x['shift_at_max_mRy']); continue
        om = 1e3 * np.array(x['omega_Ry']); nm = np.array(x['metric_norms']); pw = np.array(x['positive_metric_weight'])
        rem = om[nm > 0]; add = -om[nm < 0]
        if len(rem): r['xiX'][q] = r['muX_mid'] - rem.min(); r['yweight'][q] = float(1 - pw[nm > 0][np.argmin(rem)])
        if len(add): r['xiXp'][q] = r['muX_mid'] + add.min()
    if r['xiX']:
        P = max(r['xiX'], key=r['xiX'].get)
        r.update(P=P, xi_X=r['xiX'][P], E_b=r['xiX'][P] - r['xi_N'], Delta_X=r['mu_cr'] - r['xiX'][P], DX={q: r['mu_cr'] - v for q, v in r['xiX'].items()})
    rowsA[(m, d)] = r

# m_h/m_e = 0.5: TDHFB results of the d/a scan, same quantities
for t in json.load(open(DATA / 'dwc_tdhfb_mh0.5.json')):
    if not 0.36 <= t['d'] <= 0.4: continue
    rem = {q: v['removal_cr'][0] for q, v in t['pair'].items() if v.get('removal_cr')}
    if not rem: continue
    q = min(rem, key=rem.get); P = QN[tuple(json.loads(q))] if tuple(json.loads(q)) in QN else 'K'
    rowsA[(0.5, t['d'])] = dict(m=0.5, d=t['d'], mu_cr=t['mu_cr_direct'], xi_N=None, Delta_N=None, xi_X=t['mu_cr_direct'] - rem[q], E_b=None,
                                Delta_X=rem[q], P=P, closed={}, DX={})

# ---------------------------------------------------------------- method B
hfb = json.load(open(DATA / 'hfb_ss_energies.json'))
rowsB = {(r['m'], r['d']): r for r in hfb['analysis']['K'] if 'Delta_X_mRy' in r}


def zero(ds, ys):
    """d at which y changes sign (linear between the bracketing pair); None if no sign change."""
    ds, ys = np.array(ds), np.array(ys); o = np.argsort(ds); ds, ys = ds[o], ys[o]
    for i in range(len(ds) - 1):
        if ys[i] < 0 <= ys[i + 1]:
            return float(ds[i] - ys[i] * (ds[i + 1] - ds[i]) / (ys[i + 1] - ys[i])), (float(ds[i]), float(ds[i + 1]))
    return None, None


table, bound = [], []
masses = sorted({k[0] for k in rowsA} | {k[0] for k in rowsB if k[0] in BRACKET})
for m in masses:
    dA = sorted(d for (mm, d) in rowsA if mm == m and 'Delta_X' in rowsA[(mm, d)])
    dB = sorted(d for (mm, d) in rowsB if mm == m and 0.2 <= d <= 0.45 and rowsB[(mm, d)]['x_min'] <= 0.031)
    for d in sorted(set(dA) | set(dB)):
        a, b = rowsA.get((m, d)), rowsB.get((m, d))
        table.append(dict(m=m, d=d,
                          **({k + '_A': a[k] for k in ('mu_cr', 'xi_N', 'Delta_N', 'xi_X', 'E_b', 'Delta_X', 'P')} if a and 'Delta_X' in a else {}),
                          closed_A=(list(a['closed']) if a else None),
                          **({'xi_X_B': b['xi_X_mRy'], 'Delta_X_B': b['Delta_X_mRy'], 'mu_cr_B': b['mu_cr_mRy'], 'Delta_X_B_lin3': b.get('Delta_X_linear3_mRy'),
                              'reference_B': b['reference'], 'Delta_X_B_Gref': b.get('Delta_X_normal_reference_mRy'), 'eK_minus_eG_uRy': (1e3 * b['e_normalK_minus_normal_mRy'] if b.get('e_normalK_minus_normal_mRy') is not None else None),
                              's_min_B': b['s_min_mRy'], 'x_at_s_min': b['x_at_s_min'], 'x_min_B': b['x_min'], 'n_fit_B': b['n_fit']} if b and d in dB else {})))
    zA, brA = zero(dA, [rowsA[(m, d)]['Delta_X'] for d in dA]) if len(dA) > 1 else (None, None)
    zB, brB = zero(dB, [rowsB[(m, d)]['Delta_X_mRy'] for d in dB]) if len(dB) > 1 else (None, None)
    zE, brE = zero(dB, [min(rowsB[(m, d)]['Delta_X_mRy'], rowsB[(m, d)]['s_min_mRy']) for d in dB]) if len(dB) > 1 else (None, None)
    bound.append(dict(m=m, d_X_A=zA, bracket_A=brA, d_X_B=zB, bracket_B=brB, d_E=zE, bracket_E=brE, map_bracket=BRACKET.get(m)))

f = lambda v, w=8, p=2: (f'{v:{w}.{p}f}' if isinstance(v, (int, float)) else ' ' * (w - 1) + '-')
print('   m      d |   mu_cr^A   xi_X^A  DX^A  P | mu_cr^B    xi_X^B   DX^B   smin  x(smin) | dxi_X    dDX  dDX(Gamma-rep ref)  eK-eG(uRy)')
for t in table:
    print(f"{t['m']:5g} {t['d']:6g} | {f(t.get('mu_cr_A'))} {f(t.get('xi_X_A'))} {f(t.get('Delta_X_A'), 6)} {t.get('P_A', '-'):>2} | "
          f"{f(t.get('mu_cr_B'))} {f(t.get('xi_X_B'))} {f(t.get('Delta_X_B'), 6)} {f(t.get('s_min_B'), 6)} {f(t.get('x_at_s_min'), 6, 3)} | "
          f"{f(t['xi_X_A'] - t['xi_X_B'], 6) if 'xi_X_A' in t and 'xi_X_B' in t else '     -'} "
          f"{f(t['Delta_X_A'] - t['Delta_X_B'], 6) if 'Delta_X_A' in t and 'Delta_X_B' in t else '     -'} "
          f"{f(t['Delta_X_A'] - t['Delta_X_B_Gref'], 6) if 'Delta_X_A' in t and t.get('Delta_X_B_Gref') is not None else '     -'}        {f(t.get('eK_minus_eG_uRy'), 6)}  {','.join(t['closed_A'] or [])}")
print('   m   d_X^A   d_X^B    d_E   map bracket')
for b in bound:
    print(f"{b['m']:5g} {f(b['d_X_A'], 7, 4)} {f(b['d_X_B'], 7, 4)} {f(b['d_E'], 7, 4)}   {b['map_bracket']}")

# ---------------------------------------------------------------- figure
W, H = 4.85, 2.05
fig = plt.figure(figsize=(W, H))
ax = [axes_inches(fig, [.52, .36, 1.83, 1.42]), axes_inches(fig, [2.92, .36, 1.83, 1.42])]
a = ax[1]   # boundary panel on the right, (b)
for b in bound:
    m = b['m']; br = b['map_bracket']
    if br:
        a.plot([m, m], br[:2], '-', color=PHASE_FILL['SS' if br[2] == 'SS' else 'EC'], lw=4.5, solid_capstyle='butt', zorder=1,
               label={'SS': 'Fig. 1(b): SS | dWC', 'EC': 'Fig. 1(b): EC | dWC'}[br[2]] if m in (0.1, 0.8) else None)
sel = [b for b in bound if b['d_X_A'] is not None]
a.plot([b['m'] for b in sel], [b['d_X_A'] for b in sel], 'o-', color=PURPLE, ms=3.2, lw=0.9, label=r'TDHFB $\xi_X(\mathrm{K})$', zorder=3)
sel = [b for b in bound if b['d_X_B'] is not None]
a.plot([b['m'] for b in sel], [b['d_X_B'] for b in sel], 's', color='k', ms=4.8, mfc='none', mew=0.8, label=r'HFB $\mathcal{E}_{\mathrm{SS}}(x)$', zorder=4)
a.set_xscale('log'); a.set_xticks([0.1, 0.2, 0.5, 1.0]); a.set_xticklabels(['0.1', '0.2', '0.5', '1']); a.minorticks_off()
a.set_xlabel(r'$m_h/m_e$'); a.set_ylabel(r'$d/a$ at $\Delta_X=0$'); a.set_xlim(0.085, 1.2); a.set_ylim(0.24, 0.41)
a.legend(loc='lower right', frameon=False, fontsize=6.5, handlelength=1.5, borderaxespad=0.2)
a = ax[0]   # Delta_X panel on the left, (a)
a.axhline(0, color='k', lw=0.6)
SHOW_B = [0.1, 0.15, 0.2, 0.5, 1.0]   # (a) shows five of the nine masses; 0.3, 0.4, 0.65, 0.8 overlap 0.5 and 1 (all nine are in (b))
_pu = np.array(matplotlib.colors.to_rgb(PURPLE))
cols = [tuple(1-(1-_pu)*(1-t)) if t >= 0 else tuple(_pu*(1+t)) for t in np.linspace(.6, -.45, len(SHOW_B))]   # light (small m) -> dark purple
for m, c in zip(SHOW_B, cols):
    TB = [t for t in table if t['m'] == m and 'Delta_X_B' in t]
    lo, hi = min(t['d'] for t in TB), max(t['d'] for t in TB)
    T = [t for t in table if t['m'] == m and 'Delta_X_A' in t and lo-1e-9 <= t['d'] <= hi+1e-9]   # TDHFB over the HFB range
    a.plot([t['d'] for t in T], [t['Delta_X_A'] for t in T], '-', color=c, lw=0.9, label=f'{m:g}')
    a.plot([t['d'] for t in TB], [t['Delta_X_B'] for t in TB], 's', color=c, ms=3.4, mfc='none', mew=0.7)
a.set_xlabel(r'$d/a$'); a.set_ylabel(r'$\Delta_X$ (mRy)'); a.set_ylim(-7.2, 4.2); a.set_yticks([-6, -3, 0, 3]); a.set_xlim(.24, .41)
a.legend(title=r'$m_h/m_e$', loc='lower right', frameon=False, fontsize=6.5, ncol=1, handlelength=1.0, columnspacing=0.6, title_fontsize=6.5, borderaxespad=0.2, labelspacing=0.25)
for x, l in zip(ax, 'ab'):
    x.tick_params(pad=2); panel_title(fig, x, l)
redblue.arial_kpoints(fig)
out = REPO/'output'/'FigS2.pdf'
out.parent.mkdir(exist_ok=True)
fig.savefig(out); plt.close(fig)
print(out)
