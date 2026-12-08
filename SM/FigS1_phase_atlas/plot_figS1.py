"""SM Fig. S1: phase-diagram atlas on the lambda=1.5 (top) and d/a=0.365 (bottom) cuts of main-text Fig. 1(b,c).

Columns: (a,e) phases with every computed point and the SS cells whose TDHFB energy Hessian on Gamma-M-K-Gamma is
not positive definite (hatched); (b,f) coherence C^2 of the ground state; (c,g) relaxed counterflow stiffness rho_s
of every SS cell; (d,h) energy margin Delta E = min(E_normal, E_EC) - E_SS per pair of every SS cell.
Non-SS cells in columns 3 and 4 are light grey. Symmetric gates, D/a=20 (as Fig. 1).

Data (data/):
  phase_diagram_points.csv  phase, drawn class and coherence C^2 = ||rho_eh||_F^2/(N_k nu) at every computed point
  ss_tdhfb_stability.csv    TDHFB Hessian classification of every SS point (17 finite q + Gamma, 40 modes per q)
  ss_stiffness.csv          rho_s = mean eigenvalue of (1/pi) d^2 e/d(aq)^2 (e per pair, twist step 0.02/a)
  ss_branch_energies.csv    HFB energies per pair (Ry) of the SS, normal and EC branches at every SS-candidate point
"""
import csv
from phase_maps import *   # noqa: F401,F403
from matplotlib.colors import LinearSegmentedColormap, Normalize, LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from panels import horizontal_colorbar

# ---- data
fcoh = {pkey(r['parameters']): r['coherence_C2'] for r in rows}
TD = DATA/'ss_tdhfb_stability.csv'
td = {(round(float(r['mass_h_over_e']), 6), round(float(r['lambda_value']), 6), round(float(r['distance_a']), 6)): r
      for r in csv.DictReader(open(TD))}
POSDEF = {'positive_Hessian_path_no_instability_detected_in_returned_modes': True,
          'negative_Hessian_returned_low_modes_real': False, 'certified_complex_instability': False}
_k = lambda r: (round(float(r['mh_over_me']), 6), round(float(r['lambda']), 6), round(float(r['d_over_a']), 6))
rho = {_k(r): float(r['rho_s_mRy']) for r in csv.DictReader(open(DATA/'ss_stiffness.csv'))}
MARGIN, COMP = {}, {}
for r in csv.DictReader(open(DATA/'ss_branch_energies.csv')):
    ss = float(r['E_SS_Ry'])
    d_n, d_ec = (float(r['E_normal_Ry'])-ss)*1e3, (float(r['E_EC_Ry'])-ss)*1e3
    MARGIN[_k(r)] = min(d_n, d_ec); COMP[_k(r)] = 'normal' if d_n < d_ec else 'EC'
unstable = lambda ph, k: is_ss(ph) and not POSDEF[td[k]['classification']]

cmap = LinearSegmentedColormap.from_list('seq', ['#FFFFFF', redblue.tint(PURPLE, .35), PURPLE,
                                                 tuple(.7*np.array(matplotlib.colors.to_rgb(PURPLE)))])
EOPT = 'A'
NORM_C, NORM_R = Normalize(0, 1), Normalize(0, 1.2)
NORM_E = LogNorm(.001, 1, clip=True)
NA = '#E3E3E3'   # not applicable / not computed

# ---- layout (inches): full SM text width (510 pt = 7.06 in)
W = 7.0
pw = 1.53
ph = pw*PH/PW
X0, DX = .40, pw+.12
Y2 = .38
Y1 = Y2 + ph + .40
H = Y1 + ph + .52
fig = plt.figure(figsize=(W, H))
DOTS = dict(marker='o', ms=1.15, mew=0, mfc='#3C3C3C', alpha=.5)
HATCH, HATCH_COL = '////', '#4A3A5C'
matplotlib.rcParams['hatch.linewidth'] = .45
meta = {}
CB = (.46, .035)

for cut, y0, letters, title in [('lam', Y1, 'abcd', r'$\lambda=1.5$'), ('d', Y2, 'efgh', r'$d/a=0.365$')]:
    for col, letter in enumerate(letters):
        x0 = X0 + col*DX
        ax = axes_inches(fig, [x0, y0, pw, ph])
        tt = title if col == 0 else ''
        if col == 0:
            cells, n = draw_cut(fig, ax, cut, letter, labels=True, dots=True, dot_style=DOTS, hatch=unstable, title_text=tt)
            for ln in ax.lines:
                ln.set_zorder(1.5)          # computed points below boundaries, labels and frame
            for pt in ax.patches:
                if pt.get_hatch():
                    pt.set_hatch(HATCH); pt.set_edgecolor(HATCH_COL)
            meta[letter] = dict(cut=cut, quantity='phase', cells=len(cells), dots_drawn=n,
                                ss_cells=sum(is_ss(c[4]) for c in cells),
                                hessian_not_positive_definite=[dict(m=c[6], y=c[7], tdhf=td[c[5]]['classification'])
                                                               for c in cells if unstable(c[4], c[5])])
        elif col == 1:
            cells, _ = draw_cut(fig, ax, cut, letter, color=lambda ph_, k: cmap(NORM_C(fcoh[k])), title_text=tt)
            meta[letter] = dict(cut=cut, quantity='C2')
            sm, ticks, lab = ScalarMappable(norm=NORM_C, cmap=cmap), [0, .5, 1], r'$\mathcal{C}^2$'
        elif col == 2:
            cells, _ = draw_cut(fig, ax, cut, letter, color=lambda ph_, k: cmap(NORM_R(rho[k])) if is_ss(ph_) else NA, title_text=tt)
            R = [rho[c[5]] for c in cells if is_ss(c[4])]
            meta[letter] = dict(cut=cut, quantity='rho_s', ss_cells=len(R), rho_range_mRy=[min(R), max(R)])
            sm, ticks, lab = ScalarMappable(norm=NORM_R, cmap=cmap), [0, .6, 1.2], r'$\rho_s$ (mRy)'
        else:
            cells, _ = draw_cut(fig, ax, cut, letter, color=lambda ph_, k: cmap(NORM_E(MARGIN[k])) if is_ss(ph_) else NA, title_text=tt)
            ss_ = [c for c in cells if is_ss(c[4])]
            assert all(MARGIN[c[5]] > 0 for c in ss_), 'an SS cell is not the lowest branch'
            M = [MARGIN[c[5]] for c in ss_]
            meta[letter] = dict(cut=cut, quantity='Delta_E', ss_cells=len(M), margin_range_mRy=[min(M), max(M)],
                                margin_median_mRy=float(np.median(M)),
                                closest_competitor_counts={s: sum(COMP[c[5]] == s for c in ss_) for s in ('normal', 'EC')},
                                cells=[dict(m=c[6], y=c[7], margin_mRy=MARGIN[c[5]], closest=COMP[c[5]]) for c in ss_])
            sm, ticks, lab = ScalarMappable(norm=NORM_E, cmap=cmap), [.001, .01, .1, 1], r'$\Delta E$ (mRy)'
        if col > 0:
            ax.set_ylabel(''); ax.tick_params(labelleft=False)
            cb = horizontal_colorbar(fig, sm, [x0+pw-CB[0], y0+ph+.118, *CB], ticks, lab)
            cb.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            if col == 3:
                if EOPT == 'A':
                    cb.set_ticks([.001, .01, .1, 1], labels=['0.001', '', '0.1', '1'])
                else:
                    cb.set_ticks([.001, .01, .1, 1], labels=[r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$', '1'])
        if cut == 'lam':
            ax.set_xlabel(''); ax.tick_params(labelbottom=False)

hs = [Patch(fc=FILL['SS_K'], ec=HATCH_COL, lw=0, hatch=HATCH), Line2D([], [], ls='none', **dict(DOTS, ms=2.0)),
      Patch(fc=NA, ec='none')]
fig.legend(hs, ['Hessian not positive definite', 'computed point', 'not supersolid'],
           loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False, fontsize=7,
           handlelength=1.4, handleheight=1.0, columnspacing=1.6, borderaxespad=.2)
redblue.arial_kpoints(fig)

out = REPO/'output'/'FigS1.pdf'
out.parent.mkdir(exist_ok=True)
fig.savefig(out)
plt.close(fig)
print(out)
