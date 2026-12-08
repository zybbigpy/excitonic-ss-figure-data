"""Phase-map cuts for SM Fig. S1, drawn exactly as main-text Fig. 1(b,c).

Same point table (data/phase_diagram_points.csv), cell edges, fill colours, boundary width, panel size
(1.83 x 1.42 in), axis ticks and labels. draw_cut() takes a per-cell colour function so the SM panels can
recolour cells by a quantity.
"""
import sys, csv
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE/'data'
sys.path.insert(0, str(REPO/'common'))
from rs_common import *   # noqa: F401,F403
import panels as _panels, redblue
redblue.patch(_panels)
from panels import axes_inches   # noqa: F401
from matplotlib.patches import Rectangle

PHASE_FILL = redblue.PHASE_FILL
PURPLE, BLUE, RED = redblue.PURPLE, redblue.BLUE, redblue.RED
PW, PH = 1.83, 1.42            # map size of main-text Fig. 1 (in)
XL = (.09, 2.15)

rows = []
for r in csv.DictReader(open(DATA/'phase_diagram_points.csv')):
    rows.append(dict(parameters=dict(lbd=float(r['lambda']), mass_h_over_e=float(r['mh_over_me']), distance_a=float(r['d_over_a'])),
                     phase=r['phase'], figure_class=r['figure_class'], coherence_C2=float(r['coherence_C2'])))
assert len(rows) == 287
pkey = lambda p: (round(p['mass_h_over_e'], 6), round(p['lbd'], 6), round(p['distance_a'], 6))
PD1 = {pkey(r['parameters']): r['figure_class'] for r in rows}   # drawn class of every computed point
FILL = dict(PHASE_FILL, SS_K=PHASE_FILL['SS'], SS_Gamma=redblue.tint(PURPLE, .36), EC_c=PHASE_FILL['EC'], EC_n=redblue.tint(BLUE, .45))
is_ss = lambda ph: ph.startswith('SS')

CUTS = {
    'lam': ('lbd', 1.5, 'distance_a', (.1, 1), (.1, .8), [.2, .4, .6, .8], r'$d/a$', r'$\lambda=1.5$',
            [('dWC', .62, .62), ('EC(c)', .78, .19)]),
    'd': ('distance_a', .365, 'lbd', (0, 3), (0, 3), [0, 1, 2, 3], r'$\lambda$', r'$d/a=0.365$',
          [('dWC', .125, 2.5), ('EC(c)', .95, 2.45), ('SS(K)', .36, 1.0), ('dWC', 1.45, .86)]),
}
SSK_B = (.21, .325)


def _edges_geo(v, lo, hi):
    v = np.asarray(v); return np.r_[lo, np.sqrt(v[1:]*v[:-1]), hi]


def _edges_lin(v, lo, hi):
    v = np.asarray(v); return np.r_[lo, (v[1:]+v[:-1])/2, hi]


DOT = dict(marker='o', ms=1.3, mew=.3, mfc='#303030', mec='#303030')


def draw_cut(fig, ax, cut, letter, color=None, labels=False, dots=False, hatch=None, dot_style=None, title_text=None):
    """color(phase, key) -> face colour (default: main-text phase fill); hatch(phase, key) -> bool."""
    fixed, value, yf, yl, yshow, yt, ylab, title, lab = CUTS[cut]
    rr = [r for r in rows if abs(r['parameters'][fixed]-value) < 1e-10]
    xs = sorted({r['parameters']['mass_h_over_e'] for r in rr}); xe = _edges_geo(xs, *XL)
    cells = []
    for ix, x in enumerate(xs):
        col = sorted((r for r in rr if abs(r['parameters']['mass_h_over_e']-x) < 1e-10), key=lambda r: r['parameters'][yf])
        ye = _edges_lin([r['parameters'][yf] for r in col], *yl)
        for j, r in enumerate(col):
            k_ = pkey(r['parameters'])
            cells.append((xe[ix], xe[ix+1], ye[j], ye[j+1], PD1.get(k_, r['phase']), k_, x, r['parameters'][yf]))
    for x0, x1, y0, y1, ph, k_, *_ in cells:
        fc = color(ph, k_) if color else FILL[ph]
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fc=fc, ec=fc, lw=.35, zorder=0))
        if hatch and hatch(ph, k_):
            ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fc='none', ec='k', lw=0, hatch='//////', zorder=1))
    segs = []
    for i in range(len(cells)):
        xa0, xa1, ya0, ya1, pa = cells[i][:5]
        for j in range(i+1, len(cells)):
            xb0, xb1, yb0, yb1, pb = cells[j][:5]
            if pa == pb: continue
            if np.isclose(xa1, xb0) or np.isclose(xb1, xa0):
                lo, hi = max(ya0, yb0), min(ya1, yb1)
                if hi > lo+1e-12:
                    xv = xa1 if np.isclose(xa1, xb0) else xa0; segs.append([(xv, lo), (xv, hi)])
            if np.isclose(ya1, yb0) or np.isclose(yb1, ya0):
                lo, hi = max(xa0, xb0), min(xa1, xb1)
                if hi > lo*(1+1e-12):
                    yh = ya1 if np.isclose(ya1, yb0) else ya0; segs.append([(lo, yh), (hi, yh)])
    ax.add_collection(LineCollection(segs, colors=OUTLINE, linewidths=.7, zorder=2, capstyle='projecting'))
    ax.set(xscale='log', xlim=XL, ylim=yshow, ylabel=ylab)
    ax.set_xticks([.1, .2, .3, .5, 1, 2], ['0.1', '0.2', '0.3', '0.5', '1', '2'])
    ax.set_yticks(yt); ax.minorticks_off(); ax.tick_params(pad=2)
    ax.yaxis.labelpad = 2; ax.set_xlabel(r'$m_h/m_e$', labelpad=1)
    if labels:
        for name, x0, y0 in lab:
            ax.text(x0, y0, name, ha='center', va='center', fontsize=8, zorder=5)
        if cut == 'lam':
            ax.annotate('SS(K)', xy=SSK_B, xytext=(.15, .47), ha='center', va='center', fontsize=7, zorder=5,
                        arrowprops=dict(arrowstyle='-', color='.25', lw=.5, shrinkA=1, shrinkB=0))
        else:
            ax.text(np.sqrt(.25*1.45), .25, 'SS(Γ)', ha='center', va='center', fontsize=7, zorder=5)
            ax.annotate('EC(n)', xy=(.155, .06), xytext=(.128, .44), ha='center', va='center', fontsize=7, zorder=5,
                        arrowprops=dict(arrowstyle='-|>', color='.2', lw=.6, mutation_scale=5, shrinkA=1.5, shrinkB=0))
    npts = 0
    if dots:
        P = np.array([(xc, yc) for *_, xc, yc in cells if yc <= yshow[1]+1e-9])
        rend = fig.canvas.get_renderer()
        boxes = [t.get_window_extent(rend).expanded(1.15, 1.25) for t in ax.texts]
        disp = ax.transData.transform(P)
        P = P[[not any(bx.contains(*xy) for bx in boxes) for xy in disp]]
        ax.plot(P[:, 0], P[:, 1], ls='none', zorder=4, **(dot_style or DOT))
        npts = len(P)
    panel_title(fig, ax, letter, title if title_text is None else (title_text or None))
    return cells, npts
