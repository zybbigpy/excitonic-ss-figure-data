"""Fig. 4: normal and condensed states at lambda=1.5, m_h/m_e=0.5, d/a=0.365 (factorized gate, D/a=20, 60x60 mesh).

(a-c) HFB quasiparticle bands of SS(K) (nu=0.79), dWC (nu=1) and EC, colored by electron weight, along
Gamma-M-K-Gamma in electron crystal momentum p_e; (d) bands of the metallic dWC (mdWC, Phi=0) at nu=0.79;
(e) quantum-metric trace Tr g of the lowest mdWC electron band with the electron and hole Fermi surfaces.

Data (data/):
  {ss,dwc,ec}_N60/bands_full_mesh.npz  energy_mRy, electron_weight, occupations on the 60x60 k grid; pe_grid maps
                                       storage rows to electron momentum; original_band_index undoes the energy sort
  mdwc/wc_bands.npz                    mdWC electron and hole bands (Ry, relative to mu_e, mu_h) and occupations
  qmetric_N60.{npz,json}               quantum metric g_ij of the lowest mdWC electron band per mesh triangle
"""
import os, sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE/'data'
sys.path.insert(0, str(REPO/'common'))
from panels import *          # noqa: F401,F403
import redblue
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import SymLogNorm, LogNorm
from matplotlib.patches import Polygon
import matplotlib.tri as mtri

MWC_MESH = STATES_MESH = 60
MWC_DIR = DATA/'mdwc'
QMET = DATA/'qmetric_N60'
cmap_w = LinearSegmentedColormap.from_list('hole_to_electron', [redblue.RED, '#BDB8B5', redblue.BLUE])
LOW, HIGH = -200, 200


def band_path(N, B):
    """Gamma -> M -> K -> Gamma on the canonical N x N grid (overrides panels.band_path, which runs Gamma-K-M-Gamma)."""
    nodes = np.array([[0, 0], [N//2, 0], [N//3, N//3], [0, 0]])
    pts, ticks = [], [0]
    for p, q in zip(nodes[:-1], nodes[1:]):
        n = int(np.gcd.reduce(abs(q-p)))
        pts.extend(p+np.arange(n)[:, None]*(q-p)/n)
        ticks.append(len(pts))
    pts.append(nodes[-1]); pts = np.rint(pts).astype(int)
    idx = pts[:, 0] % N*N+pts[:, 1] % N
    cart = pts/N@B
    x = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cart, axis=0), axis=1))]
    return idx, x, np.array(ticks)


def cidx(g, N):
    g = np.asarray(g) % N
    return g[..., 0]*N + g[..., 1]


# ------------------------------------------------------------------ data sets on canonical p grids
def mwc_data():
    z = np.load(MWC_DIR/'wc_bands.npz'); N = int(round(np.sqrt(len(z['grid']))))
    assert N == MWC_MESH and np.array_equal(cidx(z['grid'], N), np.arange(N*N))
    minus = cidx(-z['grid'], N)
    ev = -z['hole'][minus][:, ::-1]                       # valence-electron energy at k, rel. to its Fermi level
    fv = 1-z['hole_occupations'][minus][:, ::-1]
    E = 1000*np.concatenate([z['electron'], ev], 1)
    Wt = np.concatenate([np.ones_like(z['electron']), np.zeros_like(ev)], 1)
    occ = np.concatenate([z['electron_occupations'], fv], 1)
    return dict(E=E, W=Wt, occ=occ, N=N, bvec=z['bvec'], electron=1000*z['electron'], hole=1000*z['hole'], raw=z)


def spectrum(ax, d):
    N = d['N']; si0, sx, st = band_path(N, d['bvec'])
    si = si0                                   # rows of the canonical grid (i*N+j), checked below
    se, sw, occ = d['E'], d['W'], d['occ']
    vmax, cmin = se[occ > .5].max(), se[occ < .5].min()
    if cmin > vmax: ax.axhspan(vmax, cmin, color='#EEEBF1', zorder=0, lw=0)
    for t in st[1:-1]: ax.axvline(sx[t], color='.88', lw=.45, zorder=0)
    ax.axhline(0, color='.6', ls=(0, (3, 2)), lw=.5, zorder=1)
    lc = None
    for n in range(se.shape[1]):
        y = se[si, n]
        if y.max() < LOW or y.min() > HIGH: continue
        p = np.c_[sx, y]
        lc = LineCollection(np.stack([p[:-1], p[1:]], axis=1), cmap=cmap_w, norm=Normalize(0, 1),
                            linewidth=.75, zorder=2, capstyle='round')
        lc.set_array((sw[si, n][:-1]+sw[si, n][1:])/2); ax.add_collection(lc)
    ax.set(xlim=(0, sx[-1]), ylim=(LOW, HIGH), xticks=sx[st], xticklabels=['Γ', 'M', 'K', 'Γ'],
           yticks=[-200, -100, 0, 100, 200])
    ax.tick_params(labelsize=7, pad=2, length=2.2)
    return lc, dict(gap_mRy=float(cmin-vmax) if cmin > vmax else 0., path_points=len(si))


def generic_data(case):
    """60x60 band files: storage rows = k grid, pe_grid = electron momentum."""
    z = np.load(DATA/f'{case}_N{STATES_MESH}/bands_full_mesh.npz')
    N = int(round(np.sqrt(len(z['grid'])))); assert N == STATES_MESH
    at = np.empty(N*N, int); at[cidx(z['pe_grid'], N)] = np.arange(N*N)     # p_e -> storage row
    E, W_, occ = z['energy_mRy'], z['electron_weight'], z['occupations']
    if case == 'dwc':
        # Phi=0: electron and valence blocks do not mix. Undo the global energy sort so lines follow
        # each block and electron/hole crossings stay crossings (as plot_states.py by_block).
        back = np.argsort(z['original_band_index'], axis=1)
        E, W_, occ = (np.take_along_axis(a_, back, axis=1) for a_ in (E, W_, occ))
        assert np.all((W_ < 1e-12) | (W_ > 1-1e-12))
    return dict(E=E[at], W=W_[at], occ=occ[at], N=N, bvec=z['bvec'])


mwc = mwc_data()
dwc, ec, ss = generic_data('dwc'), generic_data('ec'), generic_data('ss')

# ------------------------------------------------------------------ BZ helpers (mWC mesh)
B = mwc['bvec']; N = mwc['N']
canon = np.array([(i, j) for i in range(N) for j in range(N)])
near = np.array([[1, 0], [0, 1], [1, -1], [-1, 0], [0, -1], [-1, 1]])@B
near = near[np.argsort(np.arctan2(near[:, 1], near[:, 0]))]
BZ = np.array([np.linalg.solve(near[[i, (i+1) % 6]], (near[[i, (i+1) % 6]]**2).sum(axis=1)/2) for i in range(6)])
tiles = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)])
pts = np.concatenate([(canon/N+t)@B for t in tiles])
tri = mtri.Triangulation(pts[:, 0], pts[:, 1])
Kpt = (B[0]+B[1])/3
LIM = 2.95


def bz_axes(ax):
    patch = Polygon(BZ, closed=True, fc='none', ec='.62', lw=.6, zorder=4); ax.add_patch(patch)
    ax.set(xlim=(-LIM, LIM), ylim=(-LIM, LIM), xticks=[-2, 0, 2], yticks=[-2, 0, 2],
           xlabel=r'$k_xa$', ylabel=r'$k_ya$')
    ax.set_aspect('equal'); ax.tick_params(labelsize=7, pad=2, length=2.2)
    ax.xaxis.labelpad = 1; ax.yaxis.labelpad = 0
    return patch


def contour(ax, values, col, patch, fill=True, lw=.95, ls='solid'):
    if fill:
        f = ax.tricontourf(tri, np.tile(values, len(tiles)), levels=[0, values.max()+1], colors=[col], alpha=.10, zorder=0)
        f.set_clip_path(patch)
    c = ax.tricontour(tri, np.tile(values, len(tiles)), levels=[0], colors=[col], linewidths=lw, linestyles=[ls], zorder=3)
    c.set_clip_path(patch)


style.use()
W = 7.0
PM = 1.50                                     # square map, same height as the band panels (v9)
PB_H = PM                                     # band-panel height = map height: panels aligned top and bottom (v9)
XB0, GB = .47, .08                            # first band panel (room for E-mu label), gap between band panels
XM = W-.42-PM                                 # map at the right; its k_y labels sit on the right
PB_W = (XM-.22-XB0-3*GB)/4
Y0 = .33
H = Y0+PB_H+.30
fig = plt.figure(figsize=(W, H))
pos = {'c': (XM, Y0+PB_H-PM, PM, PM)}           # map top aligned with the band panels
for i, k in enumerate('defa'):                  # SS(K), dWC, EC, mdWC bands
    pos[k] = (XB0+i*(PB_W+GB), Y0, PB_W, PB_H)
ax = {k: axes_inches(fig, list(v)) for k, v in pos.items()}
titles = {'d': r'(a) SS(K), $\mathsf{\nu}=0.79$', 'e': r'(b) dWC, $\mathsf{\nu}=1$', 'f': r'(c) EC',
          'a': r'(d) mdWC', 'c': r'(e) mdWC $\mathrm{Tr}\,g$'}
meta = {}
for k, d in [('a', mwc), ('d', ss), ('e', dwc), ('f', ec)]:
    lc, meta[k] = spectrum(ax[k], d)
    ax[k].set_xlabel(r'$\mathbf{p}_e$', labelpad=2.5)   # electron crystal momentum
    if k == 'd': ax[k].set_ylabel(r'$E-\mu$ (mRy)', labelpad=1)
    else: ax[k].tick_params(labelleft=False)
for k in 'cadef':
    ax[k].set_title(titles[k], fontsize=8, pad=3, loc='left')

# (b) Fermi contours: electron at k, hole at physical hole momentum (C3 data: hole rows are p_h)
crossing = {}
for name, arr in [('electron', mwc['electron']), ('hole', mwc['hole'])]:
    crossing[name] = [n for n in range(min(arr.shape[1], 8)) if arr[:, n].min() < 0 < arr[:, n].max()]

# (e) quantum-metric trace per mesh triangle (same triangles as the Omega map of v15)
qz = np.load(QMET.with_suffix('.npz')); qj = json.loads(QMET.with_suffix('.json').read_text())
assert np.allclose(qz['bvec'], B) and int(qj['mesh']) == N
pe = qz['pe_grid']
up = np.stack([pe, pe+[1, 0], pe+[0, 1]], 1)/N
dn = np.stack([pe+[1, 0], pe+[1, 1], pe+[0, 1]], 1)/N
trg = {k: qz[f'g_{k}_nb1'][:, 0] + qz[f'g_{k}_nb1'][:, 2] for k in ('up', 'down')}
polys, vals = [], []
for t in tiles:
    for tf, tv in [(up, trg['up']), (dn, trg['down'])]:
        polys.append((tf+t)@B); vals.append(tv)
polys = np.concatenate(polys); vals = np.concatenate(vals)
area_bz = abs(B[0, 0]*B[1, 1]-B[0, 1]*B[1, 0])
spread_I = float(np.r_[trg['up'], trg['down']].sum()*qz['area_triangle']/area_bz)   # BZ average of Tr g = Wannier Omega_I (a^2)
pc_patch = bz_axes(ax['c'])
ax['c'].tick_params(labelleft=False, labelright=True)
ax['c'].yaxis.set_label_position('right'); ax['c'].yaxis.labelpad = 2
TMIN, TMAX = .1, 100.                                # data (N60): 0.132 <= Tr g/a^2 <= 49.6; Gamma peak is resolution-limited
assert TMIN <= vals.min() and vals.max() <= TMAX, (vals.min(), vals.max())
norm = LogNorm(vmin=TMIN, vmax=TMAX)
cmap_om = LinearSegmentedColormap.from_list('trg', [(0, 'white'), (.45, redblue.tint(redblue.PURPLE, .55)), (1, redblue.PURPLE)])
pc = PolyCollection(polys, array=vals, cmap=cmap_om, norm=norm, edgecolors='face', linewidths=.05,
                    zorder=1, rasterized=True)
pc.set_clip_path(pc_patch); ax['c'].add_collection(pc)
FS_COL = dict(electron=redblue.BLUE, hole=redblue.RED)
for name, arr, ls in [('electron', mwc['electron'], 'solid'), ('hole', mwc['hole'], (0, (2.2, 1.4)))]:
    for n in crossing[name]:
        contour(ax['c'], arr[:, n], FS_COL[name], pc_patch, fill=False, lw=.8, ls=ls)
ax['c'].legend(handles=[Line2D([], [], color=FS_COL['electron'], lw=.8, label='electron FS'),
                        Line2D([], [], color=FS_COL['hole'], lw=.8, ls=(0, (2.2, 1.4)), label='hole FS')],
               loc='lower center', ncol=2, fontsize=6.3, frameon=False, handlelength=1.6,
               columnspacing=.8, handletextpad=.4, borderaxespad=.15)

for k in 'c':
    ax[k].plot(*Kpt, '.', color='.25', ms=2, zorder=6)
    ax[k].text(Kpt[0]+.1, .2, 'K', fontsize=7, ha='left', va='center', zorder=9)
    ax[k].plot(*-Kpt, '.', color='.25', ms=2, zorder=6)
    ax[k].text(-Kpt[0]-.1, .2, 'K′', fontsize=7, ha='right', va='center', zorder=9)


KEY_Y = .10                                   # bar bottom above the axes: level with the panel titles (titles end 0.86 in from the left, key starts 0.91 in)
KEY_W = .40                                   # one size for every colour key


def key_above(axis, mappable, ticks, labels, title, width=KEY_W, title_right=False):
    """Horizontal key above the upper-right corner, ticks below the bar, title above (Fig. 3 style)."""
    box = axis.get_position()
    cax = axes_inches(fig, [box.x1*W-width, box.y1*H+KEY_Y, width, .035])
    cb = fig.colorbar(mappable, cax=cax, orientation='horizontal', ticks=ticks)
    cb.ax.set_xticklabels(labels); cb.ax.tick_params(labelsize=6, length=1., width=.35, pad=.8)
    cb.outline.set_linewidth(.4)
    tx, ha = ((box.x1*W)/W, 'right') if title_right else ((box.x1*W-width/2)/W, 'center')   # right-aligned keeps a long title inside the page
    fig.text(tx, (box.y1*H+KEY_Y+.035+.015)/H, title, fontsize=6.5, ha=ha, va='bottom')
    return cb


ot = [.1, 1, 10]                                     # bar ends at 100 (unlabeled): four labels crowd a 0.40 in key
cbo = key_above(ax['c'], pc, ot, ['0.1', '1', '10'], r'$\mathrm{Tr}\,g/a^2$')
cbo.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
key_above(ax['a'], lc, [0, 1], ['0', '1'], 'Electron weight')   # above the last band panel, (d), title centred on the bar; nu=0.79 is in the caption

redblue.arial_kpoints(fig)
out = REPO/'output'/'Fig4.pdf'
out.parent.mkdir(exist_ok=True)
fig.savefig(out)
plt.close(fig)
print(out)
