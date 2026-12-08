"""SM Fig. S8: Berry curvature of the lowest mdWC electron band (a: lambda=0.25, nu=0.905; b: lambda=1.5, nu=0.79),
minimum eigenvalue s_min of the TDHFB energy Hessian of the SS(K) over the Brillouin zone (c), and k-mesh
convergence of the SS(K) energy gain for N_G = 37 and 61 (d). Factorized gate D/a=20, m_h/m_e=0.5, d/a=0.365.
Omega is evaluated per triangle of the 60x60 mesh from link variables (no interpolation), in units of a^2,
with the electron (solid) and hole (dashed) Fermi contours of the same mdWC.

Data (data/):
  ssgamma_point/, ssk_point/  berry_N60.{npz,json} (Omega per mesh triangle) and mdwc/wc_bands.npz (Fermi surfaces)
  hessian_bz_N30.npz, hessian_bz_summary.json   s_min(q) of the SS(K) on the 30x30 mesh
  convergence_checks.json     Delta E versus 1/N^2 for N = 18, 30, 60 and N_G = 37, 61 (field "representative")
"""
import sys
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO/'common'))
from panels import *   # noqa: F401,F403
import panels as _panels, redblue
redblue.patch(_panels)
from panels import axes_inches, horizontal_colorbar
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon
from matplotlib.colors import SymLogNorm, TwoSlopeNorm
import matplotlib.tri as mtri

PURPLE, BLUE, RED = redblue.PURPLE, redblue.BLUE, redblue.RED
CASES = [dict(key='a', tag=r'$\lambda=0.25$, $\mathsf{\nu}=0.905$', dir=HERE/'data'/'ssgamma_point', berry='berry_N60'),
         dict(key='b', tag=r'$\lambda=1.5$, $\mathsf{\nu}=0.79$', dir=HERE/'data'/'ssk_point', berry='berry_N60')]
CHK = HERE/'data'/'convergence_checks.json'
HES = HERE/'data'
rec = json.loads(CHK.read_text())['representative']
hz = np.load(HES/'hessian_bz_N30.npz')
hs = json.loads((HES/'hessian_bz_summary.json').read_text())


def cidx(g, N):
    g = np.asarray(g) % N
    return g[..., 0]*N + g[..., 1]


def bz_hexagon(B):
    near = np.array([[1, 0], [0, 1], [1, -1], [-1, 0], [0, -1], [-1, 1]])@B
    near = near[np.argsort(np.arctan2(near[:, 1], near[:, 0]))]
    return np.array([np.linalg.solve(near[[i, (i+1) % 6]], (near[[i, (i+1) % 6]]**2).sum(axis=1)/2) for i in range(6)])


def berry_panel(ax, c):
    z = np.load(c['dir']/'mdwc/wc_bands.npz'); N = int(round(np.sqrt(len(z['grid'])))); B = z['bvec']
    assert np.array_equal(cidx(z['grid'], N), np.arange(N*N))
    bz = np.load(c['dir']/f"{c['berry']}.npz"); bj = json.loads((c['dir']/f"{c['berry']}.json").read_text())
    assert np.allclose(bz['bvec'], B) and int(bj['mesh']) == N
    BZ = bz_hexagon(B)
    tiles = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)])
    canon = np.array([(i, j) for i in range(N) for j in range(N)])
    pts = np.concatenate([(canon/N+t)@B for t in tiles]); tri = mtri.Triangulation(pts[:, 0], pts[:, 1])
    pe = bz['pe_grid']
    up = np.stack([pe, pe+[1, 0], pe+[0, 1]], 1)/N
    dn = np.stack([pe+[1, 0], pe+[1, 1], pe+[0, 1]], 1)/N
    polys, vals = [], []
    for t in tiles:
        for tf, om in [(up, bz['omega_up']), (dn, bz['omega_down'])]:
            polys.append((tf+t)@B); vals.append(om)
    polys = np.concatenate(polys); vals = np.concatenate(vals)
    if c['key'] == 'a':
        OM = .08; assert abs(vals).max() < OM
        norm = TwoSlopeNorm(vmin=-OM, vcenter=0., vmax=OM); ticks = [-.08, 0, .08]; f0 = .5
    else:
        OMIN, OMAX = -1., 100.; assert OMIN < vals.min() and vals.max() < OMAX
        norm = SymLogNorm(linthresh=.1, linscale=1., vmin=OMIN, vmax=OMAX, base=10); ticks = [-1, 0, 1, 100]
        f0 = float(norm(0.))
    cmap = LinearSegmentedColormap.from_list('omega', [(0, '#ABABAB'), (f0, 'white'),
                                             (f0+.35*(1-f0), redblue.tint(PURPLE, .55)), (1, PURPLE)])
    patch = Polygon(BZ, closed=True, fc='none', ec='.62', lw=.6, zorder=4); ax.add_patch(patch)
    pc = PolyCollection(polys, array=vals, cmap=cmap, norm=norm, edgecolors='face', linewidths=.05, zorder=1, rasterized=True)
    pc.set_clip_path(patch); ax.add_collection(pc)
    crossing = {}
    for name, arr, col, ls in [('electron', z['electron'], BLUE, 'solid'), ('hole', z['hole'], RED, (0, (2.2, 1.4)))]:
        crossing[name] = [n for n in range(min(arr.shape[1], 8)) if arr[:, n].min() < 0 < arr[:, n].max()]
        for n in crossing[name]:
            cs = ax.tricontour(tri, np.tile(arr[:, n], len(tiles)), levels=[0], colors=[col], linewidths=.8,
                               linestyles=[ls], zorder=3)
            cs.set_clip_path(patch)
    Kpt = (B[0]+B[1])/3
    for p, lab, ha, dx in [(Kpt, 'K', 'left', .1), (-Kpt, 'K′', 'right', -.1)]:
        ax.plot(*p, '.', color='.25', ms=2, zorder=6)
        ax.text(p[0]+dx, .2, lab, fontsize=7, ha=ha, va='center', zorder=9)
    LIM = 2.95
    ax.set(xlim=(-LIM, LIM), ylim=(-LIM, LIM), xticks=[-2, 0, 2], yticks=[-2, 0, 2], xlabel=r'$k_xa$')
    ax.set_aspect('equal'); ax.tick_params(labelsize=7, pad=2, length=2.2); ax.xaxis.labelpad = 1
    return pc, ticks, dict(omega_range_a2=[float(vals.min()), float(vals.max())],
                           chern=bj['band0_berry_flux_total_over_2pi_stride1_triangles'], c3_relative=bj['c3_relative'],
                           fermi_crossing_bands=crossing, norm='TwoSlopeNorm' if c['key'] == 'a' else 'SymLogNorm(linthresh=0.1)')


# ------------------------------------------------------------------ layout
S = 1.45                        # maps (a,b,c)
WD = 1.25                       # width of (d)
Y0 = .36
X = dict(a=.48)
X['b'] = X['a']+S+.12; X['c'] = X['b']+S+.12; X['d'] = X['c']+S+.62
W = X['d']+WD+.10
H = Y0+S+.36
YL = (Y0+S+.30)/H               # panel-label baseline (top)
fig = plt.figure(figsize=(W, H))
meta = {}
for c in CASES:
    x0 = X[c['key']]
    ax = axes_inches(fig, [x0, Y0, S, S])
    pc, ticks, meta[c['key']] = berry_panel(ax, c)
    if c['key'] == 'a':
        ax.set_ylabel(r'$k_ya$', labelpad=0)
    else:
        ax.tick_params(labelleft=False)
    cb = horizontal_colorbar(fig, pc, [x0+S-.46, Y0+S+.10, .46, .035], ticks, r'$\Omega/a^2$')
    cb.ax.set_xticklabels(['−1', '0', '1', '100'] if c['key'] == 'b' else ['−0.08', '0', '0.08'])
    xl = x0                      # label over the left frame edge, all panels
    fig.text(xl/W, YL, f"({c['key']})", fontsize=7.7, ha='left', va='top')
    ax.text(.03, .97, c['tag'], transform=ax.transAxes, fontsize=6.5, ha='left', va='top')   # inside, clear of the key
    if c['key'] == 'a':
        ax.legend(handles=[Line2D([], [], color=BLUE, lw=.8, label='electron FS'),
                           Line2D([], [], color=RED, lw=.8, ls=(0, (2.2, 1.4)), label='hole FS')],
                  loc='lower center', ncol=2, fontsize=6, frameon=False, handlelength=1.4,
                  columnspacing=.6, handletextpad=.3, borderaxespad=.1)

# ---- (c) s_min over the first BZ
b = axes_inches(fig, [X['c'], Y0, S, S])
B = hz['bvec']; N = int(round(np.sqrt(len(hz['q_index']))))
lam = 1e3*hz['lam_Ry']
near = np.array([[1, 0], [0, 1], [1, -1], [-1, 0], [0, -1], [-1, 1]])@B
near = near[np.argsort(np.arctan2(near[:, 1], near[:, 0]))]
BZ = bz_hexagon(B)
cell = np.array([(near[i]+near[(i+1) % 6])/(3*N) for i in range(6)])
tiles = np.array([(i, j) for i in range(-1, 2) for j in range(-1, 2)])
polys, vals = [], []
for (i, j) in hz['q_index']:
    for t in tiles:
        c0 = (np.array([i, j])/N + t) @ B
        if np.linalg.norm(c0) > 1.2*np.linalg.norm(BZ[0]): continue
        polys.append(c0+cell); vals.append(lam[i, j])
vals = np.array(vals)
vmax = float(np.ceil(10*np.nanmax(lam))/10)
cmap = LinearSegmentedColormap.from_list('hess', ['#FFFFFF', redblue.tint(PURPLE, .35), PURPLE, tuple(.7*np.array(matplotlib.colors.to_rgb(PURPLE)))])
norm = Normalize(0, vmax)
patch = Polygon(BZ, closed=True, fc='none', ec='.62', lw=.6, zorder=4); b.add_patch(patch)
pc = PolyCollection(polys, array=vals, cmap=cmap, norm=norm, edgecolors='face', linewidths=.05, zorder=1, rasterized=True)
pc.set_clip_path(patch); b.add_collection(pc)
Kpt = (B[0]+B[1])/3; Mpt = B[0]/2
LIM = 2.95                                   # same frame, ticks and K labels as (a,b); same bvec (nu=0.79)
b.set(xlim=(-LIM, LIM), ylim=(-LIM, LIM), xticks=[-2, 0, 2], yticks=[-2, 0, 2], xlabel=r'$k_xa$')
b.set_aspect('equal'); b.tick_params(labelsize=7, pad=2, length=2.2, labelleft=False); b.xaxis.labelpad = 1
for p, lab, ha, dx in [(Kpt, 'K', 'left', .1), (-Kpt, 'K′', 'right', -.1)]:
    b.plot(*p, '.', color='.25', ms=2, zorder=6)
    b.text(p[0]+dx, .2, lab, fontsize=7, ha=ha, va='center', zorder=9)
horizontal_colorbar(fig, plt.cm.ScalarMappable(norm=norm, cmap=cmap), [X['c']+S-.46, Y0+S+.10, .46, .035],
                    [0, vmax/2, vmax], r'$s_{\min}$ (mRy)')
b.text(.03, .97, r'SS($K$), $\lambda=1.5$, $\mathsf{\nu}=0.79$', transform=b.transAxes, fontsize=6.5, ha='left', va='top')
fig.text(X['c']/W, YL, '(c)', fontsize=7.7, ha='left', va='top')

# ---- (d) convergence
a = axes_inches(fig, [X['d'], Y0, WD, S])
for G, mk, mfc in [(37, 'o', RED), (61, 's', 'white')]:
    d = rec[f'dWC_G{G}']; Ns = [int(k[1:]) for k in d]
    a.plot([1e3/N_**2 for N_ in Ns], [d[f'N{N_}'] for N_ in Ns], '-', marker=mk, ms=3.4, mfc=mfc, mec=RED, color=RED, lw=.8,
           label=rf'$N_G={G}$')
a.set(xlabel=r'$10^3/N^2$', ylabel=r'$\Delta E$ (mRy)', xlim=(0, 3.5), ylim=(.385, .402))
a.set_xticks([0, 1, 2, 3])
for N_ in (18, 30, 60):
    if N_ == 60:
        a.text(1e3/N_**2+.14, rec['dWC_G37'][f'N{N_}']+.0005, rf'$N={N_}$', ha='left', va='bottom', fontsize=6.3, color='.35')
    else:
        a.text(1e3/N_**2, rec['dWC_G37'][f'N{N_}']-.0022, rf'$N={N_}$', ha='center', va='top', fontsize=6.3, color='.35')
a.legend(loc='upper right', fontsize=6.5, frameon=False, handlelength=1.4, borderaxespad=.3)
a.tick_params(pad=2)
fig.text(X['d']/W, YL, '(d)', fontsize=7.7, ha='left', va='top')
redblue.arial_kpoints(fig)
out = REPO/'output'/'FigS8.pdf'
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=1200)
plt.close(fig)
print(out)
