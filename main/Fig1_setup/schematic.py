"""Fig. 1(a) schematic: two triangular layers, itinerant excitonic vacancies.

Oblique projection of a 4x4 triangular patch per layer with vacancies at (1,0) and (2,2). Each vacancy is a
wave packet (Gaussian main lobe with a shallow dip in each tail, thin violet outline, gradient fill) carrying
the charge sign (+ electron layer, - hole layer). Pairing is a glowing violet column between the two packets.
Violet glows are composited over a white knock-out so they keep one hue on the red and on the blue plane.
"""
import numpy as np
import matplotlib
from matplotlib.patches import Polygon, PathPatch
from matplotlib.path import Path as MPath

NS = 4
VACS = [(1, 0), (2, 2)]
M = np.array([[.172, 0], [.025, .082]])
ORIGIN = np.array([.09, .18])
BH, BS, SPAN = .17, .165, .92      # packet height (axes units), width of the fill gradient and half-span (lattice units)
TW, TE = .33, .33                  # packet profile BH exp(-s^2/2TE^2) sinc(s/TW): first zeros at |s|=TW, one shallow dip per side
LW = .38                           # packet outline (pt)
SIGN_F = .40                       # sign height as a fraction of the packet height
S_MID, S_END, COL_A = .0105, .026, .24   # column: Gaussian half-widths at mid-height / ends, peak alpha
KO = 1.5                           # knock-out strength
HALO_R = .034
rgb = matplotlib.colors.to_rgb


def real(i, j):
    return np.array([i+.5*j, np.sqrt(3)*j/2])


def proj(xy, dy=0):
    return ORIGIN + np.asarray(xy)@M + [0, dy]


def site(i, j, dy=0):
    return proj(real(i, j), dy)


def _clean(rgba):
    """White knock-out (alpha b = min(.85, KO a)) composited under a layer of alpha a, as one RGBA layer."""
    a_ = rgba[..., 3:4]; b_ = np.minimum(.85, KO*a_)
    A = 1-(1-a_)*(1-b_)
    C = (a_*rgba[..., :3] + (1-a_)*b_)/np.maximum(A, 1e-9)
    return np.concatenate([C, A], -1)


def _raster(a, rgba, extent, zorder, clip=None):
    im = a.imshow(rgba, extent=extent, origin='lower', aspect='auto', interpolation='bicubic', zorder=zorder)
    if clip is not None:
        im.set_clip_path(PathPatch(clip, transform=a.transData))
    return im


def draw_schematic(a, layer_dy, *, blue, red, violet, tint):
    xlim, ylim = (-.03, 1.20), (-.04, 1.03+(layer_dy-.43))
    a.axis('off')
    planes, signs = {}, {}
    for dy, col, sign in [(0, red, '_'), (layer_dy, blue, '+')]:
        # plane: front-to-back gradient, outline, bonds
        lo, hi = -.35, NS-1+.35
        v = proj(np.array([real(i, j) for i, j in [(lo, lo), (hi, lo), (hi, hi), (lo, hi)]]), dy)
        planes[dy] = v
        n = 64
        rgba = np.empty((n, 2, 4)); rgba[..., :3] = rgb(col); rgba[..., 3] = np.linspace(.115, .035, n)[:, None]
        _raster(a, rgba, [v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max()], 0, MPath(np.r_[v, v[:1]]))
        a.add_patch(Polygon(v, closed=True, fill=False, ec=col, lw=.6, alpha=.6, zorder=1, joinstyle='round'))
        for j in range(NS):
            for i in range(NS):
                xy = site(i, j, dy)
                for di, dj in [(1, 0), (0, 1), (-1, 1)]:
                    if 0 <= i+di < NS and 0 <= j+dj < NS:
                        o = site(i+di, j+dj, dy)
                        a.plot([xy[0], o[0]], [xy[1], o[1]], color=col, lw=.45, alpha=.38, zorder=1, solid_capstyle='round')
                if (i, j) not in VACS:
                    a.plot(*xy, ls='none', marker='o', ms=4.4, mfc=col, mec='white', mew=.35, zorder=4)
        # wave packets
        for vac in VACS:
            c = real(*vac)
            s_ = np.linspace(-SPAN, SPAN, 400)
            base = proj(np.c_[c[0]+s_, np.full_like(s_, c[1])], dy)
            g = BH*np.exp(-s_**2/(2*TE**2))*np.sinc(s_/TW)
            top = np.c_[base[:, 0], base[:, 1]+g]
            core = np.abs(s_) <= TW                      # fill the main lobe only
            nx, ny = 160, 80
            x = np.linspace(-SPAN, SPAN, nx)[None, :]; y = np.linspace(0, 1, ny)[:, None]
            al = (.10 + .42*np.exp(-x**2/(2*(.85*BS)**2)))*(1 - .30*y)
            rgba = np.empty((ny, nx, 4)); rgba[..., :3] = rgb(violet); rgba[..., 3] = al
            _raster(a, _clean(rgba), [base[0, 0], base[-1, 0], base[0, 1], base[0, 1]+BH], 3.5,
                    MPath(np.r_[top[core], base[core][::-1], top[core][:1]]))
            a.plot(top[:, 0], top[:, 1], color=violet, lw=LW, zorder=3.6, solid_capstyle='round')
            signs[(vac, dy)] = site(*vac, dy) + [0, SIGN_F*BH]
    # layer labels
    for dy, col, label in [(0, red, 'Hole'), (layer_dy, blue, 'Electron')]:
        bl = planes[dy][3]
        a.text(bl[0]-.06, bl[1]+.05, label, color=col, fontsize=8, ha='left', va='center')
    # pairing columns
    mids = []
    for vac in VACS:
        b, t = signs[(vac, 0)], signs[(vac, layer_dy)]
        m = (b+t)/2; mids.append(m)
        w, nx, nu = .22, 220, 200
        x = np.linspace(-w/2, w/2, nx)[None, :]; uu = np.linspace(0, 1, nu)[:, None]
        sg = S_MID+(S_END-S_MID)*np.abs(2*uu-1)**2.2
        al = COL_A*np.exp(-x**2/(2*sg**2))*(.017/sg)**.5
        rgba = np.empty((nu, nx, 4)); rgba[..., :3] = rgb(violet); rgba[..., 3] = al
        _raster(a, _clean(rgba), [m[0]-w/2, m[0]+w/2, b[1], t[1]], 2.6)
    # charge signs on a soft light halo (round in physical units)
    fig = a.figure; box = a.get_position(); fw, fh = fig.get_size_inches()
    ry = HALO_R*(box.width*fw/(xlim[1]-xlim[0]))/(box.height*fh/(ylim[1]-ylim[0]))
    n = 61; q = np.linspace(-1, 1, n); rr = np.hypot(*np.meshgrid(q, q))
    halo = np.ones((n, n, 4)); halo[..., 3] = .85*np.clip(1-rr, 0, 1)**1.3
    for (vac, dy), xy in signs.items():
        _raster(a, halo, [xy[0]-HALO_R, xy[0]+HALO_R, xy[1]-ry, xy[1]+ry], 6.5)
        a.plot(*xy, ls='none', marker='+' if dy else '_', ms=4.4, mew=.7, color=violet, zorder=7)
    m = max(mids, key=lambda p: p[0])
    label_xy = [float(m[0]+.075), float(m[1])]
    a.text(*label_xy, 'Excitonic\nvacancy', fontsize=7, color=violet, ha='left', va='center', linespacing=1.05)
    # layer separation
    corner = planes[0][2]; dim_x = 1.105
    for dy in [0, layer_dy]:
        a.plot([corner[0]+.01, dim_x+.025], [corner[1]+dy]*2, color='.6', lw=.5)
    a.annotate('', xy=(dim_x, corner[1]+layer_dy), xytext=(dim_x, corner[1]),
               arrowprops=dict(arrowstyle='<->', color='.35', lw=.65, shrinkA=0, shrinkB=0, mutation_scale=7))
    a.text(dim_x+.033, corner[1]+layer_dy/2, r'$d$', ha='left', va='center')
    a.set_xlim(*xlim); a.set_ylim(*ylim)          # imshow resets the limits
    return dict(count_per_layer=len(VACS), sites=sorted(VACS), carrier_marker_diameter_pt=4.4,
                vacancy='Gaussian wave packet on the vacant lattice point, charge sign inside (no site marker)',
                packet=dict(height_axes=BH, profile='BH exp(-s^2/2TE^2) sinc(s/TW)', TW=TW, TE=TE, half_span_lattice=SPAN, outline_pt=LW),
                pairing=dict(style='glowing column, neck', sigma_mid=S_MID, sigma_end=S_END, alpha=COL_A),
                knock_out=KO, sign=dict(color='SS violet', mew_pt=.7, halo_radius_axes=HALO_R),
                lowest_drawn_y=float(planes[0][:, 1].min()), pairing_label_position=label_xy)
