"""SM Fig. S5: handedness of the three-sublattice phase pattern, SS at P=K (a,b) versus P=K' (c,d).

Factorized gate D/a=20, lambda=1.5, m_h/m_e=0.5, d/a=0.365, nu=0.79, N=18, N_G=37. K is the SS(K) state of
main-text Fig. 2; K' is an independent SCF at P=-K. Columns: theta_0 (s_e) and theta_1 (p_-,e) in the common gauge
theta_1=0 at the central site, with the Wyckoff positions and the loop winding numbers of the physical field
(loops at r=0.1 a_c and 0.2 a_c agree). In (b,d) the arrow around 1c points along increasing theta_1.

Data (data/):
  maps_{K,Kp}.npz         pair field phi (311 x 311 x 2) on grid_over_ac, densities n_e, n_h, lattice vectors
  handedness_K_Kp.json    loop and triangle winding numbers, translation phases, energy difference
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO/'common'))
from panels import *   # noqa: F401,F403
import panels as _panels, redblue
redblue.patch(_panels)
from panels import axes_inches, horizontal_colorbar
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, Arc

DATA = HERE/'data'
RES = json.loads((DATA/'handedness_K_Kp.json').read_text())
BLUE, RED, PURPLE = redblue.BLUE, redblue.RED, redblue.PURPLE
_end = '#F2F0F5'
cyclic = LinearSegmentedColormap.from_list('cyc_V', list(zip([0, 1/6, 1/2, 5/6, 1],
                                           [_end, redblue.tint(BLUE, .40), PURPLE, redblue.tint(RED, .35), _end])), N=4096)
phase_norm = Normalize(-np.pi, np.pi)
EXT = 1.55
H3, S3 = 1/np.sqrt(3), np.sqrt(3)/2
WYCK = {'1a': ((0., 0.), 'o', 3.0), '1c': ((0., H3), 's', 2.7), '1b': ((0., -H3), 'D', 2.5)}
JSON_NAME = {'1a': 'site', '1b': 'hollow_b', '1c': 'hollow_c'}   # ITA 1b=(1/3,2/3) lower, 1c=(2/3,1/3) upper centre
HALO = [pe.Stroke(linewidth=1.6, foreground='white'), pe.Normal()]      # markers
THALO = [pe.Stroke(linewidth=.9, foreground='white', alpha=.85), pe.Normal()]


def rgb_phase(z, gauge):
    th = np.angle(z*np.exp(-1j*gauge))
    f = np.clip(abs(z)/abs(z).max()/.03, 0, 1); f = f*f*(3-2*f)
    return cyclic(phase_norm(th))[..., :3]*f[..., None]+1-f[..., None]


S = 1.45
X = (.50, .50+S+.10, .50+2*S+.50, .50+3*S+.60)
Y0 = .40
W, H = X[3]+S+.08, Y0+S+.46
fig = plt.figure(figsize=(W, H))
meta = {}
for row, (state, letters, title) in enumerate([('K', 'ab', r'$\mathbf{P}=K$'), ('Kp', 'cd', r'$\mathbf{P}=K$′')]):
    y0 = Y0
    z = np.load(DATA/f'maps_{state}.npz')
    grid, phi = z['grid_over_ac'], z['phi']
    i0 = np.argmin(abs(grid))
    gauge = float(np.angle(phi[i0, i0, 1]))          # theta_1 = 0 at the central site
    r = RES[state]
    for col, a in enumerate((0, 1)):
        xc = X[2*row+col]
        ax = axes_inches(fig, [xc, y0, S, S])
        ax.imshow(rgb_phase(phi[..., a], gauge), origin='lower', extent=(-EXT, EXT, -EXT, EXT), interpolation='none')
        ax.set(aspect='equal', xlim=(-EXT, EXT), ylim=(-EXT, EXT), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        ax.tick_params(labelsize=7, pad=2)
        ax.set_xlabel(r'$x/a_c$', labelpad=1)
        if row == 0 and col == 0:
            ax.set_ylabel(r'$y/a_c$', labelpad=0)
        else:
            ax.tick_params(labelleft=False)
        fig.text(xc/W, (y0+S+.17)/H, f'({letters[col]})', fontsize=7.7, ha='left', va='top')
        if col == 0:
            fig.text((xc+.25)/W, (y0+S+.17)/H, title, fontsize=7.7, ha='left', va='top')
        # Wyckoff markers and loop winding numbers of Phi_a
        wind = {}
        for key, ((x0, y), mk, ms) in WYCK.items():
            ax.plot([x0], [y], ls='none', marker=mk, ms=ms, mfc='none', mec='k', mew=.55, zorder=6, path_effects=HALO)
            w = r['loop_winding_ccw'][JSON_NAME[key]]
            assert abs(w['r0.1ac'][a]-w['r0.2ac'][a]) < 1e-6
            n = int(round(w['r0.1ac'][a])); wind[key] = n
            if n:
                ax.text(x0+.14, y, f'{n:+d}'.replace('-', '−'), fontsize=6.2, ha='left', va='center', zorder=7, path_effects=THALO)
            if row == 0 and col == 0:
                ax.text(x0-.14, y, '$\\mathrm{1}'+key[1]+'$', fontsize=6.2, ha='right', va='center', zorder=7, path_effects=THALO)
        meta[letters[col]] = dict(state=state, component=a, winding=wind, gauge='theta_1=0 at the central site')
        if a == 1:
            # theta_1 at the three sites of the upper triangle (exact Bloch phases, e^{iP.a_i})
            tri = r['site_triangle_winding']['hollow_c']
            q = r['translation_phase_over_2pi_3']            # P.a_1, P.a_2 in units of 2pi/3
            # a1=(1/2,-sqrt3/2), a2=(1/2,sqrt3/2): upper triangle = sites 0, a2, -a1=(-1/2, sqrt3/2)
            labs = [((0., 0.), 0), ((.5, S3), q[1]), ((-.5, S3), -q[0])]
            def tex(v):
                v = int(round(v)) % 3
                return {0: '0', 1: r'$2\pi/3$', 2: r'$-2\pi/3$'}[v]
            for (x0, y), v in labs:
                if (x0, y) == (0., 0.):
                    ax.text(.20, -.16, tex(v), fontsize=6.4, ha='center', va='center', color='white', zorder=7)
                else:
                    ax.text(x0, y+.20, tex(v), fontsize=6.4, ha='center', va='center', color='#202020', zorder=7)
            # arrow around 1c along increasing theta_1 (sense = winding of the discrete pattern around 1c)
            ccw = tri['ccw_winding'][1] > 0
            cx, cy, rad = 0., H3, .30
            t0, t1 = (np.deg2rad(45), np.deg2rad(315)) if ccw else (np.deg2rad(315), np.deg2rad(45))
            tt = np.linspace(t0, t1, 60)
            ax.plot(cx+rad*np.cos(tt[:-3]), cy+rad*np.sin(tt[:-3]), color='#202020', lw=.7, zorder=6)
            ax.annotate('', xy=(cx+rad*np.cos(tt[-1]), cy+rad*np.sin(tt[-1])), xytext=(cx+rad*np.cos(tt[-6]), cy+rad*np.sin(tt[-6])),
                        arrowprops=dict(arrowstyle='-|>', color='#202020', lw=.7, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=6)
            meta[letters[col]]['triangle_1c_ccw_winding'] = tri['ccw_winding'][1]
            meta[letters[col]]['arrow'] = 'counterclockwise' if ccw else 'clockwise'
# theta_0 and theta_1 share the cyclic map and range, one key above (d)
rect = [X[3]+S-.54, Y0+S+.118, .50, .035]
horizontal_colorbar(fig, plt.cm.ScalarMappable(norm=phase_norm, cmap=cyclic), rect, [-np.pi, 0, np.pi],
                    r'$\theta_0,\ \theta_1$', pi_labels=True)
redblue.arial_kpoints(fig)
out = REPO/'output'/'FigS5.pdf'
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=1200)
plt.close(fig)
print(out)
