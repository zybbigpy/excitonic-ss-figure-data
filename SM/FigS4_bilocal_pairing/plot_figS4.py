"""SM Fig. S4: bilocal pair amplitude F_alpha(R, rho) of the SS(K) (top) and the chiral EC (bottom).

F_alpha(R, rho) = <h(R - rho/2) e_alpha(R + rho/2)> / n, reconstructed from the full saved HFB states (no angular
projection) at the crystal centre R; alpha=0: s, alpha=1: p_-. Columns: Re Phi_0, Im Phi_0, arg Phi_0 (with the
rho = 0.4a loop, winding w = -1), |Phi_1| (w = 0). Factorized gate D/a = 20, m_h/m_e = 0.5, d/a = 0.365.

Data (data/): {KSS,pEC}_bilocal.npz with axis_over_a (241 points in [-1, 1]), F_over_n (2 x 241 x 241, complex,
components alpha = 0, 1 on the (rho_y, rho_x) grid), center_over_a, and the state parameters lbd, mass_h_over_e,
distance_a, nu.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / 'data'
sys.path.insert(0, str(REPO / 'common'))


def load(name):
    with np.load(DATA / f'{name}_bilocal.npz') as z:
        return SimpleNamespace(name=name, axis=z['axis_over_a'], field=z['F_over_n'], lbd=float(z['lbd']))


def plot(states):
    from panels import axes_inches, horizontal_colorbar, style
    from redblue import BLUE, RED, PURPLE
    from manuscript_palette import PHASE_CMAP
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    style.use()
    W, H = 7.0, 3.83
    fig = plt.figure(figsize=(W, H))
    side = 1.35
    xs, ys = [.46, 2.13, 3.80, 5.47], [2.08, .35]
    signed = LinearSegmentedColormap.from_list('manuscript_signed', [BLUE, '#FFFFFF', RED], N=4096)
    dark_purple = tuple(np.array(matplotlib.colors.to_rgb(PURPLE)) * .70)
    amplitude = LinearSegmentedColormap.from_list('pair_purple',
        [(0, '#FFFFFF'), (.65, PURPLE), (1, dark_purple)], N=4096)
    colors = plt.get_cmap(PHASE_CMAP)(np.linspace(0, 1, 510))
    colors[[0, -1]] = (colors[0] + colors[-1]) / 2
    cyclic = LinearSegmentedColormap.from_list('twilight_continuous', colors, N=4096)
    phase_norm = Normalize(-np.pi, np.pi)
    map_axes, scales, labels = [], [], []
    for row, st in enumerate(states):
        f0, f1 = st.field
        a0, a1 = np.max(abs(f0)), np.max(abs(f1))
        fade = np.clip(abs(f0) / (.025 * a0), 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        phase_rgb = cyclic(phase_norm(np.angle(f0)))[..., :3]
        phase_rgb = phase_rgb * fade[..., None] + 1 - fade[..., None]
        for col, (x, title) in enumerate(zip(xs,
                [r'$\mathrm{Re}\,\Phi_0/\max|\Phi_0|$', r'$\mathrm{Im}\,\Phi_0/\max|\Phi_0|$',
                 r'$\arg \Phi_0$', r'$|\Phi_1|/\max|\Phi_1|$'])):
            ax = axes_inches(fig, [x, ys[row], side, side])
            opts = dict(origin='lower', extent=(-1, 1, -1, 1),
                        interpolation='none', resample=False)
            if col < 2:
                value = f0.real / a0 if col == 0 else f0.imag / a0
                im = ax.imshow(value, cmap=signed, vmin=-1, vmax=1, **opts)
                ticks = [-1, 0, 1]
            elif col == 2:
                ax.imshow(phase_rgb, **opts)
                im = ScalarMappable(norm=phase_norm, cmap=cyclic)
                ticks = [-np.pi, 0, np.pi]
                ax.add_patch(Circle((0, 0), .4, fill=False, edgecolor='#303030',
                                   linewidth=.5, linestyle=(0, (3, 2))))
                ax.text(.04, .965, r'$w=-1$', transform=ax.transAxes,
                        ha='left', va='top', fontsize=7, color='white')
            else:
                im = ax.imshow(abs(f1) / a1, cmap=amplitude, vmin=0, vmax=1, **opts)
                ticks = [0, .5, 1]
                ax.text(.04, .965, r'$w=0$', transform=ax.transAxes,
                        ha='left', va='top', fontsize=7)
                ax.text(.5, .04, rf'$\max|\Phi_0|/\max|\Phi_1|={a0/a1:.3f}$', transform=ax.transAxes,
                        ha='center', va='bottom', fontsize=6.5)
            ax.set(aspect='equal', xlim=(-1, 1), ylim=(-1, 1),
                   xticks=[-1, 0, 1], yticks=[-1, 0, 1])
            ax.tick_params(labelsize=7, pad=2)
            if row == 0:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(r'$\rho_x/a$', labelpad=1)
            if col == 0:
                ax.set_ylabel(r'$\rho_y/a$', labelpad=0)
                ax.text(.04, .965, r'SS($K$)' if row == 0 else r'EC($p$)',
                        transform=ax.transAxes, ha='left', va='top',
                        color=PURPLE if row == 0 else BLUE, fontsize=7)
                ax.text(.965, .965, rf'$\lambda={st.lbd:g}$',
                        transform=ax.transAxes, ha='right', va='top', fontsize=7)
            else:
                ax.tick_params(labelleft=False)
            label = fig.text((x-.30)/W, (ys[row]+side+.29)/H,
                             '('+chr(97+4*row+col)+')', fontsize=8, ha='left', va='top')
            rect = [x+(side-.50)/2, ys[row]+side+.118, .50, .035]
            cb = horizontal_colorbar(fig, im, rect, ticks, title, pi_labels=col == 2)
            map_axes.append(ax); scales.append(cb.ax); labels.append(label)
    # Presentation-only checks; all numerical arrays remain unchanged.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    annotations = labels + [a.title for a in scales]
    for a in annotations:
        bb = a.get_window_extent(renderer)
        assert fig.bbox.contains(bb.x0, bb.y0) and fig.bbox.contains(bb.x1, bb.y1)
    for a in scales:
        for m in map_axes:
            assert not a.title.get_window_extent(renderer).overlaps(m.get_window_extent(renderer))
    out = REPO/'output'/'FigS4.pdf'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=600)
    plt.close(fig)
    print(out)

if __name__ == '__main__':
    plot([load('KSS'), load('pEC')])
