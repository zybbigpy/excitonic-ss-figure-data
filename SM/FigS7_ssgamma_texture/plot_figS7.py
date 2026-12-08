"""SM Fig. S7: energetics and real-space texture of the SS(Gamma), as main-text Fig. 2 for the SS(K).

Factorized gate D/a=20, 60x60 mesh, N_G=37, lambda=0.25, m_h/m_e=0.5, d/a=0.365 (texture at nu=0.905, P=0).
(a) energy per pair versus filling; (b) relaxed twist energy; remaining panels: densities and the phase and
magnitude of the pair components, with Wyckoff positions and winding numbers.

Data (data/):
  energy_vs_filling.json          HFB energies of the competing phases versus nu
  stiffness/scan_summary.json     relaxed twist energies;  stiffness/summary.json  helicity-modulus tensor
  coefficients_SSGamma.npz        Fourier coefficients of the pair field (pair) and densities (ne, nh) on lattice vectors rr
  winding_SSGamma.json            winding numbers of the pair phase around the Wyckoff positions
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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import PowerNorm
import matplotlib.patheffects as pe

DATA = HERE/'data'
RES = json.loads((DATA/'winding_SSGamma.json').read_text())
Z = np.load(DATA/'coefficients_SSGamma.npz')
BLUE, RED, PURPLE = redblue.BLUE, redblue.RED, redblue.PURPLE
EXT, NPT = 1.55, 1241
H3 = 1/np.sqrt(3)

# ---- exact finite-Fourier evaluation on the Cartesian window around the lattice site
avec, ac, center = Z['avec'], float(Z['ac']), Z['center_frac']
ainv = np.linalg.inv(avec)
grid = np.linspace(-EXT, EXT, NPT)


def evaluate(rr, coeff):
    out = np.empty((NPT, NPT) + coeff.shape[1:], complex)
    for i, y in enumerate(grid):
        xf = center + (np.c_[grid, np.full(NPT, y)]*ac) @ ainv
        out[i] = np.exp(2j*np.pi*(xf @ rr.T)) @ coeff
    return out


phi = evaluate(Z['rr'], Z['pair'])                    # (y, x, 2), Phi_a/n
_ne, _nh = evaluate(Z['rre'], Z['ne']), evaluate(Z['rrh'], Z['nh'])
assert max(abs(_ne.imag).max(), abs(_nh.imag).max()) < 1e-9
ne, nh = _ne.real, _nh.real
i0 = int(np.argmin(abs(grid)))
mags = [abs(phi[..., a]) for a in range(2)]
dom = int(np.argmax([m.max() for m in mags]))
gauge = float(np.angle(phi[i0, i0, dom]))             # dominant component real and positive at the central site
# Wyckoff positions from the analysis (Cartesian offsets from the site, folded next to the origin as in Fig. 2)
off = {k: np.array(v)/ac for k, v in RES['hollow_offset_from_site_cart'].items()}
lat = [i*avec[0]/ac + j*avec[1]/ac for i in range(-2, 3) for j in range(-2, 3)]
fold = lambda v: min((v+t for t in lat), key=lambda p: np.hypot(p[0], abs(p[1])-H3))
pos = {'1a': np.zeros(2), '1b': fold(off['hollow_b']), '1c': fold(off['hollow_c'])}
assert np.allclose(pos['1b'], [0, -H3], atol=1e-9) and np.allclose(pos['1c'], [0, H3], atol=1e-9), pos
WYCK = {'1a': ('o', 3.0), '1c': ('s', 2.7), '1b': ('D', 2.5)}
JSON_NAME = {'1a': 'site', '1b': 'hollow_b', '1c': 'hollow_c'}

light = lambda name, color: LinearSegmentedColormap.from_list(name, ['#FFFFFF', color], N=4096)
cm_e, cm_h, cm_p = light('e', BLUE), light('h', RED), light('p', PURPLE)
_end = '#F2F0F5'
cyclic = LinearSegmentedColormap.from_list('cyc_V', list(zip([0, 1/6, 1/2, 5/6, 1],
                                           [_end, redblue.tint(BLUE, .40), PURPLE, redblue.tint(RED, .35), _end])), N=4096)
phase_norm = Normalize(-np.pi, np.pi)
density_norm = PowerNorm(.5, vmin=0, vmax=6)          # same scale as main-text Fig. 2(c,d)


def rgb_phase(z):
    th = np.angle(z*np.exp(-1j*gauge))
    f = np.clip(abs(z)/abs(z).max()/.03, 0, 1); f = f*f*(3-2*f)
    return cyclic(phase_norm(th))[..., :3]*f[..., None]+1-f[..., None]


def nice_max(v):
    """Round a colour-scale maximum up to two significant figures."""
    e = 10**np.floor(np.log10(v)-1)
    return float(np.ceil(v/e)*e)


S = 1.34
XC = [.52, 2.22, 3.74, 5.26]       # columns of main-text Fig. 2
X = XC[1:]
Y2, Y1 = .45, 2.32
W, H = 6.75, Y1+S+.42
LET = dict(a='c', b='d', c='e', d='f', e='g', f='h')
fig = plt.figure(figsize=(W, H))
ax = {k: axes_inches(fig, [X[c], y, S, S]) for k, c, y in
      [('a', 0, Y1), ('b', 0, Y2), ('c', 1, Y1), ('d', 1, Y2), ('e', 2, Y1), ('f', 2, Y2)]}
opt = dict(origin='lower', extent=(-EXT, EXT, -EXT, EXT), interpolation='none', resample=False)
vmax = [nice_max(m.max()) for m in mags]
ims = dict(a=ax['a'].imshow(ne, cmap=cm_e, norm=density_norm, **opt),
           b=ax['b'].imshow(nh, cmap=cm_h, norm=density_norm, **opt),
           c=ScalarMappable(norm=phase_norm, cmap=cyclic),
           d=ax['d'].imshow(mags[0], cmap=cm_p, vmin=0, vmax=vmax[0], **opt),
           e=ScalarMappable(norm=phase_norm, cmap=cyclic),
           f=ax['f'].imshow(mags[1], cmap=cm_p, vmin=0, vmax=vmax[1], **opt))
ax['c'].imshow(rgb_phase(phi[..., 0]), **opt)
ax['e'].imshow(rgb_phase(phi[..., 1]), **opt)
for k, a in ax.items():
    a.set(aspect='equal', xlim=(-EXT, EXT), ylim=(-EXT, EXT), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
    a.tick_params(labelsize=7, pad=2)
    if k in 'ace': a.tick_params(labelbottom=False)
    else: a.set_xlabel(r'$x/a_c$', labelpad=1)
    if k in 'ab': a.set_ylabel(r'$y/a_c$', labelpad=0)
    else: a.tick_params(labelleft=False)
ax['a'].text(.04, .965, 'Electron', transform=ax['a'].transAxes, ha='left', va='top', color=BLUE, fontsize=7)
ax['b'].text(.04, .965, 'Hole', transform=ax['b'].transAxes, ha='left', va='top', color=RED, fontsize=7)


def mag_ticks(v):
    step = next(c for c in (2, 1, .5, .25, .1, .05, .025, .01) if v/c >= 2)   # three or four ticks
    return [float(x) for x in np.arange(0, v*1.0001, step)]


labels = dict(a=r'$n_e/n$', b=r'$n_h/n$', c=r'$\theta_0$', d=r'$|\Phi_0|/n$', e=r'$\theta_1$', f=r'$|\Phi_1|/n$')
ticks = dict(a=[0, 1, 3, 6], b=[0, 1, 3, 6], c=[-np.pi, 0, np.pi], d=mag_ticks(vmax[0]), e=[-np.pi, 0, np.pi], f=mag_ticks(vmax[1]))
cb = [.50, .035]
for k, a in ax.items():
    box = a.get_position()
    horizontal_colorbar(fig, ims[k], [box.x0*W+(S-cb[0])/2, box.y1*H+.118, *cb], ticks[k], labels[k], pi_labels=k in 'ce')
    fig.text((box.x0*W-.17)/W, (box.y1*H+(.37 if k in 'ace' else .17))/H, f'({LET[k]})', fontsize=7.7, ha='left', va='top')

HALO = [pe.Stroke(linewidth=1.5, foreground='white'), pe.Normal()]
THALO = [pe.Stroke(linewidth=.9, foreground='white', alpha=.85), pe.Normal()]
wind = {}
for k, a in ax.items():
    comp = {'c': 0, 'e': 1}.get(k)
    for key, (mk, ms) in WYCK.items():
        x0, y0 = pos[key]
        a.plot([x0], [y0], ls='none', marker=mk, ms=ms, mfc='none', mec='k', mew=.55, zorder=6, path_effects=HALO)
        a.text(x0-.14, y0, '$\\mathrm{1}'+key[1]+'$', fontsize=6.2, ha='right', va='center', color='k', zorder=7, path_effects=THALO)
        if comp is not None:
            w = RES['loop_winding_ccw'][JSON_NAME[key]]
            vals = [w[r][comp] for r in ('r0.05ac', 'r0.1ac', 'r0.2ac')]
            assert max(vals)-min(vals) < 1e-6, (key, comp, vals)
            n = int(round(vals[0])); wind[f'{LET[k]}:{key}'] = n
            if n: a.text(x0+.14, y0, f'{n:+d}'.replace('-', '−'), fontsize=6.2, ha='left', va='center', zorder=7, path_effects=THALO)
# antivortex of Phi_1 at the bond midpoints (not a C3 centre): mark the one on the +x bond
MID = np.array([.5, 0.])
_xm = center + (MID[None]*ac) @ ainv
_pm = (np.exp(2j*np.pi*(_xm @ Z['rr'].T)) @ Z['pair'])[0]
_cen = RES['vortex_census_unit_cell']['component1']
assert abs(_pm[1])/mags[1].max() < 1e-3 and (_cen['n_plus'], _cen['n_minus']) == (3, 3), (_pm, _cen)
assert RES['vortex_census_unit_cell']['component0']['n_plus'] == RES['vortex_census_unit_cell']['component0']['n_minus'] == 0
_th = np.linspace(0, 2*np.pi, 721)[:-1]
_xl = center + ((MID + .08*np.c_[np.cos(_th), np.sin(_th)])*ac) @ ainv
_zl = (np.exp(2j*np.pi*(_xl @ Z['rr'].T)) @ Z['pair'])[:, 1]
w_mid = float(np.angle(np.roll(_zl, -1)*_zl.conj()).sum()/(2*np.pi)); assert abs(w_mid+1) < 1e-9, w_mid
for k in 'ef':
    ax[k].plot(*MID, ls='none', marker='x', ms=2.6, mec='k', mew=.6, zorder=6, path_effects=HALO)
ax['e'].text(MID[0]+.14, MID[1], '\u22121', fontsize=6.2, ha='left', va='center', zorder=7, path_effects=THALO)
wind['g:bond midpoint'] = -1
# ---------------------------------------------------------------- (a) energy versus filling, (b) twist energy
from matplotlib.lines import Line2D
FILL = json.loads((DATA/'energy_vs_filling.json').read_text())
rows = [r for r in FILL['rows'] if 'delta_mRy' in r and r['phase'] in ('SS', 'EC', 'mWC', 'dWC') and
        (r['sector'] != 'free' or r['phase'] == 'SS')]          # P=0 runs that lose coherence are not a separate symbol
NU0 = 0.905
rows_all = rows
rows = [r for r in rows if abs(r['nu']-NU0) > 1e-9]   # as main-text Fig. 2(a): uniform 0.05 grid only, the optimum is the dashed guide
MK = {'SS': ('D', PURPLE, '#343434', 10), 'mWC': ('^', '#B3B3B3', '#5A5A5A', 15), 'EC': ('o', BLUE, 'none', 9), 'dWC': ('s', RED, '#343434', 19)}
LOW, BREAK = (-3.3, 1.2), 2.0
assert not any(LOW[1] < r['delta_mRy'] < BREAK for r in rows)
etop = axes_inches(fig, [XC[0], Y1+S*(1-.38), S, S*.38]); ebot = axes_inches(fig, [XC[0], Y1, S, S*.57])
for a_ in (etop, ebot):
    for nu in (NU0, 1.):
        a_.axvline(nu, color='.6', ls='--', lw=.65, zorder=0)
    for ph, (mk, fc, ec, size) in MK.items():
        rr_ = [r for r in rows if r['phase'] == ph and (r['delta_mRy'] >= BREAK if a_ is etop else r['delta_mRy'] <= LOW[1])]
        a_.scatter([r['nu'] for r in rr_], [r['delta_mRy'] for r in rr_], marker=mk, s=size, facecolors=fc, edgecolors=ec, linewidths=.4, zorder=5)
    a_.set_xlim(.63, 1.12); a_.tick_params(labelsize=7, pad=2)
etop.set_ylim(BREAK, 32); etop.set_yticks([10, 20, 30])
ebot.set_ylim(*LOW); ebot.set_yticks([-3, -2, -1, 0, 1]); ebot.axhline(0, color='.65', lw=.65, zorder=1)
ebot.set_xticks([.7, .8, NU0, 1., 1.1], ['0.7', '0.8', '0.905', '1', '1.1'])
ebot.set_xlabel(r'$\mathsf{\nu}$', labelpad=2)
etop.spines['bottom'].set_visible(False); ebot.spines['top'].set_visible(False)
etop.tick_params(axis='x', bottom=False, labelbottom=False); ebot.tick_params(axis='x', top=False)
_kw = dict(marker=[(-1, -.6), (1, .6)], markersize=4, ls='none', color='k', mec='k', mew=.7, clip_on=False)
etop.plot([0, 1], [0, 0], transform=etop.transAxes, **_kw); ebot.plot([0, 1], [1, 1], transform=ebot.transAxes, **_kw)
_hd = [Line2D([], [], ls='none', marker=MK[ph][0], ms=3.5, mfc=MK[ph][1], mec=MK[ph][2], mew=.4, label=lab)
       for ph, lab in [('SS', r'SS($\Gamma$)'), ('EC', 'EC'), ('mWC', 'mdWC'), ('dWC', 'dWC')]]
etop.legend(handles=_hd, loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=2, frameon=True, facecolor='white', edgecolor='none',
            fontsize=6.3, handlelength=.8, columnspacing=.65, handletextpad=.3, labelspacing=.25, borderpad=.25, borderaxespad=.3)
fig.text((XC[0]-.37)/W, (Y1+S/2)/H, r'$\mathcal{E}-\mathcal{E}_{\mathrm{EC}}(\mathsf{\nu})$ (mRy)', rotation=90, va='center', ha='center', fontsize=8)
TW = DATA/'stiffness'
scan = json.loads((TW/'scan_summary.json').read_text()); tensor = json.loads((TW/'summary.json').read_text())
assert scan['all_converged'] and scan['max_residual'] < 5e-10 and tensor['tensor_all_converged']
_ss = [r for r in FILL['rows'] if r.get('phase') == 'SS' and abs(r['nu']-NU0) < 1e-9][0]
assert abs(scan['e0_Ry']-_ss['energy_Ry']) < 2e-9, (scan['e0_Ry'], _ss['energy_Ry'])     # same state as the nu=0.905 point of (a)
rho_s = float(np.mean(tensor['helicity_eigenvalues_Ry']))
tw = axes_inches(fig, [XC[0], Y2, S, S])
for axis, mk, mfc in [('x', 'o', PURPLE), ('y', 's', 'none')]:
    pts = [q for q in scan['points'] if q['axis'] == axis]
    qq = np.r_[[-q['aq'] for q in pts[::-1]], 0., [q['aq'] for q in pts]]
    de = np.r_[[q['dE_minus_Ry'] for q in pts[::-1]], 0., [q['dE_plus_Ry'] for q in pts]]*1e6
    tw.plot(qq, de, ls='none', marker=mk, ms=2.6 if mk == 'o' else 3.4, mec=PURPLE, mfc=mfc, mew=.6, zorder=3, label=rf'$q\parallel {axis}$')
qmax = max(scan['steps'])*1.08; ql = np.linspace(-qmax, qmax, 201)
tw.plot(ql, 1e6*.5*np.pi*rho_s*ql**2, '-', color=redblue.tint(PURPLE, .45), lw=.8, zorder=1)
tw.set_xlim(-qmax, qmax); tw.set_ylim(-.06*1e6*.5*np.pi*rho_s*qmax**2, None)
tw.set_xticks([-.1, 0, .1]); tw.set_xticklabels(['−0.1', '0', '0.1'])
tw.set_xlabel(r'$aq$', labelpad=1); tw.set_ylabel(r'$\Delta\mathcal{E}_*$ ($\mu$Ry)', fontsize=8)
tw.yaxis.set_label_coords(-.37/S, .5); tw.yaxis.label.set_va('center'); tw.tick_params(labelsize=7, pad=2)
tw.legend(loc='upper center', bbox_to_anchor=(.5, .97), ncol=1, frameon=False, fontsize=6.5, handlelength=.8, handletextpad=.4,
          labelspacing=.45, borderpad=.25, borderaxespad=.3)
tw.text(.5, .66, rf'$\rho_s={1e3*rho_s:.3f}$ mRy', transform=tw.transAxes, ha='center', va='top', fontsize=6.5)
for letter, yy in (('a', Y1+S+.37), ('b', Y2+S+.17)):
    fig.text((XC[0]-.42)/W, yy/H, f'({letter})', fontsize=7.7, ha='left', va='top')
energy_meta = dict(displayed_nu=sorted({r['nu'] for r in rows}), rows=[{k: r[k] for k in ('id', 'nu', 'phase', 'energy_Ry', 'delta_mRy', 'coherence', 'cdw_e', 'cdw_h', 'seed', 'n_certified', 'n_trials', 'residual')} for r in rows_all],
                   missing_results=FILL['missing_results'], rho_s_mRy=1e3*rho_s, helicity_eigenvalues_mRy=[1e3*x for x in tensor['helicity_eigenvalues_Ry']],
                   twist_steps=scan['steps'], twist_max_residual=scan['max_residual'],
                   ss_minus_dwc_mRy=_ss['delta_mRy']-[r for r in rows if r['phase'] == 'dWC'][0]['delta_mRy'], ss_minus_ec_mRy=_ss['delta_mRy'])
redblue.arial_kpoints(fig)
out = REPO/'output'/'FigS7.pdf'
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=1200)
plt.close(fig)
print(out)
