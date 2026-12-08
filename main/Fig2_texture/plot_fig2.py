"""Fig. 2: energetics and real-space structure of the SS(K) at lambda=1.5, m_h/m_e=0.5, d/a=0.365.

(a) energy per pair relative to the EC versus filling nu; (b) relaxed twist energy; (c,d) electron and hole
densities; (e,f) phase and magnitude of the pair component Phi_0; (g,h) the same for Phi_1. Wyckoff positions
1a, 1b, 1c and the loop winding numbers of the phase fields are marked.

Data (data/):
  representative_uniform_fk.json       HFB energies of all phases on the uniform nu grid (field 'selected')
  stiffness/scan_summary.json          relaxed twist energies E_*(K+q)-E_*(K) along x and y
  stiffness/summary.json               helicity-modulus tensor (rho_s = mean eigenvalue)
  realspace_fourier_coefficients_fk.npz Fourier coefficients of densities and pair field, nu=0.79 SS(K) state
  handedness_K_Kp.json                 loop and triangle winding numbers of the pair phase (P=K state)
"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
DATA=HERE/'data'
sys.path.insert(0,str(REPO/'common'))
from panels import *
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FormatStrFormatter
import matplotlib.patheffects as pe
from realspace import evaluate
from manuscript_palette import VACANCY,PHASE_CMAP,AMPLITUDE_COLORS
OFF=.12   # extra room between row 1 x-labels and the row-2 scales
DROP=.07  # bottom margin trimmed (row 3 and legend move down)
G23=.06   # rows 2-3 gap trimmed
SHIFT=OFF-DROP-G23   # net shift of rows 1-2
S=1.34                       # panel side (in)
X=[.52,2.22,3.74,5.26]       # column left edges (in)
Y2=.45                       # row 2 bottom: maps with scales above
LH=S                     # line-plot height: frees room for the nu label and the (b) legend
Y1=2.32                      # row 1 bottom: leaves room for row-1 x labels above the row-2 scales
W,H=6.75,Y1+S+.42
fig=plt.figure(figsize=(W,H))
import panels as _panels, redblue
redblue.patch(_panels)
BLUE,RED=redblue.BLUE,redblue.RED
VARIANT='grid'   # uniform 0.05 grid in nu
assert VARIANT in ('grid','grid+079')
_uniform=json.loads((DATA/'representative_uniform_fk.json').read_text())
assert _uniform['all_six_new_starts_certified'] and not _uniform['missing_computations']
_grid=[round(.65+.05*i,2) for i in range(10)]
assert _uniform['uniform_nu_grid']==_grid
_keep=set(_grid)|({.78,.79} if VARIANT=='grid+079' else set())
_panels.rows=[r for r in _uniform['selected'] if r['nu'] in _keep]
assert {r['nu'] for r in _panels.rows}==_keep and len({(r['phase'],r['nu']) for r in _panels.rows})==len(_panels.rows)
assert all(r['branch']=='K' for r in _panels.rows if r['phase']=='SS') and not any(2.25<r['delta_mRy']<3.5 for r in _panels.rows)
SUFFIX=''
from matplotlib.colors import PowerNorm
from redblue import PURPLE
panel_side=S
atop,abottom=draw_energy(fig,[X[0],Y1+S-LH,S,LH],compact=True)
for _lg in [ax.get_legend() for ax in fig.axes if ax.get_legend()]+list(fig.legends):
    for _t in _lg.get_texts(): _t.set_color('k')
spectrum=axes_inches(fig,[X[0],Y2,S,LH])
colorbar_size=[.50,.035]
colorbar_rects={}
# (b) relaxed twist energy e_*(K+q)-e_*(K), self-consistent at every q (N_G=37)
STIFF=DATA/'stiffness'
scan=json.loads((STIFF/'scan_summary.json').read_text())
tensor=json.loads((STIFF/'summary.json').read_text())
assert scan['all_converged'] and scan['max_residual']<5e-10
rho_s=float(np.mean(tensor['helicity_eigenvalues_Ry']))
for axis,mk,mfc in [('x','o',PURPLE),('y','s','none')]:
    pts=[p for p in scan['points'] if p['axis']==axis]
    qq=np.r_[[-p['aq'] for p in pts[::-1]],0.,[p['aq'] for p in pts]]
    de=np.r_[[p['dE_minus_Ry'] for p in pts[::-1]],0.,[p['dE_plus_Ry'] for p in pts]]*1e6
    spectrum.plot(qq,de,ls='none',marker=mk,ms=2.6 if mk=='o' else 3.4,mec=PURPLE,mfc=mfc,mew=.6,zorder=3,
                  label=rf'$q\parallel {axis}$')
qmax=max(scan['steps'])*1.08
qline=np.linspace(-qmax,qmax,201)
spectrum.plot(qline,1e6*.5*np.pi*rho_s*qline**2,'-',color=redblue.tint(PURPLE,.45),lw=.8,zorder=1)
spectrum.set_xlim(-qmax,qmax);spectrum.set_ylim(-.06*1e6*.5*np.pi*rho_s*qmax**2,None)
spectrum.set_xticks([-.1,0,.1]);spectrum.set_xticklabels(['\u22120.1','0','0.1'])
spectrum.set_xlabel(r'$aq$',labelpad=1);spectrum.set_ylabel(r'$\Delta\mathcal{E}_*$ ($\mu$Ry)',fontsize=8)
spectrum.yaxis.set_label_coords(-.37/S,.5); spectrum.yaxis.label.set_va('center')
spectrum.legend(loc='upper center',bbox_to_anchor=(.5,.97),ncol=1,frameon=False,fontsize=6.5,
                handlelength=.8,handletextpad=.4,labelspacing=.45,borderpad=.25,borderaxespad=.3)
spectrum.text(.5,.66,rf'$\rho_s={1e3*rho_s:.3f}$ mRy',transform=spectrum.transAxes,ha='center',va='top',fontsize=6.5)
for ax in [atop,abottom,spectrum]:ax.tick_params(labelsize=7,pad=2)
b=axes_inches(fig,[X[1],Y1,S,S])   # (c) n_e
c=axes_inches(fig,[X[1],Y2,S,S])   # (d) n_h
d=axes_inches(fig,[X[3],Y1,S,S])   # (g) theta_2
e=axes_inches(fig,[X[3],Y2,S,S])   # (h) |Phi_2|
g=axes_inches(fig,[X[2],Y1,S,S])   # (e) theta_1
h=axes_inches(fig,[X[2],Y2,S,S])   # (f) |Phi_1|
LX=[X[0]-.42,X[1]-.17,X[2]-.17,X[3]-.17]
T1,T2=Y1+S+.37,Y2+S+.17
panel_label_positions={   # top-to-bottom, then left-to-right
    'a':[LX[0],T1],'b':[LX[0],T2],'c':[LX[1],T1],'d':[LX[1],T2],
    'e':[LX[2],T1],'f':[LX[2],T2],'g':[LX[3],T1],'h':[LX[3],T2]}
for letter,(px,py) in panel_label_positions.items():
    fig.text(px/W,py/H,f'({letter})',fontsize=7.7,ha='left',va='top')

# Real-space fields of the nu=0.79 SS(K) state, evaluated exactly from its Fourier coefficients
grid=np.linspace(-1.55,1.55,2201)
with np.load(DATA/'realspace_fourier_coefficients_fk.npz') as _z:
    dens,pair=evaluate({k:_z[k] for k in _z.files},grid)
xxr,yyr = np.meshgrid(grid,grid)
component = 1   # dominant spinor component of the pair field
mag = abs(pair[...,component])
minor = 1-component
assert component==1   # Phi_2 = lower spinor entry dominates; Phi_1 = upper entry
zero = np.unravel_index(np.argmin(xxr**2+yyr**2),xxr.shape)
gauge = float(np.angle(pair[zero][component]))
phase = np.angle(pair[...,component]*np.exp(-1j*gauge))
amplitude_fraction=abs(pair[...,component])/abs(pair[...,component]).max()
# Phase is undefined at zeros. Fade continuously below the same 3% scale
# rather than creating hard, jagged holes or interpolating wrapped angles.
fade=np.clip(amplitude_fraction/.03,0,1)
fade=fade*fade*(3-2*fade)
def sequential(name,color):
    return LinearSegmentedColormap.from_list(name,['#FFFFFF',color])
def shade(color,f):
    c=np.array(matplotlib.colors.to_rgb(color));return tuple(c*f)
def ramp(name,color):
    # white -> semantic color -> darker shade, for a saturated maximum
    return LinearSegmentedColormap.from_list(name,[(0,'#FFFFFF'),(.65,color),(1,shade(color,.70))],N=4096)
import os
STYLE='V'
light=lambda name,color: LinearSegmentedColormap.from_list(name,['#FFFFFF',color],N=4096)
VIO=PURPLE; SLATE='#2F3A45'
if STYLE in ('L','L2','L3'):   # L2/L3: ramp tops and the phase centre lightened by 20% / 35% toward white
    _t={'L':0.,'L2':.20,'L3':.35}[STYLE]; _lt=lambda c: redblue.tint(c,_t) if _t else c
    cm_e,cm_h,cm_p=light('e',_lt(BLUE)),light('h',_lt(RED)),light('p',_lt(PURPLE)); _c0=_lt(PURPLE); _end='#F4EFF3'
elif STYLE=='V':
    cm_e,cm_h,cm_p=light('e',BLUE),light('h',RED),light('p',VIO); _c0=VIO; _end='#F2F0F5'
else:
    cm_e=cm_h=cm_p=light('n',SLATE); _c0=SLATE; _end='#F2F2F2'
density_norm=PowerNorm(.5,vmin=0,vmax=6)
_stops=[_end,redblue.tint(BLUE,.40),_c0,redblue.tint(RED,.35),_end]
cyclic=LinearSegmentedColormap.from_list('cyc_'+STYLE,list(zip([0,1/6,1/2,5/6,1],_stops)),N=4096)
phase_norm=Normalize(-np.pi,np.pi)
phase_rgb=cyclic(phase_norm(phase))[...,:3]
phase_rgb=phase_rgb*fade[...,None]+1-fade[...,None]
# minor component, same gauge (fixed by Phi_2 at the central site); fade relative to its own maximum
phase1 = np.angle(pair[...,minor]*np.exp(-1j*gauge))
mag1 = abs(pair[...,minor])
fade1=np.clip(mag1/mag1.max()/.03,0,1);fade1=fade1*fade1*(3-2*fade1)
phase1_rgb=cyclic(phase_norm(phase1))[...,:3]*fade1[...,None]+1-fade1[...,None]
mag1_max=float(np.ceil(mag1.max()*100)/100)
image_options=dict(origin='lower',extent=(-1.55,1.55,-1.55,1.55),
                   interpolation='none',resample=False)
images = [
    b.imshow(dens[0],cmap=cm_e,norm=density_norm,**image_options),
    c.imshow(dens[2],cmap=cm_h,norm=density_norm,**image_options),
    ScalarMappable(norm=phase_norm,cmap=cyclic),
    e.imshow(mag,cmap=cm_p,vmin=0,vmax=3.3,**image_options),
    ScalarMappable(norm=phase_norm,cmap=cyclic),
    h.imshow(mag1,cmap=cm_p,vmin=0,vmax=mag1_max,**image_options),
]
d.imshow(phase_rgb,**image_options)
g.imshow(phase1_rgb,**image_options)
for ax in [b,c,d,e,g,h]:
    ax.set(aspect='equal',xlim=(-1.55,1.55),ylim=(-1.55,1.55),
           xticks=[-1,0,1],yticks=[-1,0,1])
    ax.tick_params(labelsize=7,pad=2)
    if ax in [b,d,g]: ax.tick_params(labelbottom=False)
    else: ax.set_xlabel(r'$x/a_c$',labelpad=1)
    if ax in [b,c]: ax.set_ylabel(r'$y/a_c$',labelpad=0)
    else: ax.tick_params(labelleft=False)

b.text(.04,.965,'Electron',transform=b.transAxes,ha='left',va='top',color=BLUE,fontsize=7)
c.text(.04,.965,'Hole',transform=c.transAxes,ha='left',va='top',color=RED,fontsize=7)

# Each real-space scale is centered above its own panel, like the scale of (b).
CB_LABELS=[r'$n_e/n$',r'$n_h/n$',r'$\theta_1$',r'$|\Phi_1|/n$',r'$\theta_0$',r'$|\Phi_0|/n$']
for letter,ax,im,ticks,label in zip('cdghef',[b,c,d,e,g,h],images,
        [[0,1,3,6],[0,1,3,6],[-np.pi,0,np.pi],[0,1,2,3],[-np.pi,0,np.pi],[0,.1]],
        CB_LABELS):
    box=ax.get_position();rect=[box.x0*W+(panel_side-colorbar_size[0])/2,box.y1*H+.118,*colorbar_size]
    colorbar_rects[letter]=rect
    horizontal_colorbar(fig,im,rect,ticks,label,pi_labels=letter in 'eg')

# Wyckoff positions (units a_c, lattice site at the origin)
_h3=1/np.sqrt(3); _s3=np.sqrt(3)/2
# ITA labels of plane group p3 in the paper's basis a1=a_c(1/2,-sqrt3/2), a2=a_c(1/2,sqrt3/2):
#   1b=(1/3,2/3) -> (1/2,+1/(2 sqrt3)) = (0,-1/sqrt3)+a2 (lower centre); 1c=(2/3,1/3) -> (1/2,-1/(2 sqrt3)) = (0,+1/sqrt3)+a1 (upper centre)
WYCK={'1a':((0.,0.),'o',3.0),'1c':((0.,_h3),'s',2.7),'1b':((0.,-_h3),'D',2.5)}
_halo=[pe.Stroke(linewidth=1.5,foreground='white'),pe.Normal()]
# windings from the handedness analysis of the same P=K state (loop windings at r=0.1 a_c and 0.2 a_c agree)
_HAND=json.loads((DATA/'handedness_K_Kp.json').read_text())['K']
_JSON_NAME={'1a':'site','1b':'hollow_b','1c':'hollow_c'}
_thalo=[pe.Stroke(linewidth=.9,foreground='white',alpha=.85),pe.Normal()]
def wyckoff(ax,component=None,label_dx=None):
    for key,((x0,y0),mk,ms) in WYCK.items():
        ax.plot([x0],[y0],ls='none',marker=mk,ms=ms,mfc='none',mec='k',mew=.55,zorder=6,path_effects=_halo,clip_on=True)
        ax.text(x0-(label_dx or {}).get(key,.14),y0,'$\\mathrm{1}'+key[1]+'$',fontsize=6.2,ha='right',va='center',color='k',zorder=7,path_effects=_thalo)
        if component is not None:
            w=_HAND['loop_winding_ccw'][_JSON_NAME[key]]
            assert abs(w['r0.1ac'][component]-w['r0.2ac'][component])<1e-6
            n=int(round(w['r0.1ac'][component]))
            if n: ax.text(x0+.14,y0,f'{n:+d}'.replace('-','−'),fontsize=6.2,ha='left',va='center',zorder=7,path_effects=_thalo)
for _ax in (b,c,h,e): wyckoff(_ax)         # (c) n_e, (d) n_h, (f) |Phi_0|, (h) |Phi_1|
wyckoff(g,component=0)                     # (e) theta_0
wyckoff(d,component=1)                     # (g) theta_1; 1c label at the same offset as in the other maps
# (g): theta_1 at the three sites of the upper triangle and the arrow around 1c, as in SM Fig. S5(b)
_q=_HAND['translation_phase_over_2pi_3']
def _tex(v): return {0:'0',1:r'$2\pi/3$',2:r'$-2\pi/3$'}[int(round(v))%3]
for (x0,y0),v in [((0.,0.),0),((.5,_s3),_q[1]),((-.5,_s3),-_q[0])]:
    if (x0,y0)==(0.,0.): d.text(.20,-.16,_tex(v),fontsize=6.4,ha='center',va='center',color='white',zorder=7)
    else: d.text(x0,y0+.20,_tex(v),fontsize=6.4,ha='center',va='center',color='#202020',zorder=7)
_ccw=_HAND['site_triangle_winding']['hollow_c']['ccw_winding'][1]>0
_cx,_cy,_rad=0.,_h3,.42   # arrow radius .42 (SM: .30) so the 1c label sits inside it
_t0,_t1=(np.deg2rad(45),np.deg2rad(315)) if _ccw else (np.deg2rad(315),np.deg2rad(45))
_tt=np.linspace(_t0,_t1,60)
d.plot(_cx+_rad*np.cos(_tt[:-3]),_cy+_rad*np.sin(_tt[:-3]),color='#202020',lw=.7,zorder=6)
d.annotate('',xy=(_cx+_rad*np.cos(_tt[-1]),_cy+_rad*np.sin(_tt[-1])),xytext=(_cx+_rad*np.cos(_tt[-6]),_cy+_rad*np.sin(_tt[-6])),
           arrowprops=dict(arrowstyle='-|>',color='#202020',lw=.7,mutation_scale=6,shrinkA=0,shrinkB=0),zorder=6)
_ylab=[t for t in fig.texts if 'mRy/pair' in t.get_text()]; assert len(_ylab)==1
_ylab[0].set_text(r'$\mathcal{E}-\mathcal{E}_{\mathrm{EC}}(\mathsf{\nu})$ (mRy)')   # v35
out=REPO/'output'/'Fig2.pdf'
out.parent.mkdir(exist_ok=True)
redblue.arial_kpoints(fig)
fig.canvas.draw();_r=fig.canvas.get_renderer()
def _bb(t): return t.get_window_extent(_r)
_cbtitles=[ax.title for ax in fig.axes if ax.get_title() in CB_LABELS]
_xlabels=[ax.xaxis.label for ax in fig.axes if ax.get_xlabel()]
_ticklabels=[t for ax in fig.axes for t in ax.get_xticklabels() if t.get_text()]
for t in _cbtitles:
    for u in _xlabels+_ticklabels:
        assert not _bb(t).overlaps(_bb(u)),('overlap',t.get_text(),u.get_text())
print('layout audit ok; H =',H)
redblue.arial_kpoints(fig)
from matplotlib.transforms import Bbox
fig.canvas.draw();_r=fig.canvas.get_renderer()
BOTTOM=min(_bb(u).y0 for u in _xlabels)/fig.dpi-.05   # trim the strip the legend used
keep=Bbox([[0,BOTTOM],[W,H]])
fig.savefig(out,dpi=1200,bbox_inches=keep)
print('size (in):',W,round(H-BOTTOM,3))
plt.close(fig)
print(out)
