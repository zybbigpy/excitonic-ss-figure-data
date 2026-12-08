"""Shared drawing helpers for the manuscript figures (axes in inches, colorbars, band paths, energy panel)."""
from pathlib import Path
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.patches import Polygon, Ellipse
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import manuscript_style as style
from manuscript_palette import BLUE,RED,PURPLE

rows=[]   # energy rows drawn by draw_energy(); set by the calling script
style.use()

def axes_inches(fig,rect):
    w,h=fig.get_size_inches()
    return fig.add_axes(np.array(rect)/[w,h,w,h])

def horizontal_colorbar(fig,mappable,rect,ticks,label,*,pi_labels=False):
    """Use physical dimensions and common typography for all Fig. 3 scales."""
    from matplotlib.ticker import FormatStrFormatter
    ca=axes_inches(fig,rect)
    cb=fig.colorbar(mappable,cax=ca,orientation='horizontal',ticks=ticks)
    if pi_labels:cb.ax.set_xticklabels([r'$-\pi$','0',r'$\pi$'])
    else:cb.ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    cb.ax.tick_params(labelsize=6,length=1.25,width=.45,direction='in',pad=1)
    cb.ax.set_title(label,fontsize=6.5,pad=3)
    cb.outline.set_linewidth(.45)
    return cb

def band_path(N, B):
    nodes = np.array([[0,0],[N//3,N//3],[N//2,0],[0,0]])
    pts, ticks = [], [0]
    for a,b in zip(nodes[:-1],nodes[1:]):
        n = int(np.gcd.reduce(abs(b-a)))
        pts.extend(a+np.arange(n)[:,None]*(b-a)/n)
        ticks.append(len(pts))
    pts.append(nodes[-1]);pts=np.rint(pts).astype(int)
    idx=pts[:,0]%N*N+pts[:,1]%N
    cart=pts/N@B
    x=np.r_[0,np.cumsum(np.linalg.norm(np.diff(cart,axis=0),axis=1))]
    return idx,x,np.array(ticks)


def draw_energy(fig,rect,*,compact=False):
    left,bottom,width,height=rect
    upper_fraction,lower_fraction=(.38,.57) if compact else (.32,.63)
    etop=axes_inches(fig,[left,bottom+height*(1-upper_fraction),width,height*upper_fraction])
    e=axes_inches(fig,[left,bottom,width,height*lower_fraction])
    markers={'SS':('D',PURPLE,'#343434',10),'mWC':('^','#B3B3B3','#5A5A5A',15),
             'EC':('o',BLUE,'none',9),'dWC':('s',RED,'#343434',19)}
    upper_min=2.5 if compact else 3.5
    for ax in [etop,e]:
        for nu in [.79,1.]:ax.axvline(nu,color='.6',ls='--',lw=.65,zorder=0)
        for phase,(marker,fc,ec,size) in markers.items():
            # Draw each point only on its branch, preventing clipped marker
            # fragments from leaking across the break after size reduction.
            rr=[r for r in rows if r['phase']==phase and
                (r['delta_mRy']>=upper_min if ax is etop else r['delta_mRy']<=2.25)]
            ax.scatter([r['nu'] for r in rr],[r['delta_mRy'] for r in rr],
                       marker=marker,s=size,facecolors=fc,edgecolors=ec,linewidths=.4,zorder=5)
        ax.set_xlim(.63,1.12)
    etop.set_ylim(upper_min,32);etop.set_yticks([10,20,30])
    e.set_ylim(-1.35,2.25);e.set_yticks([-1,0,1,2])
    e.axhline(0,color='.65',lw=.65,zorder=1)
    e.set_xticks([.7,.79,.9,1.,1.1],['0.7','0.79','0.9','1','1.1'])
    e.set_xlabel(r'$\mathsf{\nu}$',labelpad=2)   # serif-italic nu (manuscript_style mathtext.sf)
    etop.spines['bottom'].set_visible(False);e.spines['top'].set_visible(False)
    etop.tick_params(axis='x',bottom=False,labelbottom=False);e.tick_params(axis='x',top=False)
    kw=dict(marker=[(-1,-.6),(1,.6)],markersize=4,ls='none',color='k',mec='k',mew=.7,clip_on=False)
    etop.plot([0,1],[0,0],transform=etop.transAxes,**kw);e.plot([0,1],[1,1],transform=e.transAxes,**kw)
    handles=[Line2D([],[],ls='none',marker=m,ms=3.5,mfc=fc,mec=ec,mew=.4,label=label)
             for phase,label in [('SS','SS(K)'),('EC','EC'),('mWC','mdWC'),('dWC','dWC')]
             for m,fc,ec,_ in [markers[phase]]
             ]
    legend_position=dict(loc='lower center',bbox_to_anchor=(.5,1.02)) if compact else dict(loc='upper right')
    energy_legend=etop.legend(handles=handles,**legend_position,ncol=2,
               frameon=True,facecolor='white',edgecolor='none',fontsize=6.3,handlelength=.8,
               columnspacing=.65,handletextpad=.3,labelspacing=.25,borderpad=.25,borderaxespad=.3)
    for text in energy_legend.get_texts():
        if text.get_text()=='dWC':text.set_color(RED)
    w,h=fig.get_size_inches()
    fig.text((left-.37)/w,(bottom+height/2)/h,r'$E-E_{\mathrm{EC}}(\mathsf{\nu})$ (mRy/pair)',rotation=90,va='center',ha='center',fontsize=8)
    return etop,e
