"""Shared panel helpers (panel titles, outline colour) used by the phase-map style figures."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from panels import *  # noqa: F401,F403  (style.use(), helpers, data loaders)
import panels as _panels

# Companion-paper colors
E_COL = '#0878B6'      # electron / EC marker
H_COL = '#F58220'      # hole / dWC marker
E_SLAB = '#5FA3CC'
H_SLAB = '#F3A261'
SPACER = '#D7D7D7'
SS_COL = '#8C2981'     # supersolid marker
MWC_COL = '#9E9E9E'    # metallic crystal marker
PHASE_FILL = {'EC': '#AECBE1', 'dWC': '#F1CEAD', 'SS': '#DCC4E6', 'mWC': '#E5E5E5'}
OUTLINE = '#4C4C4C'

# Keep the shared drawing helpers consistent with the new palette.
_panels.BLUE, _panels.RED, _panels.PURPLE = E_COL, H_COL, SS_COL


def tint(color, f):
    """Mix a color with white (f=0 -> color, f=1 -> white)."""
    c = np.array(matplotlib.colors.to_rgb(color))
    return tuple(c + (1 - c) * f)


def panel_title(fig, ax, letter, text=None, *, dy=0.04):
    """'(a) text' above the upper-left corner of an axis."""
    w, h = fig.get_size_inches()
    box = ax.get_position()
    s = f'({letter})' + (f' {text}' if text else '')
    fig.text(box.x0 - 0.0 / w, box.y1 + dy / h, s, ha='left', va='bottom', fontsize=8)


def top_colorbar(fig, ax, mappable, ticks, ticklabels=None, *, width=0.42, height=0.05, dy=0.05):
    """Small colorbar above the upper-right corner of an axis, ticks on top."""
    w, h = fig.get_size_inches()
    box = ax.get_position()
    x1, y1 = box.x1 * w, box.y1 * h
    ca = axes_inches(fig, [x1 - width, y1 + dy, width, height])
    cb = fig.colorbar(mappable, cax=ca, orientation='horizontal', ticks=ticks)
    if ticklabels is not None:
        cb.ax.set_xticklabels(ticklabels)
    else:
        from matplotlib.ticker import FormatStrFormatter
        cb.ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    cb.ax.xaxis.set_ticks_position('top')
    cb.ax.tick_params(labelsize=style.CBAR_TICK_SIZE + 0.5, length=1.5, width=.5, pad=1,
                      direction='in', top=True, bottom=False)
    cb.outline.set_linewidth(.5)
    return cb
