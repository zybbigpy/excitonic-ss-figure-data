"""Manuscript palette: electron blue, hole red, supersolid violet.

patch() applies these colours at run time to helper modules that define their own defaults;
arial_kpoints() sets Gamma/K/M labels in upright Arial.
"""
import numpy as np
import matplotlib.colors as mc
ELECTRON = BLUE = '#2D5987'
HOLE = RED = '#B8322D'
PURPLE = '#6A4C93'          # supersolid / pairing
MWC = '#B3B3B3'

def tint(color, f):
    c = np.array(mc.to_rgb(color)); return mc.to_hex(c + (1 - c) * f)

PHASE_COLORS = {'EC': BLUE, 'dWC': RED, 'SS': PURPLE, 'mWC': MWC}
PHASE_FILL = {'EC': tint(BLUE, .68), 'dWC': tint(RED, .72), 'SS': tint(PURPLE, .72), 'mWC': '#E5E5E5'}

def patch(*modules):
    for m in modules:
        for k, v in dict(BLUE=BLUE, RED=RED, PURPLE=PURPLE, E_COL=BLUE, H_COL=RED, SS_COL=PURPLE,
                         PHASE_COLORS=PHASE_COLORS, PHASE_FILL=PHASE_FILL).items():
            if hasattr(m, k): setattr(m, k, v)

# High-symmetry labels in upright Arial instead of Computer Modern math.
KPOINT_TEXT = {r'$\Gamma$': 'Γ', r'$K$': 'K', r'$M$': 'M'}

def _arial(s):
    for a, b in KPOINT_TEXT.items():
        s = s.replace(a, b)
    return s

def arial_kpoints(fig):
    """Rewrite Gamma/K/M labels (tick labels, texts, legends) as plain Arial text."""
    from matplotlib.ticker import FixedFormatter, FuncFormatter
    texts = list(fig.texts)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            f = axis.get_major_formatter()
            if isinstance(f, FixedFormatter):
                f.seq = [_arial(s) for s in f.seq]
            elif isinstance(f, FuncFormatter) and not getattr(f, '_arial', False):
                # matplotlib >= 3.x stores set_ticklabels() strings in a FuncFormatter
                g = FuncFormatter(lambda x, pos, f=f: _arial(f(x, pos))); g._arial = True
                axis.set_major_formatter(g)
        texts += ax.texts
        if ax.get_legend() is not None:
            texts += ax.get_legend().get_texts()
    for lg in fig.legends:
        texts += lg.get_texts()
    for t in texts:
        new = _arial(t.get_text())
        if new != t.get_text():
            t.set_text(new); t.set_fontfamily('Arial')
