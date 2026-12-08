"""Matplotlib style of the manuscript figures.

Sans-serif text and tick labels (Arial/Helvetica), Arial math, inward major ticks on all four sides,
no minor ticks.
"""
import matplotlib as mpl

HATCH_COLOR = "#595959"


def use():
    """Sizes from the published order-parameter figure (ArialMT 8 pt labels and
    titles, 7.5 pt tick labels, 6 pt colorbar ticks). Figures are drawn at their
    final printed width, so include them without rescaling."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",   # Arial math, matches the Arial text
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "mathtext.sf": "STIXGeneral:italic",   # \mathsf{\nu}: italic nu that cannot be read as v (Arial nu looks like v)
        "mathtext.fallback": "stixsans", "mathtext.cal": "cmsy10",   # calligraphic C, E from CM (custom default is a cursive system font)
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "legend.frameon": True, "legend.framealpha": 1.0, "legend.edgecolor": "0.6",
        "legend.fancybox": False,
        "hatch.color": HATCH_COLOR, "hatch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,     # embed TrueType, editable text
        "savefig.dpi": 600,
    })


CBAR_TICK_SIZE = 6
