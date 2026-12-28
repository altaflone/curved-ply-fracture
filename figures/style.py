"""Common look of the figures, the folder of their data and the function that writes them."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.1, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})
FIBRE, OPENING, SLIDING = "#0072B2", "#D55E00", "#009E73"
INK, GREY, LIGHT, PLY = "#222222", "#777777", "#DDDDDD", "#F4F1EA"
WIDTH = 6.5   # inch, full text width
DATA = Path(__file__).resolve().parents[1]/"data"/"figures"
OUTPUT = Path(__file__).resolve().parent/"output"


def save(fig, name, **options):
    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT/name, **options)
