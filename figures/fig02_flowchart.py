"""Fig. 2: solution procedure."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from style import *
fig = plt.figure(figsize=(WIDTH, 6.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 130), ylim=(0, 135)); ax.set_axis_off()
BLUE, RED, GREEN = "#E3EEF6", "#F8E6DC", "#E0F1EA"
def box(x, y, w, h, title, lines="", fc="white", ec=INK, fs=8.6, z=5):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=.9, zorder=z))
    n = lines.count("\n")+1 if lines else 0
    if lines:
        ax.text(x, y+h/2-1.6, title, ha="center", va="top", fontsize=9.2, weight="bold", zorder=z+1)
        ax.text(x, (y-h/2+y+h/2-4.6)/2, lines, ha="center", va="center", fontsize=fs, zorder=z+1, linespacing=1.35)
    else: ax.text(x, y, title, ha="center", va="center", fontsize=9.2, weight="bold", zorder=z+1)
def dia(x, y, w, h, text):
    ax.add_patch(Polygon([(x-w/2, y), (x, y+h/2), (x+w/2, y), (x, y-h/2)], closed=True, fc="#FFF9E3", ec=INK, lw=.9, zorder=5, joinstyle="round"))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.6, zorder=6, linespacing=1.25)
def path(*p, c=INK, lab=None, at=None, ha="center"):
    ax.plot(*zip(*p[:-1]), c=c, lw=1, zorder=4, solid_joinstyle="round") if len(p) > 2 else None
    ax.annotate("", xy=p[-1], xytext=p[-2], zorder=4, arrowprops=dict(arrowstyle="-|>", color=c, lw=1, mutation_scale=9, shrinkA=0, shrinkB=0))
    if lab: ax.text(*at, lab, fontsize=8.4, color=c, ha=ha, va="center", zorder=7, style="italic")
def frame(x0, y0, x1, y1, fc, text, right=False):
    ax.add_patch(FancyBboxPatch((x0, y0), x1-x0, y1-y0, boxstyle="round,pad=0,rounding_size=2", fc=fc, ec="none", zorder=1 if fc == "#F6F6F6" else 2))
    ax.text(x1-1.6 if right else x0+1.6, y1-1.6, text, fontsize=8.8, color=GREY, va="top", ha="right" if right else "left", zorder=3)
X = 63
frame(3, 11.5, 127, 116, "#F6F6F6", "loop over openings, $n=1,2,\\ldots$"); frame(33, 44.5, 124.5, 97.5, "#E9EDF0", "alternate minimisation, $j=1,2,\\ldots$", True)
box(X, 127, 76, 12, "Start", "surface, mesh, ply data;  $\\phi_X=0$ everywhere\nelastic solution sets the first opening increment")
box(X, 105.5, 60, 11.5, "Next opening", "$\\delta_{n+1}=\\delta_n+\\Delta\\delta$;  new unknown: load factor $\\lambda$")
box(X, 85.5, 56, 14.5, "Displacements at fixed cracks", "find $\\mathbf{u},\\boldsymbol{\\rho},\\lambda$ with residual $\\mathbf{R}=\\mathbf{0}$ and $c(\\mathbf{u})=\\delta_{n+1}$\n(Newton's method with bordered system)", BLUE)
box(X, 67, 56, 14.5, "Cracks at fixed displacements", "minimise $\\Pi$ over $\\phi_f,\\phi_n,\\phi_s$\nsubject to $\\phi^{\\,n}\\leq\\phi\\leq1$", RED)
dia(X, 52, 44, 13, "converged?\n(three conditions)")
box(108, 67, 28, 14.5, "Extrapolate", "next start value\nfor the crack fields", "white")
box(X, 34, 60, 14.5, "Accept", "$\\phi^{\\,n+1}=\\phi$  (new lower bound)\nstore loads, energies, crack length; choose $\\Delta\\delta$", GREEN)
dia(X, 18.5, 40, 11, "end of the study?")
box(X, 5, 30, 7, "End")
box(20, 67, 21, 20, "Reject", "restore state $n$\nhalve $\\Delta\\delta$\nnever repeat\nthis opening", "white")
path((X, 121), (X, 111.25)); path((X, 99.75), (X, 92.75)); path((X, 78.25), (X, 74.25)); path((X, 59.75), (X, 58.5)); path((X, 45.5), (X, 41.25), lab="yes", at=(X+2, 43), ha="left")
path((X, 26.75), (X, 24)); path((X, 13), (X, 8.5), lab="yes", at=(X+2, 10.3), ha="left")
path((X+22, 52), (108, 52), (108, 59.75), lab="no", at=(X+25, 53.6)); path((108, 74.25), (108, 87), (X+28, 87), lab="$j\\to j+1$", at=(107, 89), ha="right")
path((X-28, 85.5), (20, 85.5), (20, 77), lab="solver fails", at=(31.5, 87.2), ha="right")
path((X-22, 52), (20, 52), (20, 57), lab="too slow at a large $\\Delta\\delta$", at=(39.5, 50.1), ha="right")
path((13, 77), (13, 105.5), (X-30, 105.5)); path((X-20, 18.5), (6, 18.5), (6, 107.5), (X-30, 107.5), lab="no,  $n\\to n+1$", at=(X-23, 20.2), ha="right")
save(fig, "fig02_flowchart.pdf")
