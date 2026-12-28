"""Fig. 7: notched plies, crack paths (Section 7)."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch
from style import *
Z = np.load(DATA/"fig08_paths.npz"); cm = lambda c: LinearSegmentedColormap.from_list("m", [(1, 1, 1, 0), c])
A = (0, 30, 45, 60, 90); LAST = dict(sen=(47, 56, 30, 47, 63), cnt=(25, 35, 42, 40, 120))
CALC = dict(sen=[(.5,), (28.68,), (47.22,), (60.39,), (89.94,)], cnt=[(-.54, .68), (31.14, 31.40), (45.22, 45.70), (60.13, 59.67), ()])
def field(ax, key, n, c):
    X, v = Z[key+"_X"], Z[key+"_"+n].astype(float); m = v > .5
    if m.any(): ax.plot(X[m, 0], X[m, 1], "o", c=c, ms=1.15, mew=0, zorder=3, rasterized=True)
def specimen(ax, kind, a, grips=True):
    ax.add_patch(Rectangle((0, 0), 48, 150, fc=PLY, ec=INK, lw=.7, zorder=1)); t = np.deg2rad(a); n = np.array([-np.sin(t), np.cos(t)]); d = np.array([np.cos(t), np.sin(t)])
    if a == 90: [ax.plot([x, x], [0, 150], c=FIBRE, lw=.3, alpha=.45, zorder=2) for x in range(4, 48, 5)]
    else:
        L = [ax.plot([0, 48], [y, y+48*np.tan(t)], c=FIBRE, lw=.3, alpha=.45, zorder=2)[0] for y in np.arange(-90, 150, 6/np.cos(t))]
        clip = Rectangle((0, 0), 48, 150, transform=ax.transData); [l.set_clip_path(clip) for l in L]
    x0, w = (0, 9.6) if kind == "sen" else (19.2, 9.6); ax.add_patch(Rectangle((x0, 74.4), w, 1.2, fc="white", ec=INK, lw=.5, zorder=6))
    if grips: [ax.add_patch(Rectangle((-1.5, y), 51, 5, fc=INK, lw=0, zorder=7)) for y in (-5, 150)]
if __name__ == "__main__":
    fig = plt.figure(figsize=(WIDTH, 4.55)); fig.text(.004, .965, "(a) Computed cracks", fontsize=9.5, weight="bold")
    for r, kind in enumerate(("sen", "cnt")):
        for i, a in enumerate(A):
            ax = fig.add_axes([.012+.0965*i+.4975*r, .455, .088, .425]); ax.set_aspect("equal"); ax.set_axis_off(); specimen(ax, kind, a)
            for n, c in (("n", OPENING), ("s", SLIDING), ("f", FIBRE)): field(ax, f"{kind}{a}_{LAST[kind][i]}", n, c)
            ax.set(xlim=(-3, 51), ylim=(-6, 156)); fig.text(.012+.0965*i+.4975*r+.044, .885, f"{a}°", ha="center", fontsize=9)
        fig.text(.012+.4975*r+.24, .922, ("edge notch", "centre notch")[r], ha="center", fontsize=9)
    # (b) specimen, drawn lying down
    fig.text(.004, .385, "(b) Specimen (mm)", fontsize=9.5, weight="bold"); ax = fig.add_axes([.0, .0, .60, .375]); ax.set_axis_off(); ax.set_aspect("equal"); ax.set(xlim=(-34, 190), ylim=(-26, 66))
    def dim(p, q, t, off=(0, 0), rot=0): ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="<|-|>", color=GREY, lw=.6, mutation_scale=6, shrinkA=0, shrinkB=0)); ax.text((p[0]+q[0])/2+off[0], (p[1]+q[1])/2+off[1], t, fontsize=8, ha="center", va="center", rotation=rot)
    ax.add_patch(Rectangle((0, 0), 150, 48, fc=PLY, ec=INK, lw=.8)); t = np.deg2rad(45)
    for y in np.arange(-150, 60, 9):
        l, = ax.plot([0, 150], [y, y+150], c=FIBRE, lw=.35, alpha=.5); c = Rectangle((0, 0), 150, 48, transform=ax.transData); l.set_clip_path(c)
    for x in (-9, 150): ax.add_patch(Rectangle((x, -2), 9, 52, fc=INK, lw=0))
    ax.add_patch(Rectangle((74.4, 19.2), 1.2, 9.6, fc="white", ec=INK, lw=.7, zorder=5)); dim((68, 19.2), (68, 28.8), "9.6", (-7, 0)); dim((0, -8), (150, -8), "150", (0, -6)); dim((-15, 0), (-15, 48), "48", (0, 0)); ax.texts[-1].set_bbox(dict(fc="white", ec="none", pad=1))
    ax.annotate("", xy=(180, 24), xytext=(161, 24), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=10)); ax.text(171, 31, "load", fontsize=8, ha="center"); ax.text(-4.5, 56, "fixed", fontsize=8, ha="center"); ax.text(154.5, 56, "pulled, no rotation", fontsize=8, ha="center")
    ax.plot([75, 75], [28.8, 46], c=INK, lw=.7, ls=(0, (3, 2)), zorder=6); ang = np.linspace(np.pi/2, np.pi/4, 20); ax.plot(75+13*np.cos(ang), 28.8+13*np.sin(ang), c=INK, lw=.8, zorder=6); ax.plot([75, 90], [28.8, 43.8], c=FIBRE, lw=1.3, zorder=6); ax.text(81.5, 44.0, r"$\theta$", fontsize=9.5, zorder=7, ha="center", va="center"); ax.text(92, 40, "fibre", color=FIBRE, fontsize=8, zorder=7, bbox=dict(fc=PLY, ec="none", pad=.6))
    # (c) angles
    fig.text(.625, .385, "(c) Crack angle minus fibre angle", fontsize=9.5, weight="bold"); ax = fig.add_axes([.685, .095, .30, .265]); ax.axhline(0, c=GREY, lw=.7)
    for kind, m, dx in (("sen", "o", -1.6), ("cnt", "s", 1.6)):
        for a, v in zip(A, CALC[kind]):
            for q in v: ax.plot(a+dx, q-a, m, c=INK if kind == "sen" else "#6A3D9A", ms=4.5, mfc="white" if kind == "cnt" else INK, mew=1)
    ax.plot(90+1.6, .08, "s", c=SLIDING, ms=4.5, mfc="white", mew=1); ax.set(xlim=(-6, 97), ylim=(-5, 5), xticks=A, yticks=[-5, 0, 5], yticklabels=["−5°", "0", "5°"]); ax.set_xlabel(r"fibre angle $\theta$ (degrees)", labelpad=1)
    ax.legend([Line2D([], [], ls="", marker="o", c=INK, ms=4.5), Line2D([], [], ls="", marker="s", c="#6A3D9A", mfc="white", ms=4.5)], ["edge notch", "centre notch, both tips"], fontsize=7.5, loc="lower center", borderpad=0, labelspacing=.25, ncol=1)
    save(fig, "fig08_paths.pdf", dpi=600)
