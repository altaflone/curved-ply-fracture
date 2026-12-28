"""Fig. 4: cohesive law in bars and strips (Section 6.2)."""
import csv, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from style import *
R = list(csv.DictReader(open(DATA/"fig04_cohesive.csv"))); V = list(csv.DictReader(open(DATA/"fig04_convergence.csv")))
def sel(**k): return np.array([[float(r["stress_ratio"]), float(r["opening_ratio"]), float(r["energy_ratio"])] for r in R if all(r[a] == b for a, b in k.items())])
C = dict(f=FIBRE, n=OPENING, L=SLIDING, T="#7FBF7B"); N = dict(f="fibre", n="opening", L="sliding along fibres", T="sliding across fibres")
fig = plt.figure(figsize=(WIDTH, 4.9))
def head(x, y, t): fig.text(x, y, t, fontsize=9.5, weight="bold", va="bottom")
def thin(d, k):    # points at equal spacing in the opening
    t = np.linspace(d[0, 1], d[-1, 1], k); return d[[np.argmin(abs(d[:, 1]-q)) for q in t]]
# (a) set-up
head(.004, .955, "(a) Tests"); ax = fig.add_axes([.0, .56, .46, .385]); ax.set_axis_off(); ax.set(xlim=(0, 100), ylim=(0, 64))
def arrow(p, q): ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, mutation_scale=8, shrinkA=0, shrinkB=0), annotation_clip=False)
ax.text(3, 61, "Bar, one mechanism at a time", fontsize=8.5, va="top"); ax.add_patch(Rectangle((10, 47), 74, 4.5, fc=PLY, ec=INK, lw=.8)); ax.add_patch(Rectangle((43, 47), 8, 4.5, fc=GREY, alpha=.55, lw=0))
for y in np.arange(44.5, 54.5, 2): ax.plot([7.5, 10], [y-.8, y+1.2], c=INK, lw=.6)
ax.plot([10, 10], [44.5, 54.5], c=INK, lw=1.1); arrow((84, 49.2), (94, 49.2)); ax.text(89, 52.2, r"$\sigma$", ha="center"); ax.text(47, 42.6, "crack band, opening $\\delta$", fontsize=8, ha="center", color=GREY)
ax.text(3, 37, "Shell strips, 20 mm × 0.5 mm × 1 mm", fontsize=8.5, va="top")
for y0, c, ang, tx in ((18, FIBRE, 0, "fibre crack"), (1.5, OPENING, 90, "matrix crack")):
    ax.add_patch(Rectangle((10, y0), 74, 9, fc=PLY, ec=INK, lw=.8)); ax.add_patch(Rectangle((43, y0), 8, 9, fc=c, alpha=.5, lw=0, zorder=3))
    if ang == 0: [ax.plot([10, 84], [y, y], c=FIBRE, lw=.5, alpha=.6) for y in np.linspace(y0+1.2, y0+7.8, 5)]
    else: [ax.plot([x, x], [y0, y0+9], c=FIBRE, lw=.5, alpha=.6) for x in np.arange(12, 84, 2.6)]
    ax.add_patch(Rectangle((7, y0-1), 3, 11, fc=INK, lw=0)); ax.add_patch(Rectangle((84, y0-1), 3, 11, fc=INK, lw=0)); arrow((87, y0+4.5), (96, y0+4.5)); ax.text(47, y0+11.0, tx, color=c, fontsize=8, ha="center", va="center")
# (b) traction law
head(.505, .955, "(b) Traction against opening"); b = fig.add_axes([.565, .615, .415, .325]); head(.004, .465, "(c) Energy of the crack"); c = fig.add_axes([.075, .095, .385, .345])
mk = dict(f="o", n="s", L="^", T="v"); off = 0
for a, k in ((b, 1), (c, 2)):
    x = np.array([0, 1.]); a.plot(x if k == 1 else 1-x, 1-x if k == 1 else x, c=INK, lw=1, zorder=1) if k == 1 else a.plot([0, 1], [0, 1], c=INK, lw=1, zorder=1)
    for j, m in enumerate("fnLT"):
        d = thin(sel(kind="bar", material="im7", mechanism=m, elements_per_length_or_case="80"), 25)[j::4]; e = thin(sel(kind="bar", material="im7", mechanism=m, length_factor="0.75"), 25)[(j+2) % 4::4]
        for q, fc in ((d, C[m]), (e, "white")): a.plot(q[:, 1] if k == 1 else 1-q[:, 0], q[:, 0] if k == 1 else q[:, 2], mk[m], c=C[m], mfc=fc, ms=4, mew=.9, zorder=3)
    for m, case in (("f", "strip_fibre_fine"), ("n", "strip_opening_finest")):
        d = thin(sel(kind="strip", mechanism=m, elements_per_length_or_case=case), 10); a.plot(d[:, 1] if k == 1 else 1-d[:, 0], d[:, 0] if k == 1 else d[:, 2], "x" if m == "f" else "+", c="black", ms=5.5 if m == "f" else 7, mew=.9, zorder=4)
b.set(xlim=(0, 1.02), ylim=(0, 1.05), xticks=[0, .5, 1], yticks=[0, .5, 1]); b.set_xlabel(r"opening $\delta/\delta_c$", labelpad=1); b.set_ylabel(r"traction $\sigma/s$", labelpad=1)
c.set(xlim=(0, 1.02), ylim=(0, 1.05), xticks=[0, .5, 1], yticks=[0, .5, 1]); c.set_xlabel(r"traction lost, $1-\sigma/s$", labelpad=1); c.set_ylabel(r"crack energy $\Gamma/(G_XA)$", labelpad=1)
b.legend([Line2D([], [], c=INK, lw=1)]+[Line2D([], [], ls="", marker=mk[m], c=C[m], ms=4) for m in "fnLT"], ["exact"]+[N[m] for m in "fnLT"], fontsize=7.5, loc="upper right", bbox_to_anchor=(1.03, 1.10), labelspacing=.25, handlelength=1.4, borderpad=0)
c.legend([Line2D([], [], ls="", marker="o", c=GREY, ms=4), Line2D([], [], ls="", marker="o", c=GREY, mfc="white", ms=4, mew=.9), Line2D([], [], ls="", marker="x", c="black", ms=5.5), Line2D([], [], ls="", marker="+", c="black", ms=7)], ["bar, length $\\ell_X$", "bar, length $0.75\\,\\ell_X$", "shell strip, fibre crack", "shell strip, matrix crack"], fontsize=7.5, loc="lower right", bbox_to_anchor=(1.03, -.01), labelspacing=.25, handlelength=1.2, borderpad=0)
# (d) convergence
head(.505, .465, "(d) Error against element size"); a = fig.add_axes([.575, .095, .405, .345])
for key, col, m, lab in (("opening_error", INK, "o", "opening"), ("energy_error", "#6A3D9A", "s", "crack energy")):
    for r, ls, fc in (("0.3", "-", None), ("0.1", "--", "white")):
        p = sorted((float(v["cells_per_length_inverse"]), abs(float(v[key]))) for v in V if v["series"] == "IM7 n, bar" and v["stress_ratio"] == r); a.plot(*zip(*p), ls=ls, marker=m, c=col, ms=4, mfc=fc or col, lw=.9, mew=.9)
        p = sorted((float(v["cells_per_length_inverse"]), abs(float(v[key]))) for v in V if v["series"] == "strip, opening" and v["stress_ratio"] == r); a.plot(*zip(*p), ls=":", marker="+", c=col, ms=7, lw=.7, mew=.9, alpha=1 if r == "0.1" else .0)
h = np.array([.025, .06]); a.plot(h, 3.2e-5*(h/h[0])**2, c=GREY, lw=.8); a.text(.040, 5.0e-5, "slope 2", fontsize=8, color=GREY)
a.set(xscale="log", yscale="log", xlim=(.0105, .2), ylim=(8e-6, .08)); a.set_xticks([.0125, .025, .05, .1]); a.set_xticklabels(["1/80", "1/40", "1/20", "1/10"]); a.minorticks_off(); a.set_xlabel(r"element size / $\ell_n$", labelpad=1); a.set_ylabel("relative error", labelpad=1)
a.legend([Line2D([], [], c=INK, marker="o", ms=4, lw=.9), Line2D([], [], c="#6A3D9A", marker="s", ms=4, lw=.9), Line2D([], [], c=GREY, ls="-", lw=.9), Line2D([], [], c=GREY, ls="--", lw=.9), Line2D([], [], c=GREY, ls=":", marker="+", ms=7, lw=.7)], ["opening", "crack energy", r"at $\sigma=0.3\,s$", r"at $\sigma=0.1\,s$", r"strip, $\sigma=0.1\,s$"], fontsize=7.5, loc="upper left", bbox_to_anchor=(-.01, 1.04), labelspacing=.22, handlelength=2, borderpad=0)
# largest errors of the bars
for hd in ("20", "40", "80"):
    w = [0, 0, 2]
    for mat in ("im7", "hta"):
        for m in "fnLT":
            d = sel(kind="bar", material=mat, mechanism=m, elements_per_length_or_case=hd, length_factor="1"); w[2] = min(w[2], d[:, 0].max()); q = d[(d[:, 0] >= .1) & (d[:, 0] <= .9)]; w[0] = max(w[0], abs(q[:, 1]-1+q[:, 0]).max()); w[1] = max(w[1], abs(q[:, 2]-1+q[:, 0]).max())
    print("bars", hd, "max err opening %.5f energy %.5f, smallest peak %.5f" % tuple(w))
d1, d2 = (max(abs(sel(kind="bar", material=mat, mechanism=m, elements_per_length_or_case="20", length_factor=l)[:, 0].max()) for mat in ("im7", "hta") for m in "fnLT") for l in ("1", "0.75")); print("peaks", d1, d2)
save(fig, "fig04_cohesive.pdf")
