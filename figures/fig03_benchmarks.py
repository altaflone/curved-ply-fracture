"""Fig. 3: elastic benchmarks (Section 6.1)."""
import csv, numpy as np, matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from style import *
Z = np.load(DATA/"fig03_shapes.npz")
C = list(csv.DictReader(open(DATA/"fig03_convergence.csv"))); K = list(csv.DictReader(open(DATA/"fig03_cantilever.csv")))
fig = plt.figure(figsize=(WIDTH, 3.95)); W = .225; X0 = [.052, .295, .538, .790]; SH = "#6A3D9A"
cylx = lambda R: lambda x: np.stack([x[:, 1], -R*np.sin(x[:, 0]/R), R*np.cos(x[:, 0]/R)], -1)
sph = lambda x: 10*np.stack([np.sin(x[:, 0]/10)*np.cos(x[:, 1]/10), np.sin(x[:, 0]/10)*np.sin(x[:, 1]/10), np.cos(x[:, 0]/10)], -1)
def cam(az, el):
    a, e = np.deg2rad([az, el]); ex = np.array([-np.sin(a), np.cos(a), 0]); f = np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])
    return ex, np.cross(f, ex), f
def draw(ax, P, T, view, fc, ec, lw, alpha=1, z=1, light=True):
    ex, ey, f = view; q = np.stack([P@ex, P@ey], -1); n = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None]
    s = .80+.20*abs(n@f) if light else np.ones(len(T)); o = np.argsort((P[T]@f).mean(1)); c = np.array(mpl.colors.to_rgb(fc))
    ax.add_collection(PolyCollection(q[T][o], facecolors=[(*np.clip(c*k, 0, 1), alpha) for k in s[o]] if fc != "none" else "none", edgecolors=ec, linewidths=lw, zorder=z)); return q
def outline(ax, fn, x0, x1, y0, y1, view, U=None, **k):
    t = np.linspace(0, 1, 60); ex, ey, _ = view
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        p = fn(np.stack([a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1])], -1)); ax.plot(p@ex, p@ey, **k)
def arr(ax, p, q, c=OPENING): ax.annotate("", xy=q, xytext=p, zorder=20, annotation_clip=False, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, mutation_scale=9, shrinkA=0, shrinkB=0))
def note(ax, P, view, txt, off, c=GREY, ha="center"):
    p = np.array([P@view[0], P@view[1]]); s = ax.get_xlim()[1]-ax.get_xlim()[0]; ax.annotate(txt, xy=p, xytext=p+np.array(off)*s, fontsize=7.5, color=c, ha=ha, va="center", zorder=21, annotation_clip=False, linespacing=.95, arrowprops=dict(arrowstyle="-", color=c, lw=.5, shrinkB=0, shrinkA=1))
def panel(i, title):
    ax = fig.add_axes([X0[i]-.045, .555, W+(.02 if i < 3 else .005), .345]); ax.set_axis_off(); ax.set_aspect("equal"); fig.text(X0[i]-.047, .955, f"({'abcd'[i]}) {title}", fontsize=9, weight="bold"); return ax
def fit(ax, *P, m=.10):
    a = np.concatenate(P); lo, hi = a.min(0), a.max(0); d = (hi-lo).max()*m; ax.set_xlim(lo[0]-d, hi[0]+d); ax.set_ylim(lo[1]-d, hi[1]+d)
# shapes
for i, (nm, title, fn, view, sc) in enumerate((("roof", "Roof", cylx(25), cam(-38, 28), 15), ("cylinder", "Pinched cylinder", cylx(300), cam(-38, 24), 4e6), ("hemisphere", "Pinched hemisphere", sph, cam(32, 26), 22))):
    ax = panel(i, title); X, T, U = Z[nm+"_X"], Z[nm+"_T"], Z[nm+"_U"]; P = fn(X); D = P+sc*U; x0, y0 = X.min(0); x1, y1 = X.max(0)
    q0 = P@np.stack(view[:2]).T; q = draw(ax, D, T, view, "#D8CDE8", SH, .18, z=3); fit(ax, q0, q); outline(ax, fn, x0, x1, y0, y1, view, color=INK, lw=.7, ls=(0, (4, 2)), zorder=10)
    F = lambda a, b: fn(np.array([[a, b]]))[0]; pr = lambda p: np.array([p@view[0], p@view[1]])
    if i == 0:
        note(ax, F(x1*.12, y1), view, "diaphragm", (.06, .17)); note(ax, F(x1, y1*.35), view, "free edge", (-.02, -.20))
        for a in (.2, .5): p = pr(F(x1*.35, y1*a)); arr(ax, p+[0, 7], p)
        ax.text(*(pr(F(x1*.35, y1*.2))+[-1, 8.3]), "self-weight", fontsize=7.5, color=OPENING, ha="center", zorder=20)
    if i == 1:
        p = pr(F(0, 0)); arr(ax, p+[0, 62], p); note(ax, F(x1*.72, y1), view, "diaphragm", (.24, -.16))
    if i == 2:
        a, b = F(x1, 0), F(x1, y1); arr(ax, pr(a), pr(a*1.34)); arr(ax, pr(b*1.34), pr(b)); note(ax, F(x0, y1*.5), view, "18° hole", (.02, .12))
ax = panel(3, "Rolled strip"); X, T = Z["roll_X"], Z["roll_T"]; P = np.column_stack([X, 0*X[:, 0]]); view = cam(-68, 20); qs = [P@np.stack(view[:2]).T]
draw(ax, P, T, view, "#EEEEEE", GREY, .25, z=1)
for k, s in enumerate((4, 8, 16, 32)): qs.append(draw(ax, P+Z[f"roll_U{s}"], T, view, "#D8CDE8", SH, .22, z=2+k))
fit(ax, *qs, m=.06)
for lab, s in (("45°", 4), ("90°", 8), ("180°", 16), ("360°", 32)):
    p = (P+Z[f"roll_U{s}"]); e = p[X[:, 0] > 11.99].mean(0); q = np.array([e@view[0], e@view[1]]); o = {4: (.8, -.6), 8: (.9, -.5), 16: (-.2, -.75), 32: (-.2, 1.0)}[s]; ax.text(*(q+o), lab, fontsize=7.5, color=SH, ha="center", va="center", zorder=30)
# convergence
ref = {("roof", .25): .3024, ("cylinder", 3.): 1.8248e-5, ("hemisphere", .04): .094}
lab = {"roof": ("$h=0.25$", "$h=0.025$"), "cylinder": ("$h=3$", "$h=0.3$"), "hemisphere": ("$h=0.4$", "$h=0.04$")}
out = []
for i, pb in enumerate(("roof", "cylinder", "hemisphere")):
    ax = fig.add_axes([X0[i]+.012, .115, .175, .37]); ax.axhline(1, c=GREY, lw=.6, zorder=0)
    hs = sorted({float(r["thickness"]) for r in C if r["problem"] == pb}, reverse=True)
    for h, c in zip(hs, (INK, SH)):
        rows = [r for r in C if r["problem"] == pb and float(r["thickness"]) == h]; best = max(rows, key=lambda r: (int(r["degree"]), int(r["dofs"]))); rv = ref.get((pb, h), float(best["displacement"]))
        for p, ls, mk in ((2, "--", "o"), (3, "-", "s")):
            d = sorted((int(r["dofs"]), float(r["displacement"])/rv) for r in rows if int(r["degree"]) == p); ax.plot(*zip(*d), ls=ls, marker=mk, ms=3, mfc="white" if p == 2 else c, mew=.8, c=c, lw=.9)
            out.append((pb, h, p, "published" if (pb, h) in ref else "own finest", d[-1][1]))
    ax.set(xscale="log", ylim=(0, 1.12), xlim=(250, 3.5e5), yticks=[0, .5, 1]); ax.set_xticks([1e3, 1e4, 1e5]); ax.minorticks_off(); ax.set_xlabel("unknowns", labelpad=1)
    if i == 0: ax.set_ylabel("displacement / reference", labelpad=2)
    k0, k1 = (1, 0) if pb == "hemisphere" else (0, 1)
    ax.text(.97, .22, lab[pb][0], color=INK, transform=ax.transAxes, ha="right", fontsize=8.5); ax.text(.97, .09, lab[pb][1], color=SH, transform=ax.transAxes, ha="right", fontsize=8.5)
    if i == 0:
        from matplotlib.lines import Line2D
        ax.legend([Line2D([], [], c=GREY, ls="--", marker="o", ms=3, mfc="white", lw=.9), Line2D([], [], c=GREY, marker="s", ms=3, lw=.9)], ["quadratic", "cubic"], fontsize=7.5, loc="lower right", bbox_to_anchor=(1.04, .30), handlelength=2, borderpad=0, labelspacing=.25)
ax = fig.add_axes([X0[3]+.030, .115, .158, .37])
for p, ls, mk in ((2, "--", "o"), (3, "-", "s")):
    d = np.array([(float(r["angle_rad"]), float(r["tip_error_mm"])) for r in K if int(r["degree"]) == p]); ax.plot(np.degrees(d[:, 0]), d[:, 1]/12*100, ls=ls, marker=mk, ms=2.2, mfc="white" if p == 2 else INK, mew=.7, c=INK, lw=.9); out.append(("cantilever", p, d[:, 1].max()/12*100))
ax.axhline(.5, c=OPENING, lw=.8, ls=":"); ax.text(4, .62, "limit", color=OPENING, fontsize=7.5, va="bottom"); ax.set(yscale="log", ylim=(1e-5, 10), xlim=(0, 365), xticks=[0, 180, 360], xticklabels=["0", "180°", "360°"]); ax.set_yticks([1e-4, 1e-2, 1]); ax.set_yticklabels(["$10^{-4}$", "$10^{-2}$", "1"]); ax.minorticks_off()
ax.set_xlabel("end rotation", labelpad=1); ax.set_ylabel("tip error (% of length)", labelpad=1)
for r in out: print(r)
save(fig, "fig03_benchmarks.pdf")
