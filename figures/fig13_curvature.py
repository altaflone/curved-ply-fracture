"""Fig. 11: curved panels (Section 8.3)."""
import csv, collections, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection
from style import *
H = collections.defaultdict(list); [H[r["case"]].append(r) for r in csv.DictReader(open(DATA/"fig13_history.csv"))]; Z = np.load(DATA/"fig13_shapes.npz")
g = lambda c, *k: np.array([[float(r[q] or "nan") for q in k] for r in H[c]])
RC = {"flat": "#999999", "100": "#C9A0DC", "50": "#8E4BB8", "25": "#2B1246"}; lab = {"flat": "flat", "100": "100 mm", "50": "50 mm", "25": "25 mm"}
fig = plt.figure(figsize=(WIDTH, 4.9)); T = lambda x, y, s: fig.text(x, y, s, fontsize=9.5, weight="bold")
# (a) panels
T(.004, .965, "(a) Panels (radius 25 mm)"); R = 25.; r0 = lambda x: np.stack([R*np.sin(x[:, 0]/R), x[:, 1], R*(np.cos(x[:, 0]/R)-1)], -1); N = lambda x: np.stack([np.sin(x[:, 0]/R), 0*x[:, 0], np.cos(x[:, 0]/R)], -1)
az, el = np.deg2rad([-52, 26]); ex = np.array([-np.sin(az), np.cos(az), 0]); f = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)]); ey = np.cross(f, ex); Q = lambda P: np.stack([np.atleast_2d(P)@ex, np.atleast_2d(P)@ey], -1)
base, hot = (np.array(mpl.colors.to_rgb(c)) for c in ("#D8CDE8", OPENING))
name = lambda r, load, metric="": f"panel_flat_{load}{metric}" if r == "flat" else f"panel_r{r}_{load}{metric}"
def ar(ax, p, q, c=OPENING, lw=1.3): ax.annotate("", xy=q, xytext=p, annotation_clip=False, zorder=20, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=9, shrinkA=0, shrinkB=0))
for i, (cfg, title) in enumerate((("axial", "axial load"), ("circumferential", "circumferential load"))):
    ax = fig.add_axes([.0+.245*i, .55, .25, .375]); ax.set_axis_off(); ax.set_aspect("equal"); k = "r25_"+cfg; X, Tr = Z[k+"_X"].astype(float), Z[k+"_T"]; P = r0(X); n = np.maximum.reduce([Z[k+f"_n{j}"] for j in range(3)]).astype(float); w = np.clip(n[Tr].mean(1), 0, 1)[:, None]
    nn = np.cross(P[Tr[:, 1]]-P[Tr[:, 0]], P[Tr[:, 2]]-P[Tr[:, 0]]); nn /= np.linalg.norm(nn, axis=1)[:, None]; s = .78+.22*abs(nn@f)[:, None]; rgb = np.clip((base*(1-w)+hot*w)*s, 0, 1); o = np.argsort((P[Tr]@f).mean(1))
    ax.add_collection(PolyCollection(Q(P)[Tr][o], facecolors=rgb[o], edgecolors=rgb[o], linewidths=.15, zorder=3, rasterized=True)); t = np.linspace(0, 36, 50); E = [np.c_[t, 0*t], np.c_[0*t+36, t], np.c_[t, 0*t+36], np.c_[0*t, t]]
    for j, e in enumerate(E): q = Q(r0(e)); fixed = j == (0 if cfg == "axial" else 3); ax.plot(q[:, 0], q[:, 1], c=INK, lw=2.6 if fixed else .7, zorder=6, solid_capstyle="butt")
    for c in np.arange(-36, 36, 6): e = np.c_[t, t+c]; e = e[(e[:, 1] >= 0) & (e[:, 1] <= 36)]; q = Q(r0(e)); ax.plot(q[:, 0], q[:, 1], c=FIBRE, lw=.35, alpha=.55, zorder=4)
    sl = np.c_[np.linspace(0, 9, 20), 0*np.linspace(0, 9, 20)+18] if cfg == "axial" else np.c_[0*np.linspace(0, 9, 20)+18, np.linspace(0, 9, 20)]; q = Q(r0(sl)); ax.plot(q[:, 0], q[:, 1], c="white", lw=2.2, zorder=5); ax.plot(q[:, 0], q[:, 1], c=INK, lw=.6, zorder=5)
    for m in (8, 28):
        if cfg == "axial": a = r0(np.array([[m, 36.]])); d = np.array([[0, 1., 0]])
        else: a = r0(np.array([[36., m]])); d = np.array([[np.cos(36/R), 0, -np.sin(36/R)]])
        ar(ax, Q(a+1.5*d)[0], Q(a+10*d)[0])
    q = Q(P); ax.set_xlim(q[:, 0].min()-3, q[:, 0].max()+(9 if cfg == "axial" else 6)); ax.set_ylim(q[:, 1].min()-(4 if cfg == "axial" else 10), q[:, 1].max()+(6 if cfg == "axial" else 3)); fig.text(.012+.25*i, .925, title, fontsize=8.5, color=INK)
# (b) load
T(.509, .965, "(b) Load against displacement"); ax = fig.add_axes([.58, .61, .405, .335])
for r, c in RC.items():
    d = g(name(r, "circumferential"), "displacement_mm", "load_N"); ax.plot(d[:, 0], d[:, 1]/1e3, c=c, lw=1.2)
    d = g(name(r, "axial"), "displacement_mm", "load_N"); ax.plot(d[:, 0], d[:, 1]/1e3, c=c, lw=1, ls="--")
ax.set(xlim=(0, .36), ylim=(0, 1.75)); ax.set_xlabel("displacement of the loaded edge (mm)", labelpad=1); ax.set_ylabel("load (kN)", labelpad=2)
ax.legend([Line2D([], [], c=c, lw=1.4) for c in RC.values()]+[Line2D([], [], c=INK, lw=1.2), Line2D([], [], c=INK, lw=1, ls="--")], [("radius " if i == 1 else "")+l for i, l in enumerate(lab.values())]+["circumferential load", "axial load"], fontsize=7.5, loc="upper right", borderpad=0, labelspacing=.25, handlelength=2)
# (c) asymmetry
T(.004, .465, "(c) Crack on the inner face minus outer face"); ax = fig.add_axes([.075, .095, .405, .345])
for r in ("25", "50", "100"):
    for v, ls, lw in (("", "-", 1.2), ("_midsurface_metric", ":", 1.4)): d = g(name(r, "circumferential", v), "mean_n", "asym_n"); d = d[d[:, 0] > .08]; ax.plot(d[:, 0], -d[:, 1], c=RC[r], ls=ls, lw=lw)
    d = g(name(r, "axial"), "mean_n", "asym_n"); d = d[d[:, 0] > .08]; ax.plot(d[:, 0], -d[:, 1], c=RC[r], ls="--", lw=.9)
ax.plot([.08, 1.25], [0, 0], c=RC["flat"], lw=1.2); ax.set(xlim=(0, 1.25), ylim=(-.1, 3.1)); ax.set_xlabel(r"mean crack field, $\int\bar\phi_n\,\mathrm{d}A$ (mm$^2$)", labelpad=1); ax.set_ylabel("difference / mean", labelpad=2)
ax.legend([Line2D([], [], c=INK, lw=1.2), Line2D([], [], c=INK, lw=1.4, ls=":"), Line2D([], [], c=INK, lw=.9, ls="--")], ["circumferential load", "  same, reduced metric", "axial load"], fontsize=7.5, loc="upper right", borderpad=0, labelspacing=.25, handlelength=2); ax.text(.95, .08, "flat", fontsize=8, color=GREY)
# (d) contributions
def at(c, v, k): d = g(c, "mean_n", k); d = d[~np.isnan(d[:, 1])]; return float(np.interp(v, d[:, 0], d[:, 1]))
T(.509, .465, "(d) Contributions (circumferential load)"); ax = fig.add_axes([.58, .095, .405, .345])
for i, r in enumerate(("100", "50", "25")):
    full, red = -at(name(r, "circumferential"), 1., "asym_n"), -at(name(r, "circumferential", "_midsurface_metric"), 1., "asym_n"); ax.bar(i, red, .55, color=RC[r], alpha=.75, lw=0); ax.bar(i, full-red, .55, bottom=red, color=OPENING, lw=0); ax.text(i, full+.03, f"+{100*(full/red-1):.0f} %" if full/red > 1.01 else f"+{100*(full/red-1):.1f} %", ha="center", fontsize=8.5, color=OPENING)
    print(r, "circ full", round(full, 4), "reduced", round(red, 4), "%.2f%%" % (100*(full/red-1)), "axial", round(-at(name(r, "axial"), 1., "asym_n"), 4), round(-at(name(r, "axial", "_midsurface_metric"), 1., "asym_n"), 4))
ax.set(xticks=range(3), xticklabels=["100 mm", "50 mm", "25 mm"], ylim=(0, 1.42), xlim=(-.6, 2.6)); ax.set_xlabel("radius", labelpad=1); ax.set_ylabel("difference / mean at 1 mm$^2$", labelpad=2)
ax.legend([plt.Rectangle((0, 0), 1, 1, fc=OPENING), plt.Rectangle((0, 0), 1, 1, fc=RC["50"], alpha=.75)], ["metric through the thickness", "bending"], fontsize=7.5, loc="upper left", borderpad=0, labelspacing=.25, handlelength=1.2)
for r in RC: print(r, {c: [round(at(name(r, c), v, "load_N"), 1) for v in (.1, .6, 1.)] for c in ("circumferential", "axial")}, "max circ", g(name(r, "circumferential"), "load_N").max())
save(fig, "fig13_curvature.pdf", dpi=400)
