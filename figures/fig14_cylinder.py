"""Fig. 12: tube under pressure (Section 8.4)."""
import csv, collections, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.tri import Triangulation
from style import *
H = collections.defaultdict(list); [H[r["case"]].append({k: float(v or "nan") if k != "case" else v for k, v in r.items()}) for r in csv.DictReader(open(DATA/"fig14_history.csv"))]; Z = np.load(DATA/"fig14_shapes.npz")
GN = .2774; C0, C90 = "#6A3D9A", OPENING
fig = plt.figure(figsize=(WIDTH, 4.75)); T = lambda x, y, s: fig.text(x, y, s, fontsize=9.5, weight="bold")
# (a) tube
T(.004, .963, "(a) Tube with an axial notch"); ax = fig.add_axes([.0, .52, .5, .42]); ax.set_axis_off(); ax.set_aspect("equal"); R, L = 50., 100.
az, el = np.deg2rad([-62, 24]); ex = np.array([-np.sin(az), np.cos(az), 0]); f = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)]); ey = np.cross(f, ex)
# tube axis along global y, notch on top-front generator (angle a0 from vertical, towards the viewer)
a0 = np.deg2rad(38); pt = lambda s, y: np.stack([R*np.sin(np.asarray(s)/R+a0), np.broadcast_to(y, np.shape(s))*1., R*np.cos(np.asarray(s)/R+a0)], -1); nn = lambda s: np.stack([np.sin(np.asarray(s)/R+a0), 0*np.asarray(s), np.cos(np.asarray(s)/R+a0)], -1); Q = lambda P: np.stack([P@ex, P@ey], -1)
S = np.linspace(-np.pi*R, np.pi*R, 721); vis = nn(S)@f > 0; light = np.array([.35, -.35, .87]); base = np.array(mpl.colors.to_rgb("#D8CDE8"))
for i in range(720):
    if vis[i] or vis[i+1]: q = Q(np.array([pt(S[i], -L), pt(S[i+1], -L), pt(S[i+1], L), pt(S[i], L)])); b = .72+.3*max(0, nn(S[i])@light); c = np.clip(base*b, 0, 1); ax.fill(q[:, 0], q[:, 1], fc=c, ec=c, lw=.3, zorder=2, rasterized=True)
for y in (-L, L): q = Q(pt(S, y)); ff = (np.array([0, np.sign(y), 0])@f) > 0; (ax.fill(q[:, 0], q[:, 1], fc="#EDE8F3", ec=INK, lw=.8, zorder=3) if ff else ax.plot(np.where(vis, q[:, 0], np.nan), q[:, 1], c=INK, lw=.8, zorder=3))
for side in (np.argmax(vis), len(vis)-1-np.argmax(vis[::-1])): q = Q(np.array([pt(S[side], -L), pt(S[side], L)])); ax.plot(q[:, 0], q[:, 1], c=INK, lw=.8, zorder=3)
yy = np.linspace(-L, L, 2)
for s in np.arange(-150, 151, 10): 
    if nn(s)@f > .05: q = Q(np.array([pt(s, 25.), pt(s, L)])); ax.plot(q[:, 0], q[:, 1], c=FIBRE, lw=.45, alpha=.7, zorder=3)
for y in np.arange(-95, -20, 8): q = Q(pt(S[vis], y)); ax.plot(q[:, 0], q[:, 1], c=FIBRE, lw=.45, alpha=.7, zorder=3)
q = Q(np.array([pt(0., -10.), pt(0., 10.)])); ax.plot(q[:, 0], q[:, 1], c=INK, lw=2.6, zorder=6); 
q0 = Q(pt(0., 0.)); ax.annotate("notch, 20 mm", q0, xytext=(q0[0]-52, 82), fontsize=8.5, ha="center", va="bottom", arrowprops=dict(arrowstyle="-", lw=.6, color=INK, shrinkB=2), zorder=9)
p = Q(pt(-28., 70.)); ax.text(*Q(pt(30., 62.)), r"$\theta=0^\circ$", fontsize=9, ha="center", va="center", zorder=8, bbox=dict(fc="white", ec="none", pad=1, alpha=.85)); ax.text(*Q(pt(30., -58.)), r"$\theta=90^\circ$", fontsize=9, ha="center", va="center", zorder=8, bbox=dict(fc="white", ec="none", pad=1, alpha=.85))
c = Q(np.array([0., -L, 0.])) if (np.array([0, -1, 0])@f) > 0 else Q(np.array([0., L, 0.])); yend = -L if (np.array([0, -1, 0])@f) > 0 else L
for a in np.arange(0, 360, 45): d = np.array([np.sin(np.deg2rad(a)), 0, np.cos(np.deg2rad(a))]); p0, p1 = Q(np.array([0, yend, 0])+d*18), Q(np.array([0, yend, 0])+d*44); ax.annotate("", xy=p1, xytext=p0, zorder=7, arrowprops=dict(arrowstyle="-|>", color=OPENING, lw=1, mutation_scale=7, shrinkA=0, shrinkB=0))
ax.text(*c, "$p$", color=OPENING, fontsize=10, ha="center", va="center", zorder=8); e0, e1 = Q(np.array([0, yend*1.12, 0])), Q(np.array([0, yend*1.5, 0]))
ax.set_xlim(-125, 125); ax.set_ylim(-88, 98)
# (b) pressure against growth
T(.509, .963, "(b) Pressure during crack growth"); ax = fig.add_axes([.58, .605, .405, .335]); g = lambda c, m: np.array([[m*r["En"]/GN, r["pressure"]] for r in H[c]])
for c, m, col, ls in (("tube_flat_90", 1, C90, "--"), ("tube_r50_90", 1, C90, "-"), ("tube_flat_0", 2, C0, "--"), ("tube_r50_0", 2, C0, "-")):
    d = g(c, m); jump = c.endswith("_0"); e = d[:-1] if jump else d; ax.plot(e[:, 0], e[:, 1], c=col, ls=ls, lw=1.3)
    if jump: ax.plot(d[-2:, 0], d[-2:, 1], c=col, ls=":", lw=.9); ax.plot(*d[-1], "o", c=col, ms=3.2, mfc=col if ls == "-" else "white")
    if c == "tube_flat_90": ax.annotate("", xy=(1.5, d[-1, 1]), xytext=d[-1], arrowprops=dict(arrowstyle="-|>", color=col, lw=.9, ls=":", mutation_scale=7, shrinkA=0)); ax.text(1.6, d[-1, 1], "unstable", fontsize=8, color=col, va="center")
    print(c, "max", d[:, 1].max(), "end", d[-1])
ax.set(xlim=(0, 6), ylim=(0, 1.2)); ax.set_xlabel("crack growth at each tip (mm)", labelpad=1); ax.set_ylabel("pressure (MPa)", labelpad=2)
ax.legend([Line2D([], [], c=C90, lw=1.4), Line2D([], [], c=C0, lw=1.4), Line2D([], [], c=INK, lw=1.2), Line2D([], [], c=INK, lw=1.2, ls="--")], [r"$\theta=90^\circ$", r"$\theta=0^\circ$", "tube", "flat plate"], fontsize=7.5, loc="upper right", bbox_to_anchor=(1, .87), borderpad=0, labelspacing=.25, handlelength=2)
# (c) crack fields
T(.004, .465, "(c) Crack at the last state, tube"); cm = mpl.colors.LinearSegmentedColormap.from_list("o", ["#F3F1F6", "#F0B27F", OPENING, "#8A3B00"]); lev = np.linspace(0, 1, 21)
for col, (cs, title) in enumerate((("r50_theta90", r"$\theta=90^\circ$"), ("r50_theta0", r"$\theta=0^\circ$"))):
    X, Tr = Z[cs+"_X"], Z[cs+"_T"]; cen = X[Tr].mean(1); keep = (cen[:, 0] < 9) & (abs(cen[:, 1]-10) < 6); Tr = Tr[keep]
    for j, nm in enumerate(("outer face", "middle", "inner face")):
        k = 2-j; ax = fig.add_axes([(.098, .358)[col], .315-.115*j, (.25, .13)[col], .1]); ax.set_aspect("equal"); v = np.clip(Z[f"{cs}_n{k}"].astype(float), 0, 1)
        for sg in (1, -1): ax.tricontourf(Triangulation(sg*X[:, 0], X[:, 1], Tr if sg > 0 else Tr[:, ::-1]), v, levels=lev, cmap=cm, extend="max")
        ax.plot([0, 0], [7, 10], c=INK, lw=1.6, solid_capstyle="butt"); ax.set_xlim(*((-6.6, 6.6), (-1.6, 2.0))[col]); ax.set_ylim(8.4, 12.4) if col else ax.set_ylim(9, 11.6)
        ax.set_xticks([]); ax.set_yticks([]); [s.set_linewidth(.5) for s in ax.spines.values()]; [s.set_visible(True) for s in ax.spines.values()]
        if col == 0: ax.text(-.03, .5, nm, transform=ax.transAxes, ha="right", va="center", fontsize=8)
        if j == 0: ax.set_title(title, fontsize=9, pad=3)
        if j == 2: b = (3.6, 5.6) if col == 0 else (.55, 1.55); yb = ax.get_ylim()[0]+.35; ax.plot(b, [yb, yb], c=INK, lw=1.4); ax.text(np.mean(b), yb+.12, f"{b[1]-b[0]:.0f} mm", fontsize=7, ha="center", va="bottom")
# (d) bars
T(.509, .465, "(d) Pressure at the start of growth"); ax = fig.add_axes([.58, .085, .405, .345])
for i, (a, c) in enumerate((("0", C0), ("90", C90))):
    P = [max(r["pressure"] for r in H["tube_flat_"+a][:15]), max(r["pressure"] for r in H["tube_r50_"+a][:16])]
    ax.bar(i-.19, P[0], .34, fc="white", ec=c, lw=1.1, hatch="////"); ax.bar(i+.19, P[1], .34, color=c, lw=0); print(a, P, P[1]/P[0])
    for x, v in zip((i-.19, i+.19), P): ax.text(x, v+.02, f"{v:.2f}" if v > 1 else f"{v:.3f}", ha="center", fontsize=8)
    ax.text(i+.19, P[1]+.12, rf"$\times\,${P[1]/P[0]:.2f}", ha="center", fontsize=9, color=c)
ax.set(xticks=(0, 1), xticklabels=[r"$\theta=0^\circ$ (axial fibres)", r"$\theta=90^\circ$ (circumferential)"], ylim=(0, 1.22), xlim=(-.55, 1.55)); ax.set_ylabel("pressure (MPa)", labelpad=2); ax.legend([plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="////"), plt.Rectangle((0, 0), 1, 1, fc=INK)], ["flat plate", "tube"], fontsize=7.5, loc="upper left", borderpad=0, handlelength=1.4)
save(fig, "fig14_cylinder.pdf", dpi=400)
X, u = Z["r50_theta90_X"], Z["r50_theta90_u"]; s = X[:, 0]/50; ur = u[:, 0]*np.cos(s)+u[:, 1]*np.sin(s); i = lambda x, y: np.argmin(np.hypot(X[:, 0]-x, X[:, 1]-y)); print("radial", {k: round(float(ur[i(*k)]), 4) for k in ((0, 0), (0, 10), (0, 30), (0, 100), (30, 0), (157, 0), (157, 100))})
X, u = Z["r50_theta0_X"], Z["r50_theta0_u"]; s = X[:, 0]/50; ur = u[:, 0]*np.cos(s)+u[:, 1]*np.sin(s); print("radial0", {k: round(float(ur[i(*k)]), 4) for k in ((0, 0), (0, 10), (0, 30), (0, 100), (30, 0), (157, 0))})
