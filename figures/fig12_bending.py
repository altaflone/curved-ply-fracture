"""Fig. 10: plate in bending (Section 8.2)."""
import csv, collections, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection
from style import *
H = collections.defaultdict(list); [H[r["case"]].append(r) for r in csv.DictReader(open(DATA/"fig12_history.csv"))]
F = list(csv.DictReader(open(DATA/"fig12_front.csv"))); Z = np.load(DATA/"fig12_shape.npz")
fig = plt.figure(figsize=(WIDTH, 4.9)); T = lambda x, y, s: fig.text(x, y, s, fontsize=9.5, weight="bold")
HC = {.5: "#C9C2DA", 1.: "#9C86C4", 2.: "#6A3D9A", 4.: "#2B1246"}; CASE = {.5: "bending_h0.5", 1.: "bending_h1_lengths0.75", 2.: "bending_h2", 4.: "bending_h4"}
# (a) deformed shape
T(.004, .965, "(a) Notched plate in bending (2 mm)"); ax = fig.add_axes([.0, .535, .49, .42]); ax.set_axis_off(); ax.set_aspect("equal")
az, el = np.deg2rad([-62, 24]); ex = np.array([-np.sin(az), np.cos(az), 0]); f = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)]); ey = np.cross(f, ex); Q = lambda P: np.stack([P@ex, P@ey], -1)
k = "h2_20"; X = np.column_stack([Z[k+"_X"], 0*Z[k+"_X"][:, 0]]).astype(float); Tr = Z[k+"_T"]; U = Z[k+"_u"].astype(float); n = np.maximum(Z[k+"_n0"], Z[k+"_n4"]).astype(float); P = X+U; print("max u", abs(U).max(0))
c = n[Tr].mean(1); o = np.argsort((P[Tr]@f).mean(1)); base = np.array(mpl.colors.to_rgb("#D8CDE8")); hot = np.array(mpl.colors.to_rgb(OPENING)); w = np.clip(c, 0, 1)[:, None]; rgb = base*(1-w)+hot*w
ax.add_collection(PolyCollection(Q(P)[Tr][o], facecolors=rgb[o], edgecolors=rgb[o], linewidths=.15, zorder=3, rasterized=True))
for a, b in (((0, 0), (60, 0)), ((60, 0), (60, 24)), ((60, 24), (0, 24)), ((0, 24), (0, 0))): s = Q(np.array([[*a, 0], [*b, 0]], float)); ax.plot(s[:, 0], s[:, 1], c=INK, lw=.7, ls=(0, (4, 2)), zorder=5)
wall = Q(np.array([[0, -2, -7], [0, 26, -7], [0, 26, 7], [0, -2, 7]], float)); ax.fill(*wall.T, fc="#BBBBBB", ec=INK, lw=.6, zorder=2); q = Q(P); lo, hi = q.min(0), q.max(0); ax.set_xlim(min(wall[:, 0].min(), lo[0])-3, max(hi[0], Q(np.array([[60, 24, 0.]]))[0, 0])+9)
tip = P[(X[:, 0] > 59.99)].mean(0); s = Q(tip[None])[0]; sg = np.sign(U[:, 2][abs(U[:, 2]).argmax()]); ax.annotate("", xy=s+[0, sg*11], xytext=s+[0, sg*1], arrowprops=dict(arrowstyle="-|>", color=OPENING, lw=1.4, mutation_scale=10)); ax.set_ylim(min(lo[1], wall[:, 1].min(), Q(np.array([[60, 0, 0.]]))[0, 1])-4, hi[1]+13)
for t, p, d in (("clamped", wall.mean(0)+np.array([1, -3]), (3, -11)), ("notch, 6 mm", Q(P[(abs(X[:, 0]-10) < .6) & (X[:, 1] < 6)].mean(0)[None])[0], (2, -14)), ("60 mm × 24 mm", Q(np.array([[42, 0, 0.]]))[0], (6, -6))): ax.annotate(t, xy=p, xytext=p+np.array(d), fontsize=8, color=GREY, ha="center", va="center", zorder=8, arrowprops=dict(arrowstyle="-", color=GREY, lw=.5) if t[0] != "6" else None)
# (b) load
T(.509, .965, "(b) Load against deflection (2 mm)"); ax = fig.add_axes([.575, .605, .41, .34]); g = lambda c, a: np.array([[float(r[a]), float(r["load_N"])] for r in H[c]])
for c, col, l in ((CASE[2.], INK, "levels"), ("bending_h2_single_field", OPENING, "one field")): d = g(c, "tip_deflection_mm"); ax.plot(d[:, 0], d[:, 1], "-", marker=".", ms=3.5, c=col, lw=1.1); i = d[:, 1].argmax(); ax.plot(*d[i], "o", c=col, ms=4.5)
ax.text(8.7, 15.9, "one crack field through\nthe thickness, 16.1 N", color=OPENING, fontsize=8, va="center"); ax.text(6.6, 11.6, "this paper, 11.5 N", color=INK, fontsize=8, va="center"); ax.set(xlim=(0, 14.5), ylim=(0, 18)); ax.set_xlabel("tip deflection (mm)", labelpad=1); ax.set_ylabel("load (N)", labelpad=2)
# (c) front
T(.004, .465, "(c) Crack front at the end of the runs"); ax = fig.add_axes([.075, .095, .405, .34])
for h, c in CASE.items():
    r = [x for x in F if x["case"] == c and x["state"] == "end"]; m = int(r[0]["levels"]); y = np.array([[float(x["front_mm"] or 6)-6, int(x["level"])/m-.5] for x in r]); ax.plot(y[:, 0], y[:, 1], "-o", c=HC[h], ms=3.5, lw=1.2, zorder=int(2*h)+2)
ax.axvline(0, c=GREY, lw=.6); ax.set(xlim=(-.4, 12), ylim=(-.53, .53), yticks=[-.5, 0, .5], yticklabels=["tension\nface", "middle", "other\nface"]); ax.set_xlabel("crack length from the notch (mm)", labelpad=1)
ax.legend([Line2D([], [], c=HC[h], marker="o", ms=3.5, lw=1.2) for h in CASE], [f"{h:g} mm" for h in CASE], title="thickness", title_fontsize=8, fontsize=8, loc="upper left", bbox_to_anchor=(.04, .62), borderpad=0, labelspacing=.2, handlelength=1.6)
# (d) profile at largest load
T(.509, .465, "(d) Crack field at the largest load"); ax = fig.add_axes([.59, .095, .395, .34])
for h, c in CASE.items():
    r = [x for x in F if x["case"] == c and "largest" in x["state"]]; m = int(r[0]["levels"]); ax.plot([float(x["max_phi"]) for x in r], [int(x["level"])/m-.5 for x in r], "-o", c=HC[h], ms=3.5, lw=1.2, zorder=int(2*h)+2)
b = max(H["bending_h2_single_field"], key=lambda r: float(r["load_N"])); v = float(b["max_n0"]); print("single field max phi at peak", v); ax.plot([v, v], [-.5, .5], c=OPENING, lw=1.2, ls="--"); ax.text(v-.02, .12, "one field,\n2 mm", color=OPENING, fontsize=8, ha="right")
ax.set(xlim=(0, 1.03), ylim=(-.53, .53), xticks=[0, .5, 1], yticks=[-.5, 0, .5], yticklabels=["tension\nface", "middle", "other\nface"]); ax.set_xlabel(r"largest value of $\phi_n$ in the plate", labelpad=1)
for c in H: d = g(c, "tip_deflection_mm"); i = d[:, 1].argmax(); h = float(c.split("_h")[1].split("_")[0]); print(c, "peak", d[i], "neighbours", d[max(i-1, 0):i+2, 1], "P/h2", d[i, 1]/h**2, "last", d[-1], H[c][-1]["asymmetry"][:6])
save(fig, "fig12_bending.pdf", dpi=400)
