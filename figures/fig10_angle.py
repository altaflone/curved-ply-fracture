"""Fig. 9: fibre angle (Section 8.1)."""
import csv, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import *
R = list(csv.DictReader(open(DATA/"fig10_curves.csv"))); A = (0, 15, 30, 45, 60, 75, 90)
D = {a: np.array([[float(r[k]) for k in ("opening_mm", "load_N", "Ef", "En", "Es", "crack_mm", "phi_f", "phi_n", "phi_s", "grip_mm")] for r in R if int(r["angle"]) == a]) for a in A}
cs = {r["case"]: r for r in csv.DictReader(open(DATA.parent/"cases.csv"))}; P1 = np.array([float(cs[f"sen_im7_{a}"]["P1"]) for a in A]); PM = np.array([float(cs[f"sen_im7_{a}"]["largest_load"]) for a in A])
C = {a: plt.cm.viridis(.02+.86*i/6) for i, a in enumerate(A)}
fig = plt.figure(figsize=(WIDTH, 2.7)); T = lambda x, s: fig.text(x, .935, s, fontsize=9.5, weight="bold")
ax = fig.add_axes([.075, .15, .24, .74]); T(.004, "(a) Cracks open and cut through")
for a in A[:5]: d = D[a]; n = len(d)-(a in (45, 60)); ax.plot(d[:n, 0], d[:n, 1]/1e3, c=C[a], lw=1.1); ax.plot(d[n-1:, 0], d[n-1:, 1]/1e3, c=C[a], lw=.9, ls=":")
ax.text(.083, 1.56, "60°", color=C[60], fontsize=8.5); ax.legend([Line2D([], [], c=C[a], lw=1.4) for a in (45, 30, 15, 0)], ["45°", "30°", "15°", "0°"], fontsize=8, loc="center", bbox_to_anchor=(.66, .59), borderpad=0, labelspacing=.25, handlelength=1.6); ax.set(xlim=(0, .136), ylim=(0, 1.75), xticks=[0, .05, .1]); ax.set_xlabel("notch opening (mm)", labelpad=1); ax.set_ylabel("load (kN)", labelpad=2)
ax = fig.add_axes([.40, .15, .20, .74]); T(.345, "(b) Fibres bridge the crack")
for a in A[4:]: d = D[a]; n = len(d)-(a == 60); ax.plot(d[:n, 0], d[:n, 1]/1e3, c=C[a], lw=1.1); i = int(np.argmin(abs(d[:, 1]-P1[A.index(a)]))); ax.plot(d[i, 0], d[i, 1]/1e3, "o", c=C[a], ms=3.5)
ax.text(.118, 7.35, "90°", color=C[90], fontsize=8.5); ax.text(.121, 5.75, "75°", color=C[75], fontsize=8.5); ax.text(.085, 1.75, "60°", color=C[60], fontsize=8.5); ax.annotate("first crack", xy=(.0671, 4.03), xytext=(.040, 5.6), fontsize=8, color=GREY, ha="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=.5, shrinkB=3)); ax.set(xlim=(0, .15), ylim=(0, 8.2), xticks=[0, .05, .1]); ax.set_xlabel("notch opening (mm)", labelpad=1); ax.set_ylabel("load (kN)", labelpad=2)
ax = fig.add_axes([.715, .15, .275, .74]); T(.65, "(c) Load and fibre angle"); t = np.linspace(0, 78, 100); ax.plot(t, P1[0]/1e3/np.cos(np.deg2rad(t))**2, c=GREY, lw=.9, ls="--"); ax.plot(A, P1/1e3, "-o", c=INK, ms=4, lw=1.1)
ax.plot(60, PM[4]/1e3, "s", c=OPENING, ms=4.5, mfc="white")
for a, p in zip(A[5:], PM[5:]): ax.plot(a, p/1e3, "s", c=OPENING, ms=4.5, mfc="white"); ax.annotate("", xy=(a, p*1.32/1e3), xytext=(a, p*1.03/1e3), arrowprops=dict(arrowstyle="-|>", color=OPENING, lw=.9, mutation_scale=7))
ax.set(yscale="log", ylim=(.35, 14), xlim=(-4, 95), xticks=(0, 30, 60, 90), yticks=[.5, 1, 2, 5, 10], yticklabels=["0.5", "1", "2", "5", "10"]); ax.minorticks_off(); ax.set_xlabel(r"fibre angle $\theta$ (degrees)", labelpad=1); ax.set_ylabel("load (kN)", labelpad=1)
ax.legend([Line2D([], [], c=INK, marker="o", ms=4), Line2D([], [], ls="", marker="s", c=OPENING, mfc="white", ms=4.5), Line2D([], [], c=GREY, ls="--", lw=.9)], ["first crack", "largest load", r"$\propto1/\cos^2\theta$"], fontsize=7.5, loc="upper left", borderpad=0, labelspacing=.25, handlelength=1.8)
for a, p, q in zip(A, P1, PM): d = D[a][-1]; print(a, round(p, 1), round(p/P1[0], 3), round(1/np.cos(np.deg2rad(a))**2, 3), "largest", round(q, 1), "shares f n s", [round(v/sum(d[2:5]), 4) for v in d[2:5]], "crack", round(d[5], 1), "max phi", D[a][:, 6:9].max(0))
save(fig, "fig10_angle.pdf")
