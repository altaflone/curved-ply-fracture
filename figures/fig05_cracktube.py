"""Fig. 5: cracked isotropic tube (Section 6.3)."""
import csv, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import *
R, solid, shell = np.loadtxt(DATA/"fig05_bulging.csv", delimiter=",", skiprows=1, unpack=True)
print("shell/solid %", 100*(shell/solid-1))
G = [{k: float(v) if v and k != "note" else np.nan for k, v in r.items()} for r in csv.DictReader(open(DATA/"fig05_growth.csv"))]; F = [{k: float(v or "nan") for k, v in r.items()} for r in csv.DictReader(open(DATA/"fig05_reference.csv"))]
lin = lambda a, M: np.sqrt(70000*.16/(np.pi*a))/M/50; a = np.linspace(10, 14, 60); Ma = np.interp(a, [f["a_mm"] for f in F], [f["M_shell"] for f in F]); print("p(10) solid", lin(10, F[0]["M_solid"]), "shell", lin(10, F[0]["M_shell"]))
fig = plt.figure(figsize=(WIDTH, 2.45)); T = lambda x, s: fig.text(x, .935, s, fontsize=9.5, weight="bold")
T(.004, "(a) Elastic bulging factor"); ax = fig.add_axes([.075, .185, .38, .70]); ax.plot(1/np.sqrt(R), solid, "s", c=GREY, ms=6.5, mfc="none", mew=1.1, label="three-dimensional solid"); ax.plot(1/np.sqrt(R), shell, "o", c=FIBRE, ms=3.4, label="shell")
ax.set(xticks=1/np.sqrt(R), xticklabels=[f"{r:g}" for r in R], xlim=(.055, .215), ylim=(1, 2.6)); ax.set_xlabel("radius (mm)", labelpad=1); ax.set_ylabel("$M$", labelpad=2); ax.legend(fontsize=7.5, loc="upper left", borderpad=0, handlelength=1.4)
for r, m, s in zip(R, shell, solid): ax.text(1/np.sqrt(r), m-.09, f"+{100*(m/s-1):.1f} %", fontsize=7.5, color=FIBRE, ha="center", va="top")
T(.509, "(b) Pressure during crack growth, radius 50 mm"); ax = fig.add_axes([.58, .185, .405, .70]); ax.plot(a, lin(a, Ma), c=INK, lw=1.3)
i = next(k for k, g in enumerate(G) if g["largest_phi_n"] > .95); up = np.array([[10, g["pressure_MPa"]] for g in G[:i]]); gr = np.array([[10+g["growth_tip_mm"], g["pressure_MPa"]] for g in G[i:]]); m = up[:, 1].argmax()
ax.plot([10, 10], [0, up[m, 1]], c=OPENING, lw=1.2); ax.plot([10, gr[0, 0]], [up[m, 1], gr[0, 1]], c=OPENING, lw=.9, ls=":"); ax.plot(gr[:-1, 0], gr[:-1, 1], "-o", c=OPENING, lw=1.2, ms=3.2); ax.plot(10, up[m, 1], "^", c=OPENING, ms=5); ax.plot(gr[-2:, 0], gr[-2:, 1], c=OPENING, lw=1.2, clip_on=True)
ax.text(10.18, up[m, 1]+.002, "crack starts, +17 %", fontsize=8, color=OPENING, va="bottom"); ax.text(11.0, .208, "jump", fontsize=8, color=OPENING, va="center")
ax.set(xlim=(9.7, 14), ylim=(.1, .26)); ax.set_xlabel("half crack length $a$ (mm)", labelpad=1); ax.set_ylabel("pressure (MPa)", labelpad=2)
ax.legend([Line2D([], [], c=INK, lw=1.3), Line2D([], [], c=OPENING, lw=1.2, marker="o", ms=3.2)], ["linear fracture mechanics", "computed"], fontsize=7.5, loc="lower left", borderpad=0, labelspacing=.25, handlelength=2)
save(fig, "fig05_cracktube.pdf")
e = np.array([[g["growth_energy_mm"], g["growth_tip_mm"]] for g in G[i:]]); s = np.polyfit(e[:, 1], e[:, 0], 1); print("energy per mm", s, "root", s[0]**.5)
for g in gr[:-1]: print(g, 100*(g[1]/lin(g[0], np.interp(g[0], [f["a_mm"] for f in F], [f["M_shell"] for f in F]))-1))
