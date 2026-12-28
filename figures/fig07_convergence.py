"""Fig. 6: element size and regularisation length (Section 6.4)."""
import csv, collections, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import *
D = collections.defaultdict(list)
for r in csv.DictReader(open(DATA/"fig07_curves.csv")): D[r["case"]].append((float(r["opening_mm"]), float(r["load_N"])))
D = {k: np.array(v) for k, v in D.items()}; P = {r["case"]: float(r["P1"]) for r in csv.DictReader(open(DATA.parent/"cases.csv")) if "6.4" in r["sections"]}
mesh = lambda th, d: f"sen_im7_{th}" + (f"_d{d}" if d != 4 else "")   # elements of l/4 are the standard
at = lambda c, x: float(np.interp(x, D[c][:, 0], D[c][:, 1]))
G = {2: "#C9C2DA", 3: "#9C86C4", 4: "#6A3D9A", 6: "#2B1246"}
fig = plt.figure(figsize=(WIDTH, 4.75)); T = lambda x, y, s: fig.text(x, y, s, fontsize=9.5, weight="bold", va="bottom")
for i, th in enumerate((0, 45)):
    ax = fig.add_axes([.075+i*.505, .60, .405, .335]); T(.004+i*.505, .955, f"({'ab'[i]}) Fibre angle {th}°")
    for d in (2, 3, 4, 6):
        c = D[mesh(th, d)]; end = len(c)-1 if th == 45 and d != 6 else len(c)
        ax.plot(c[:end, 0], c[:end, 1], c=G[d], lw=1.1, zorder=d)
        if th == 45 and d != 6: ax.plot(c[-2:, 0], c[-2:, 1], ls=":", c=G[d], lw=1, zorder=d)
        ax.plot(*c[c[:, 1].argmax()], "o", c=G[d], ms=3, zorder=d+5)
    ax.set(xlim=(0, .136), ylim=(0, None)); ax.set_xlabel("opening of the notch (mm)", labelpad=1); ax.set_ylabel("load (N)", labelpad=1)
    if i == 0: ax.legend([Line2D([], [], c=G[d], lw=1.4) for d in (2, 3, 4, 6)], [f"$\\ell_s/{d}$" for d in (2, 3, 4, 6)], title="element size", title_fontsize=8, fontsize=8, loc="upper right", labelspacing=.2, handlelength=1.6, borderpad=0)
    else: ax.annotate("crack reaches\nthe far edge", xy=(.1203, 200), xytext=(.092, 120), fontsize=7.5, color=GREY, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=.5))
ax = fig.add_axes([.075, .10, .405, .335]); T(.004, .455, "(c) Effect of the element size"); x = [2, 3, 4, 6]
for th, m in ((0, "o"), (45, "s")):
    ax.plot(x, [100*(P[mesh(th, d)]/P[mesh(th, 6)]-1) for d in x], "-", marker=m, c=INK, ms=4.5, lw=1)
    ax.plot(x, [100*(at(mesh(th, d), .10)/at(mesh(th, 6), .10)-1) for d in x], "--", marker=m, c=OPENING, mfc="white", ms=4.5, lw=1)
ax.axhline(0, c=GREY, lw=.6, zorder=0); ax.axvspan(3.8, 4.2, color=LIGHT, lw=0, alpha=.6, zorder=0); ax.text(4, 2.6, "used in\nthis paper", fontsize=7.5, color=GREY, va="center", ha="center", linespacing=.95); ax.set(xlim=(1.7, 6.3), ylim=(-3, 20), xticks=x, xticklabels=[f"$\\ell_s/{d}$" for d in x]); ax.set_xlabel("element size", labelpad=1); ax.set_ylabel("load relative to finest mesh (%)", labelpad=1)
ax.legend([Line2D([], [], c=INK, lw=1), Line2D([], [], c=OPENING, lw=1, ls="--"), Line2D([], [], ls="", marker="o", c=GREY, ms=4.5), Line2D([], [], ls="", marker="s", c=GREY, ms=4.5)], ["first crack", "growing crack, opening 0.1 mm", "0°", "45°"], fontsize=7.5, loc="upper right", bbox_to_anchor=(1.03, 1.03), labelspacing=.25, borderpad=0, handlelength=1.8)
ax = fig.add_axes([.58, .10, .405, .335]); T(.509, .455, "(d) Effect of the regularisation length"); rows = []
for th, c in ((0, INK), (45, "#6A3D9A")):
    a, b = D[mesh(th, 4)], D[f"sen_im7_{th}_lengths0.75"]; n = len(a)-1 if th == 45 else len(a)
    ax.plot(a[:n, 0], a[:n, 1], c=c, lw=1.1); ax.plot(b[:, 0], b[:, 1], c=c, lw=1.1, ls="--"); rows.append((th, P[mesh(th, 4)], P[f"sen_im7_{th}_lengths0.75"], at(mesh(th, 4), .1), at(f"sen_im7_{th}_lengths0.75", .1)))
ax.text(.062, 590, "45°", color="#6A3D9A", fontsize=9); ax.text(.050, 215, "0°", color=INK, fontsize=9); ax.set(xlim=(0, .136), ylim=(0, None)); ax.set_xlabel("opening of the notch (mm)", labelpad=1); ax.set_ylabel("load (N)", labelpad=1)
ax.legend([Line2D([], [], c=GREY, lw=1.1), Line2D([], [], c=GREY, lw=1.1, ls="--")], ["lengths of Table 2", "all lengths × 0.75"], fontsize=8, loc="upper right", borderpad=0, handlelength=2)
for th in (0, 45): print(th, "P1", [round(P[mesh(th, d)], 1) for d in x], "growth", [round(at(mesh(th, d), .1), 1) for d in x])
print(rows, P["sen_im7_90_fibre_length0.75"], P["sen_im7_90"])
r = lambda o: (np.interp(o, *D["sen_im7_90_fibre_length0.75"].T), np.interp(o, *D["sen_im7_90"].T)); print("90 at .139", r(.139))
save(fig, "fig07_convergence.pdf")
