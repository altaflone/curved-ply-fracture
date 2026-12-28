"""Fig. 8: notched plies, loads (Section 7)."""
import csv, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import *
rd = lambda f, a, b: np.array([[float(r[a]), float(r[b])] for r in csv.DictReader(open(DATA/f))])
lo, up = (rd(f, "grip_displacement_mm", "load_N") for f in ("fig09_cnt45.csv", "fig09_cnt45_high_gn.csv")); n9 = rd("fig09_cnt90.csv", "extensometer_mm", "load_N")
fig = plt.figure(figsize=(WIDTH, 2.75)); T = lambda x, s: fig.text(x, .935, s, fontsize=9.5, weight="bold")
ax = fig.add_axes([.07, .145, .41, .75]); T(.004, "(a) Fibre angle 45°"); k = lo[:, 0].argmax()+1
ax.fill_betweenx([1171.4/1e3, 1850/1e3], 0, .6, color=LIGHT, alpha=.35, lw=0, zorder=0)
ax.plot(lo[:, 0], lo[:, 1]/1e3, c=INK, lw=1.1); ax.plot(up[:, 0], up[:, 1]/1e3, c=OPENING, lw=1.1)
t = np.array([[.10, .30], [.20, .70], [.30, 1.10], [.40, 1.50], [.44, 1.66]]); ax.errorbar(t[:, 0], t[:, 1], yerr=.03*t[:, 1], fmt="o", ms=4.5, mfc="white", mec="black", ecolor="black", elinewidth=.7, mew=1, zorder=6); ax.plot(.44, 1.66, "o", c="black", ms=4.5, zorder=7)
ax.plot(*lo[k-1]*[1, 1e-3], "o", c=INK, ms=4); ax.plot(up[:, 0][up[:, 1].argmax()], 1.85, "o", c=OPENING, ms=4); ax.text(.235, 1.19, "$G_n=0.277$ N/mm", fontsize=8.5, color=INK, ha="right"); ax.text(.09, 1.80, "$G_n=0.788$ N/mm", fontsize=8.5, color=OPENING); ax.annotate("test, failure", xy=(.445, 1.66), xytext=(.50, 1.42), fontsize=8.5, ha="center", arrowprops=dict(arrowstyle="-", lw=.5, shrinkB=3))
ax.set(xlim=(0, .56), ylim=(0, 2.05)); ax.set_xlabel("displacement of the grip (mm)", labelpad=1); ax.set_ylabel("load (kN)", labelpad=2)
ax = fig.add_axes([.575, .145, .41, .75]); T(.509, "(b) Fibre angle 90°")
ax.plot([0, .085], [0, 11.1], c="black", lw=1, ls="--"); ax.plot(.085, 11.1, "o", c="black", ms=4.5); ax.plot(n9[:106, 0], n9[:106, 1]/1e3, c=INK, lw=1.1); ax.plot(n9[105:, 0], n9[105:, 1]/1e3, c=GREY, lw=.9)
ax.annotate("test, failure", xy=(.0845, 11.1), xytext=(.055, 11.3), fontsize=8.5, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=.5, shrinkB=3)); ax.annotate("first splits", xy=(.0532, 6.02), xytext=(.072, 4.9), fontsize=8.5, ha="center", arrowprops=dict(arrowstyle="-", lw=.5)); ax.plot(.05315, 6.0226, "s", c=INK, ms=3.5)
ax.annotate("a split runs\nalong the fibres", xy=(.0925, 10.0), xytext=(.092, 7.6), fontsize=8.5, color=GREY, ha="center", linespacing=.95, arrowprops=dict(arrowstyle="-", color=GREY, lw=.5)); ax.set(xlim=(0, .108), ylim=(0, 12.3)); ax.set_xlabel("displacement over 50 mm (mm)", labelpad=1); ax.set_ylabel("load (kN)", labelpad=2)
print("45 stiffness", lo[5]*[1, 1], lo[5, 1]/lo[5, 0], up[:, 1].max(), 1.66/.44, (1.5-.3)/.3, "ratio", 1171.4/1660-1, 1850/1660-1); print("90", n9[8, 1]/n9[8, 0], 11100/.085, n9[105], n9[106], n9[-1], n9[8, 1]/n9[8, 0]/(11100/.085)-1)
p = np.log(1850/1171.4)/np.log(.7879/.2774); print("G for 1660", .2774*(1660/1171.4)**(1/p))
save(fig, "fig09_loads.pdf")
