"""Fig. 13: exchange of the fibre law (Section 8.5)."""
import csv, collections, sys, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import brentq
from style import *
from finite_strip import solution
sys.path.insert(0, str(DATA.parents[1]))
from plyshell.fibre_laws import load_law
H = collections.defaultdict(list); [H[r["case"]].append(r) for r in csv.DictReader(open(DATA/"fig15_history.csv"))]; g = lambda c, *k: np.array([[float(r[q] or "nan") for q in k] for r in H[c]])
E1, XT, GF = 171420., 2326.2, 81.5; q, a, b = (load_law(k, E1).numeric for k in ("quadratic", "stiffening", "network"))
sv = lambda f, x: float(np.atleast_1d(f(np.atleast_1d(float(x))))[0]); inv = lambda law, s: brentq(lambda e: sv(law.S, e)-s, 0, .03, xtol=1e-15); U = lambda law, s: inv(law, s)*s-sv(law.W, inv(law, s))
CQ, CA = FIBRE, OPENING
fig = plt.figure(figsize=(WIDTH, 2.35)); T = lambda x, s: fig.text(x, .935, s, fontsize=9.5, weight="bold"); boxes = ([.062, .185, .235, .70], [.395, .185, .235, .70], [.735, .185, .25, .70])
T(.002, "(a) Fibre laws"); ax = fig.add_axes(boxes[0]); e = np.linspace(0, .0142, 200)
ax.plot(e*100, q.S(e)/1e3, c=CQ, lw=1.3, label="quadratic"); ax.plot(e*100, a.S(e)/1e3, c=CA, lw=1.3, label="stiffening"); m = np.linspace(.0004, .0138, 13); ax.plot(m*100, b.S(m)/1e3, "o", c=INK, ms=3, mfc="none", mew=.8, label="network"); ax.axhline(XT/1e3, c=GREY, lw=.7, ls="--"); ax.text(.02, XT/1e3+.05, "$X_T$", fontsize=8.5, color=GREY)
ax.set(xlim=(0, 1.42), ylim=(0, 3.1)); ax.set_xlabel(r"strain $e$ (%)", labelpad=1); ax.set_ylabel("stress (GPa)", labelpad=2); ax.legend(fontsize=7.5, loc="lower right", borderpad=0, labelspacing=.25, handlelength=1.6)
T(.335, "(b) Flat strip, crack opening"); ax = fig.add_axes(boxes[1]); s = np.linspace(1e-3, 1, 120)*XT
def cur(law): Uc = U(law, XT); r = np.array([np.sqrt(U(law, x)/Uc) for x in s]); ee = np.array([inv(law, x) for x in s]); return GF/Uc*ee*(1-r)/r, GF*np.sqrt(2/(E1*Uc)), Uc
wq, wcq, Uq = cur(q); wa, wca, Ua = cur(a); print("U", Uq, Ua, "wc", wcq, wca, "work a", np.trapezoid(wa, s), "dev from linear", np.max(abs(s/XT-(1-wa/wca))))
for law, col, lw in ((q, CQ, 1), (a, CA, 1.2)): f = solution(law, E1, 1-E1/172354.86274965422, XT, GF, 1.09); z = np.array([f(P)[::2] for P in np.linspace(.03, .999*np.sqrt(1+2*(inv(law, XT)-(1-E1/172354.86274965422)*XT/E1)), 90)*XT]); ax.plot(z[:, 1]*1e3, z[:, 0]/XT, c=col, lw=lw)
for c, mk, col in (("strip_flat_stiffening_fine", "s", CA), ("strip_flat_network_fine", "o", INK)): d = g(c, "separation", "material_stress"); i = np.argmax(d[:, 1]); d = d[i:][::3 if "network" in c else 4]; ax.plot(d[:, 0]*1e3, d[:, 1]/XT, mk, c=col, ms=3, mfc="none", mew=.8)
ax.set(xlim=(0, 80), ylim=(0, 1.05)); ax.set_xlabel(r"opening $\delta$ (µm)", labelpad=1); ax.set_ylabel("stress / $X_T$", labelpad=2)
ax.legend([Line2D([], [], c=CQ, lw=1), Line2D([], [], c=CA, lw=1.2), Line2D([], [], c=CA, marker="s", ms=3, mfc="none", ls=""), Line2D([], [], c=INK, marker="o", ms=3, mfc="none", ls="")], ["exact, quadratic", "exact, stiffening", "computed, stiffening", "computed, network"], fontsize=7, loc="upper right", bbox_to_anchor=(1.04, 1.02), borderpad=0, labelspacing=.2, handlelength=1.4)
T(.672, "(c) Curved strip, fibre fracture"); ax = fig.add_axes(boxes[2])
for c, col, ls in (("strip_curved_quadratic_fine", CQ, "-"), ("strip_curved_stiffening_fine", CA, "-")): d = g(c, "chord_mm", "load"); ax.plot(d[:, 0], d[:, 1]/1e3, c=col, lw=1.2, ls=ls)
d = g("strip_curved_network_fine", "chord_mm", "load"); i = np.unique(np.r_[np.searchsorted(d[:287, 0], np.arange(.02, .24, .02)), np.arange(287, 339, 6)]); ax.plot(d[i, 0], d[i, 1]/1e3, "o", c=INK, ms=3, mfc="none", mew=.8); ax.axhline(XT*.5/1e3, c=GREY, lw=.7, ls="--"); ax.text(.004, XT*.5/1e3+.02, r"$X_TA$", fontsize=8.5, color=GREY)
ax.set(xlim=(0, .3), ylim=(0, 1.3)); ax.set_xlabel("chord displacement (mm)", labelpad=1); ax.set_ylabel("load (kN)", labelpad=2)
y = np.linspace(-10, 10, 60); ins = ax.inset_axes([.44, .02, .55, .2]); ins.set_axis_off(); ins.set_aspect("equal"); h = np.sqrt(1e4-y**2)-np.sqrt(1e4-100); ins.fill_between(y, h-.5, h+.5, color="#D8CDE8", ec=INK, lw=.6); [ins.annotate("", xy=(k*14, 0), xytext=(k*10.4, 0), arrowprops=dict(arrowstyle="-|>", color=OPENING, lw=1, mutation_scale=7, shrinkA=0, shrinkB=0)) for k in (-1, 1)]; ins.plot([0, 0], [h.max()-.5, h.max()+.5], c=OPENING, lw=1.4); ins.set_xlim(-14.5, 14.5); ins.set_ylim(-3, 3)
save(fig, "fig15_exchange.pdf")
for c in ("strip_flat_stiffening_fine", "strip_flat_network_fine"): d = g(c, "material_stress"); print(c, d.max()/XT)
print("training error", max(abs(b.S(e)-a.S(e)))/XT)
