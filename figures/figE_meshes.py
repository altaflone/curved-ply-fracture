"""Fig. 14: meshes (Appendix E)."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from style import *
Z = {**np.load(DATA/"figE_meshes.npz"), **np.load(DATA/"figE_strip.npz")}; fig = plt.figure(figsize=(WIDTH, 4.75)); BLUE = "#4B3B73"
def edges(T): e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); return np.unique(e, axis=0, return_counts=True)
E = {k: edges(Z[k+"_T"]) for k in ("sen", "cnt", "bend", "panel", "tube", "strip")}
def project(P, az, el): az, el = np.deg2rad([az, el]); ex = np.array([-np.sin(az), np.cos(az), 0]); f = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)]); return np.stack([P@ex, P@np.cross(f, ex)], -1)
def full(rect, k, f, tip):
    ax = fig.add_axes(rect); ax.set_axis_off(); ax.set_aspect("equal"); Q = f(Z[k+"_X"].astype(float)); e, n = E[k]
    ax.add_collection(LineCollection(Q[e], colors=BLUE, linewidths=.09, rasterized=True)); ax.add_collection(LineCollection(Q[e[n == 1]], colors=INK, linewidths=.7, rasterized=True)); ax.autoscale_view(); t = f(np.array([tip], float))[0]; ax.plot(*t, "o", mfc="none", mec=OPENING, ms=8, mew=1.1, clip_on=False); return ax, t
def zoom(rect, k, tip, r=.62, x0=None, swap=False):
    ax = fig.add_axes(rect); X = Z[k+"_X"].astype(float); e, n = E[k]; tip = np.array(tip, float)
    if swap: X = X[:, ::-1]; tip = tip[::-1]
    m = (abs(X[e]-tip).max(2) < 1.6*r).any(1) if x0 is None else (abs(X[e]-tip).max(2) < 3*r).any(1)
    ax.add_collection(LineCollection(X[e[m]], colors=BLUE, linewidths=.3)); m2 = m & (n == 1); ax.add_collection(LineCollection(X[e[m2]], colors=INK, linewidths=1)); lo = tip[0]-r if x0 is None else x0
    ax.set(xlim=(lo, lo+2*r), ylim=(tip[1]-r, tip[1]+r), xticks=[], yticks=[]); ax.set_aspect("equal"); [(s.set_visible(True), s.set_color(OPENING), s.set_linewidth(1)) for s in ax.spines.values()]
    b = lo+2*r*.96; y = tip[1]-r*.86; ax.add_patch(Rectangle((b-.56, y-.06), .58, .27, fc="white", ec="none", zorder=5)); ax.plot([b-.52, b-.02], [y, y], c=INK, lw=1.4, zorder=6); ax.text(b-.27, y+.03, "0.5 mm", fontsize=7, ha="center", va="bottom", zorder=6); return ax
T = lambda x, y, s: fig.text(x, y, s, fontsize=9.5, weight="bold"); s = lambda X: X[:, ::-1]; W, H = .135, .135*WIDTH/4.75
T(.004, .965, "(a) Edge-notched ply, 45°"); full([.0, .735, .33, .20], "sen", s, (9.6, 75)); zoom([.345, .735, W, H], "sen", (9.6, 75), swap=True)
T(.509, .965, "(b) Centre-notched ply, 45°"); full([.505, .735, .33, .20], "cnt", s, (28.8, 75)); zoom([.85, .735, W, H], "cnt", (28.8, 75), swap=True)
T(.004, .665, "(c) Plate in bending"); full([.0, .425, .33, .21], "bend", lambda X: X, (10, 6)); zoom([.345, .44, W, H], "bend", (10, 6))
R = 25.; T(.509, .665, "(d) Curved panel, radius 25 mm"); full([.515, .395, .31, .265], "panel", lambda X: project(np.stack([R*np.sin(X[:, 0]/R), X[:, 1], R*(np.cos(X[:, 0]/R)-1)], -1), -52, 26), (18, 9)); zoom([.85, .44, W, H], "panel", (18, 9))
R2 = 50.; T(.004, .345, "(e) Tube, one quarter"); off = -.62; pt = lambda X: project(np.stack([R2*np.sin(X[:, 0]/R2+off), X[:, 1], R2*np.cos(X[:, 0]/R2+off)], -1), -62, 22)
X = Z["tube_X"].astype(float); az, el = np.deg2rad([-62, 22]); a = X[:, 0]/R2+off; front = (np.sin(a)*np.cos(el)*np.cos(az)+np.cos(a)*np.sin(el))[E["tube"][0]].mean(1) > 0
ax = fig.add_axes([.0, -.005, .33, .345]); ax.set_axis_off(); ax.set_aspect("equal"); Q = pt(X); e, n = E["tube"]
ax.add_collection(LineCollection(Q[e[~front]], colors="#CFC8DC", linewidths=.09, rasterized=True, zorder=1)); ax.add_collection(LineCollection(Q[e[front]], colors=BLUE, linewidths=.09, rasterized=True, zorder=2)); ax.add_collection(LineCollection(Q[e[n == 1]], colors=INK, linewidths=.7, rasterized=True, zorder=3)); ax.autoscale_view(); ax.plot(*pt(np.array([[0, 10.]]))[0], "o", mfc="none", mec=OPENING, ms=8, mew=1.1, zorder=4)
ax = zoom([.345, .10, W, H], "tube", (0, 10), x0=-.06); ax.plot([0, 0], [9.3, 10], c=INK, lw=2.6, solid_capstyle="butt", zorder=7); ax.text(.06, 9.80, "notch", fontsize=7, zorder=8, va="center", bbox=dict(fc="white", ec="none", pad=.8))
R3 = 100.; T(.509, .345, "(f) Strip, radius 100 mm"); full([.515, .10, .31, .20], "strip", lambda X: project(np.stack([R3*np.sin((X[:, 0]-10)/R3), X[:, 1], R3*np.cos((X[:, 0]-10)/R3)], -1), -90, 40), (10, .25)); zoom([.85, .10, W, H], "strip", (10, .25))
save(fig, "figE_meshes.pdf", dpi=600)
