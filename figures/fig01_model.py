"""Fig. 1: shell, crack fields through the thickness and the three crack planes."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from style import *
fig = plt.figure(figsize=(WIDTH, 4.75))
def panel(rect, letter, title):
    ax = fig.add_axes(rect); ax.set_axis_off(); ax.set_aspect("equal")
    fig.text(rect[0]+.004, rect[1]+rect[3]+.008, f"({letter}) {title}", fontsize=9.5, weight="bold", va="bottom")
    return ax
def arrow(ax, p, q, c=INK, lw=1.2, s=9, z=9):
    ax.annotate("", xy=q, xytext=p, zorder=z, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=s, shrinkA=0, shrinkB=0), annotation_clip=False)
# view
az, el = np.deg2rad(-58), np.deg2rad(24)
ex = np.array([-np.sin(az), np.cos(az), 0]); f = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
ey = np.cross(f, ex)
P = lambda X: (np.asarray(X) @ ex, np.asarray(X) @ ey)
pts = lambda X: np.column_stack(P(X))
# ---------- (a) shell
ax = panel([.0, .49, .60, .455], "a", "Shell and director")
R, h, L, am = 2.2, .30, 3.3, .82
S = lambda t, y, z=0: np.stack([(R+z)*np.sin(t), y+0*t, (R+z)*np.cos(t)-R], -1)
t = np.linspace(-am, am, 60); y = np.linspace(0, L, 40)
def face(X, c, z, a=1): ax.add_patch(Polygon(pts(X), closed=True, fc=c, ec=INK, lw=.7, zorder=z, alpha=a))
top = np.vstack([S(t, 0*t, h/2), S(am+0*y, y, h/2), S(t[::-1], L+0*t, h/2), S(-am+0*y, y[::-1], h/2)])
front = np.vstack([S(t, 0*t, h/2), S(t[::-1], 0*t, -h/2)])
side = np.vstack([S(am+0*y, y, h/2), S(am+0*y, y[::-1], -h/2)])
face(side, "#D9D4C7", 2); face(front, "#E7E2D6", 3); face(top, PLY, 4)
ax.plot(*P(S(t, 0*t)), "--", c=INK, lw=.7, zorder=5); ax.plot(*P(S(am+0*y, y)), "--", c=INK, lw=.7, zorder=5)
for c0 in np.arange(-3.6, 4.2, .42):                       # fibres: helices, constant angle to the axis
    yy = np.linspace(0, L, 300); tt = (c0+(yy-L/2)*np.tan(np.deg2rad(35)))/R; k = abs(tt) <= am
    if k.sum() > 2: ax.plot(*P(S(tt[k], yy[k], h/2)), c=FIBRE, lw=.55, alpha=.55, zorder=5)
t0, y0 = -.12, 1.35
O = S(np.array(t0), y0, h/2); N = np.array([np.sin(t0), 0, np.cos(t0)]); T1 = np.array([np.cos(t0), 0, -np.sin(t0)]); T2 = np.array([0, 1., 0])
def vec(o, v, c, lab, off, l=1.):
    a, b = pts([o, o+l*np.asarray(v)]); arrow(ax, a, b, c); ax.text(b[0]+off[0], b[1]+off[1], lab, color=c, fontsize=10, ha="center", va="center", zorder=10)
vec(O, T1, INK, r"$\mathbf{A}_1$", (.15, -.03), .85); vec(O, T2, INK, r"$\mathbf{A}_2$", (.10, .14), 1.0); vec(O, N, INK, r"$\mathbf{N}$", (-.10, .12), .95)
r = .55; e = np.cos(.4)*T1+np.sin(.4)*T2; d = np.cos(r)*N+np.sin(r)*e
vec(O, d, "#6A3D9A", r"$\mathbf{d}$", (.10, .11), .95)
s = np.linspace(0, r, 20)[:, None]; arc = O+.62*(np.cos(s)*N+np.sin(s)*e); ax.plot(*P(arc), c=GREY, lw=.8, zorder=9)
m = P(arc[10]+.17*(np.cos(r/2)*N+np.sin(r/2)*e)); ax.text(m[0], m[1], r"$\rho$", fontsize=9.5, ha="center", va="center", color=GREY, zorder=10)
mv = np.cos(np.deg2rad(35))*T2+np.sin(np.deg2rad(35))*T1
q = S(np.array(.52), .55, h/2); T1q = np.array([np.cos(.52), 0, -np.sin(.52)]); vec(q, np.cos(np.deg2rad(35))*T2+np.sin(np.deg2rad(35))*T1q, FIBRE, r"$\mathbf{m}$", (.13, .08), .8)
a, b = P(S(np.array(-am), 0., h/2)), P(S(np.array(-am), 0., -h/2)); nn = np.subtract(a, b); nn = np.array([-nn[1], nn[0]])/np.hypot(*nn)*.17
arrow(ax, b+nn, a+nn, GREY, .7, 6); arrow(ax, a+nn, b+nn, GREY, .7, 6); mm = (np.add(a, b))/2+2.1*nn; ax.text(*mm, "$h$", ha="center", va="center")
mp = P(S(np.array(-.30), 0.)); ax.annotate("midsurface", xy=mp, xytext=(mp[0]-.35, mp[1]-.80), fontsize=8, color=GREY, ha="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=.5))
lm = P(S(np.array(.40), 3.0, h/2)); ax.annotate("fibres", xy=lm, xytext=(lm[0]+.25, lm[1]+.45), fontsize=8, color=FIBRE, ha="center", arrowprops=dict(arrowstyle="-", color=FIBRE, lw=.5), zorder=11)
ax.autoscale_view(); x0, x1 = ax.get_xlim(); y0_, y1 = ax.get_ylim(); ax.set_xlim(x0-.25, x1+.1); ax.set_ylim(y0_-.1, y1+.55)
# ---------- (c) levels
ax = fig.add_axes([.68, .565, .235, .32]); fig.text(.625, .948, "(b) Crack field through the thickness", fontsize=9.5, weight="bold", va="bottom")
z = np.linspace(-.5, .5, 5); v = np.array([.02, .08, .30, .72, .96]); g, _ = np.polynomial.legendre.leggauss(5)
for k in range(4):
    ax.axhspan(z[k], z[k+1], color=PLY if k % 2 else "#FBFAF6", lw=0)
    zz = z[k]+(g+1)/2*.25; ax.plot(1.14+0*zz, zz, "x", c=GREY, ms=3, mew=.7, clip_on=False)
for q in z: ax.plot([0, 1], [q, q], c=LIGHT, lw=.6)
ax.plot(v, z, "-o", c=OPENING, ms=4.5, mfc="white", mew=1.1, clip_on=False, zorder=5)
ax.set(xlim=(0, 1), ylim=(-.5, .5), xticks=[0, .5, 1], yticks=[-.5, 0, .5], yticklabels=["$-h/2$", "0", "$h/2$"]); ax.set_xlabel(r"$\phi_X$", labelpad=1); ax.set_ylabel(r"$\zeta$", labelpad=-4, rotation=0)
ax.text(1.14, .53, "Gauss\npoints", fontsize=7.5, color=GREY, ha="center", va="bottom", linespacing=.95)
ax.annotate("levels", xy=(v[2], z[2]), xytext=(.60, -.10), fontsize=8, color=OPENING, arrowprops=dict(arrowstyle="-", color=OPENING, lw=.5))
ax.annotate("", xy=(.86, z[0]), xytext=(.86, z[1]), arrowprops=dict(arrowstyle="<|-|>", color=GREY, lw=.7, mutation_scale=6, shrinkA=0, shrinkB=0)); ax.text(.82, -.375, "sub-layer", fontsize=8, color=GREY, ha="right", va="center")
# ---------- (d) crack planes
az2, el2 = np.deg2rad(-62), np.deg2rad(28)
ex2 = np.array([-np.sin(az2), np.cos(az2), 0]); f2 = np.array([np.cos(el2)*np.cos(az2), np.cos(el2)*np.sin(az2), np.sin(el2)]); ey2 = np.cross(f2, ex2)
Q = lambda X: np.column_stack((np.asarray(X) @ ex2, np.asarray(X) @ ey2))
def block(ax, o, a, b, c, hl=None, col=None):
    """box with fibres along x; hl = highlighted crack face ('x1', 'y1')."""
    o = np.array(o, float); X, Y, Z = np.array([a, 0, 0]), np.array([0, b, 0]), np.array([0, 0, c])
    F = {"x1": [o+X, o+X+Y, o+X+Y+Z, o+X+Z], "y0": [o, o+X, o+X+Z, o+Z], "z1": [o+Z, o+X+Z, o+X+Y+Z, o+Y+Z]}
    for k, s in (("x1", "#D9D4C7"), ("y0", "#E7E2D6"), ("z1", PLY)):
        ax.add_patch(Polygon(Q(F[k]), closed=True, fc=col if k == hl else s, ec=INK, lw=.7, alpha=.55 if k == hl else 1, joinstyle="round"))
    for y in np.arange(b/10, b, b/5): ax.plot(*Q([o+[0, y, c], o+[a, y, c]]).T, c=FIBRE, lw=.55, alpha=.55)
    for q in np.linspace(c*.25, c*.75, 2): ax.plot(*Q([o+[0, 0, q], o+[a, 0, q]]).T, c=FIBRE, lw=.55, alpha=.45)
def tr(ax, p, v, c): a, b = Q([p, np.add(p, v)]); arrow(ax, a, b, c, 1.5, 10)
W, B, H, gp = 2.0, 1.5, .42, .38
heads = [("Fibre fracture", r"$\phi_f$", FIBRE, r"releases $\sigma_{11}^{+},\ \sigma_{12},\ \sigma_{13}$"),
         ("Matrix opening", r"$\phi_n$", OPENING, r"releases $\sigma_{22}^{+}$"),
         ("Matrix sliding", r"$\phi_s$", SLIDING, r"releases $\sigma_{12},\ \sigma_{23}$")]
fig.text(.004, .447, "(c) The three crack fields and the tractions they release", fontsize=9.5, weight="bold")
for i, (name, sym, c, rel) in enumerate(heads):
    ax = fig.add_axes([.01+i*.33, .10, .315, .29]); ax.set_axis_off(); ax.set_aspect("equal")
    if i == 0:
        block(ax, (W/2+gp, 0, 0), W/2, B, H); block(ax, (0, 0, 0), W/2, B, H, "x1", c)
        tr(ax, (W+gp, B/2, H/2), (.75, 0, 0), c); tr(ax, (0, B/2, H/2), (-.75, 0, 0), c)
    elif i == 1:
        block(ax, (0, B/2+gp, 0), W, B/2, H); a = np.array
        ax.add_patch(Polygon(Q([(0, B/2+gp, 0), (W, B/2+gp, 0), (W, B/2+gp, H), (0, B/2+gp, H)]), closed=True, fc=c, ec=INK, lw=.7, alpha=.55)); block(ax, (0, 0, 0), W, B/2, H)
        tr(ax, (W/2, B+gp, H), (0, .85, 0), c); tr(ax, (W/2, 0, H/2), (0, -.85, 0), c)
    else:
        block(ax, (.42, B/2, 0), W, B/2, H)
        ax.add_patch(Polygon(Q([(.42, B/2, 0), (W, B/2, 0), (W, B/2, H), (.42, B/2, H)]), closed=True, fc=c, ec="none", alpha=.0)); block(ax, (0, 0, 0), W, B/2, H)
        ax.add_patch(Polygon(Q([(W, B/2, 0), (W+.42, B/2, 0), (W+.42, B/2, H), (W, B/2, H)]), closed=True, fc=c, ec=INK, lw=.7, alpha=.55))
        ax.plot(*Q([(0, B/2, H), (W+.42, B/2, H)]).T, c=c, lw=1.8)
        tr(ax, (.75, B*.80, H), (.95, 0, 0), c); tr(ax, (1.45, B*.20, H), (-.95, 0, 0), c)
    ax.autoscale_view(); x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); p = .75 if i == 0 else .12; ax.set_xlim(x0-p, x1+p); ax.set_ylim(y0-(.35 if i < 2 else .1), y1+(.25 if i == 1 else .1))
    fig.text(.01+i*.33+.157, .405, f"{name}, {sym}", ha="center", fontsize=9.5, color=c)
    fig.text(.01+i*.33+.157, .068, rel, ha="center", fontsize=9)
# axes triad
ax = fig.add_axes([.0, .0, .13, .115]); ax.set_axis_off(); ax.set_aspect("equal")
for v, l in (((1, 0, 0), "1"), ((0, 1.3, 0), "2"), ((0, 0, .9), "3")):
    a, b = Q([(0, 0, 0), v]); arrow(ax, a, b, INK, .8, 6); ax.text(*(b*1.22), l, fontsize=8, ha="center", va="center")
ax.set_xlim(-.35, 1.75); ax.set_ylim(-.55, 1.25)
save(fig, "fig01_model.pdf")
