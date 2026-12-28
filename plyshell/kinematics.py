"""Director and strains of the shell at one point of the thickness (Section 2)."""

from dataclasses import dataclass

import ufl


@dataclass(frozen=True)
class Station:
    """Bases G, metric, its inverse, the volume factor and (eps_11, eps_22, eps_12, eps_13, eps_23) in ply axes."""

    G: tuple
    G0: ufl.core.expr.Expr
    inverse_metric: ufl.core.expr.Expr
    volume_factor: ufl.core.expr.Expr
    strain: tuple


def director(surface, theta):
    """Eq. (5) for the tilts theta in the frame (T1, T2). A series replaces it at small rotation, where rho = 0 is singular."""
    tilt = theta[0] * surface.T1 + theta[1] * surface.T2
    s = ufl.dot(theta, theta)
    cosine = 1 - s / 2 + s**2 / 24 - s**3 / 720 + s**4 / 40320
    sinc = 1 - s / 6 + s**2 / 120 - s**3 / 5040 + s**4 / 362880
    t = ufl.sqrt(s)
    cosine = ufl.conditional(ufl.lt(s, 1e-4), cosine, ufl.cos(t))
    sinc = ufl.conditional(ufl.lt(s, 1e-4), sinc, ufl.sin(t) / t)
    return cosine * surface.N + sinc * tilt


def midsurface_bases(surface, displacement):
    """Deformed base vectors of the mid-surface, a_alpha."""
    return tuple(surface.A[i] + displacement.dx(i) for i in range(2))


def station(surface, current, d, zeta, angle, *, shifter=True):
    """Strains of Eq. (7) in the axes of the ply, Eqs. (8) to (11).

    `shifter=False` replaces the metric at zeta by that of the mid-surface, Eq. (12). The strain is then linear
    in zeta and vanishes in the undeformed state.
    """
    G = tuple(surface.A[i] + zeta * surface.N.dx(i) for i in range(2)) if shifter else surface.A
    g = tuple(current[i] + zeta * d.dx(i) for i in range(2)) if shifter else current
    # Cholesky factor of the metric, Eq. (8).
    metric = ufl.as_matrix([[ufl.dot(a, b) for b in G] for a in G])
    l11 = ufl.sqrt(metric[0, 0])
    l21 = metric[1, 0] / l11
    l22 = ufl.sqrt(metric[1, 1] - l21**2)
    inv_L = ufl.as_matrix(((1 / l11, 0), (-l21 / (l11 * l22), 1 / l22)))
    inv_metric = inv_L.T * inv_L
    in_plane = ufl.as_matrix([
        [(ufl.dot(g[i], g[j]) - metric[i, j]) / 2 for j in range(2)]
        for i in range(2)
    ])
    if not shifter:
        curvature = ufl.as_matrix([[
            (ufl.dot(current[i], d.dx(j)) + ufl.dot(current[j], d.dx(i))
             - ufl.dot(surface.A[i], surface.N.dx(j)) - ufl.dot(surface.A[j], surface.N.dx(i))) / 2
            for j in range(2)] for i in range(2)])
        in_plane += zeta * curvature
    transverse = ufl.as_vector([
        (ufl.dot(g[i], d) - ufl.dot(G[i], surface.N)) / 2 for i in range(2)
    ])
    in_plane = inv_L * in_plane * inv_L.T
    transverse = inv_L * transverse

    # Fibre direction and strain components, Eqs. (9) to (11).
    fibre = ufl.cos(angle) * surface.e1 + ufl.sin(angle) * surface.e2
    m_hat = inv_L * ufl.as_vector([ufl.dot(G_i, fibre) for G_i in G])
    m_hat /= ufl.sqrt(ufl.dot(m_hat, m_hat))
    t_hat = ufl.as_vector((-m_hat[1], m_hat[0]))
    ff = ufl.dot(m_hat, in_plane * m_hat)
    tt = ufl.dot(t_hat, in_plane * t_hat)
    ft = ufl.dot(m_hat, in_plane * t_hat)
    fn = ufl.dot(m_hat, transverse)
    tn = ufl.dot(t_hat, transverse)
    return Station(G, metric, inv_metric, l11 * l22, (ff, tt, ft, fn, tn))
