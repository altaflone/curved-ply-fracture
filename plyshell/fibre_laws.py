"""Exchange of the elastic law of the fibre direction (Section 8.5).

A law gives the energy W(e), the stress S = W' and the tangent T = S' of the undamaged fibre at the tensile
strain e. The complementary energy of the damaged fibre is U(sigma) / w_f with U the Legendre dual of W, so
that W(e) = E1 e^2 / 2 recovers Eq. (13). The cohesive law of the ply is kept, Eq. (41). Each law has a NumPy
form and a UFL form; the residual and the tangent of the finite-element model follow from the energy.
"""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
import ufl

from .constitutive import engineering_strain


LARGEST_FIBRE_STRAIN = .02  # limit of the range in which the laws are defined

# --- NumPy form ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Quadratic:
    """W = E1 e^2 / 2."""

    E1: float

    def W(self, e):
        return 0.5 * self.E1 * e**2

    def S(self, e):
        return self.E1 * e

    def T(self, e):
        return self.E1 * np.ones_like(e)


@dataclass(frozen=True)
class Stiffening:
    """S = E1 e (1 + k e)."""

    E1: float
    k: float = 15.0

    def W(self, e):
        return self.E1 * (e**2 / 2 + self.k * e**3 / 3)

    def S(self, e):
        return self.E1 * (e + self.k * e**2)

    def T(self, e):
        return self.E1 * (1 + 2 * self.k * e)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Network:
    """W = E1 [kappa e^2 / 2 + es^2 (N(z) - N(0) - N'(0) z)] with z = e / es and an input-convex network N."""

    def __init__(self, E1, parameters):
        self.E1, self.p = E1, {k: np.asarray(v, float) for k, v in parameters.items()}
        self.kappa, self.es = float(self.p["kappa"]), float(self.p["es"])
        self.n0, self.d0, _ = self._net(np.zeros(1))
        self.t = self.p["taylor"]  # second to fourth derivative of N at 0, used below z = 1e-3

    def _net(self, z):
        p = self.p
        x = np.asarray(z, float)[..., None] * p["a"] + p["b"]
        g = sigmoid(x)
        return np.logaddexp(0, x) @ p["c"], g @ (p["c"] * p["a"]), (g * (1 - g)) @ (p["c"] * p["a"]**2)

    def _remainder(self, z):
        """N(z) - N(0) - N'(0) z and two derivatives. A series below z = 1e-3 avoids cancellation."""
        n, d, c = self._net(z)
        t2, t3, t4 = self.t
        small = z < 1e-3
        return (np.where(small, z**2 * (t2 / 2 + z * (t3 / 6 + z * t4 / 24)), n - self.n0[0] - self.d0[0] * z),
                np.where(small, z * (t2 + z * (t3 / 2 + z * t4 / 6)), d - self.d0[0]),
                np.where(small, t2 + z * (t3 + z * t4 / 2), c))

    def W(self, e):
        e = np.asarray(e)
        return self.E1 * (self.kappa * e**2 / 2 + self.es**2 * self._remainder(e / self.es)[0])

    def S(self, e):
        e = np.asarray(e)
        return self.E1 * (self.kappa * e + self.es * self._remainder(e / self.es)[1])

    def T(self, e):
        e = np.asarray(e)
        return self.E1 * (self.kappa + self._remainder(e / self.es)[2])


def strain_at(law, stress):
    """Undamaged fibre strain at a given tensile stress, by Newton's method with a bracket."""
    s = np.asarray(stress, float)
    lo, hi = np.zeros_like(s), np.full_like(s, 0.2)
    e = s / law.E1
    for _ in range(100):
        r = law.S(e) - s
        hi = np.where(r > 0, e, hi)
        lo = np.where(r <= 0, e, lo)
        n = e - r / law.T(e)
        n = np.where((n < lo) | (n > hi), (lo + hi) / 2, n)
        done = np.max(abs(n - e)) <= 4e-16 * np.max(abs(n))
        e = n
        if done:
            break
    return e


def dual(law, stress):
    """U(sigma) = e sigma - W(e)."""
    e = strain_at(law, stress)
    return e * np.asarray(stress) - law.W(e)


def normal_response(law, ply, ff, tt, wf, wn, newton=2):
    """Energy and stresses of the two normal components. ply = (E1, E2, nu12)."""
    E1, E2, nu12 = ply
    nu21 = nu12 * E2 / E1
    uniaxial = np.where(ff >= 0, law.S(wf * np.maximum(ff, 0)), E1 * ff)  # sigma_11 at sigma_22 = 0
    b = np.where(tt + nu12 * uniaxial / E1 >= 0, wn, 1.0)
    x = ff + b * nu21 * tt
    c = b * nu12 * nu21
    pull = np.maximum(x, 0)
    e = wf * pull / (1 - wf * c)
    for _ in range(newton):
        e = e - (e - wf * (pull + c * law.S(e) / E1)) / (1 - wf * c * law.T(e) / E1)
    s = law.S(e)
    phi = np.where(x >= 0, pull * s - (e * s - law.W(e)) / wf + c * s**2 / (2 * E1), E1 * x**2 / (2 * (1 - c)))
    sff = np.where(x >= 0, s, E1 * x / (1 - c))
    return b * E2 * tt**2 / 2 + phi, sff, b * E2 * (tt + nu12 * sff / E1)


# --- UFL form --------------------------------------------------------------------------------------------------


class SymbolicQuadratic:
    def __init__(self, E1):
        self.E1 = E1

    def terms(self, e):
        return .5 * self.E1 * e**2, self.E1 * e, self.E1


class SymbolicStiffening:
    def __init__(self, E1, k=15.0):
        self.E1, self.k = E1, k

    def terms(self, e):
        k = self.k
        return (self.E1 * e**2 * (0.5 + k * e / 3), self.E1 * e * (1 + k * e), self.E1 * (1 + 2 * k * e))


class SymbolicNetwork:
    def __init__(self, E1, parameters):
        self.E1 = E1
        self.p = {k: np.asarray(v, float).tolist() for k, v in parameters.items()}

    def terms(self, e):
        p, es, kappa = self.p, self.p["es"], self.p["kappa"]
        t2, t3, t4 = p["taylor"]
        z = e / es
        n = d = c = 0
        for a, b, weight in zip(p["a"], p["b"], p["c"]):
            grown = ufl.exp(a * z + b)
            slope, at_zero = grown / (1 + grown), 1 / (1 + np.exp(-b))
            n += weight * (ufl.ln(1 + grown) - float(np.log1p(np.exp(b))) - at_zero * a * z)
            d += weight * a * (slope - at_zero)
            c += weight * a**2 * slope * (1 - slope)
        small = ufl.lt(z, 1e-3)
        r0 = ufl.conditional(small, z**2 * (t2 / 2 + z * (t3 / 6 + z * t4 / 24)), n)
        r1 = ufl.conditional(small, z * (t2 + z * (t3 / 2 + z * t4 / 6)), d)
        r2 = ufl.conditional(small, t2 + z * (t3 + z * t4 / 2), c)
        return (self.E1 * (kappa * e**2 / 2 + es**2 * r0), self.E1 * (kappa * e + es * r1), self.E1 * (kappa + r2))


def normal_energy(law, elastic, ff, tt, wf, wn, newton=1):
    """Energy of the two normal components.

    One Newton step leaves a relative error of 1e-8 in e. The energy is stationary in e, so that its error and
    that of the stress derived from it are of second order (below 1e-14).
    """
    E1, E2, nu12, nu21 = elastic.E1, elastic.E2, elastic.nu12, elastic.nu21
    uniaxial = ufl.conditional(ufl.ge(ff, 0), law.terms(wf * ufl.conditional(ufl.ge(ff, 0), ff, 0))[1], E1 * ff)
    b = ufl.conditional(ufl.ge(tt + nu12 * uniaxial / E1, 0), wn, 1)
    x = ff + b * nu21 * tt
    c = b * nu12 * nu21
    pull = ufl.conditional(ufl.ge(x, 0), x, 0)
    e = wf * pull / (1 - wf * c)
    for _ in range(newton):
        _, stress, tangent = law.terms(e)
        e = e - (e - wf * (pull + c * stress / E1)) / (1 - wf * c * tangent / E1)
    energy, stress, _ = law.terms(e)
    tension = pull * stress - (e * stress - energy) / wf + c * stress**2 / (2 * E1)
    return b * E2 * tt**2 / 2 + ufl.conditional(ufl.ge(x, 0), tension, E1 * x**2 / (2 * (1 - c)))


def strain_energy(law, elastic, tensor_strain, weights):
    ff, tt, ft, fn, tn = tensor_strain
    wf, wn, wl, wt = weights
    shear = wl * elastic.G12 * (2 * ft)**2 + wf * elastic.G12 * (2 * fn)**2 + wt * elastic.G23 * (2 * tn)**2
    return normal_energy(law, elastic, ff, tt, wf, wn) + shear / 2


@dataclass(frozen=True)
class FibreLaw:
    """One law in both forms, with the threshold, onset and stress that belong to it."""

    name: str
    symbolic: object
    numeric: object

    def threshold(self, strength):
        """U(X_T), the threshold of the fibre field."""
        return float(dual(self.numeric, np.array([strength]))[0])

    def strain_at_stress(self, stress):
        return float(strain_at(self.numeric, np.array([max(stress, 0.)]))[0])

    def material(self, base, strength):
        """The fracture data with the threshold and a_f of this law; strength and toughness are unchanged."""
        threshold = self.threshold(strength)
        fibre_a1 = 2 * base.toughnesses[0] / (np.pi * base.lengths[0] * threshold)
        if fibre_a1 < 3:
            raise ValueError("The cohesive law of the fibre field requires a_f of at least 3")
        return replace(base, thresholds=(threshold, *base.thresholds[1:]), a1=(fibre_a1, *base.a1[1:]))

    def stress(self, elastic, strains, weights=(1, 1, 1, 1)):
        value = ufl.variable(engineering_strain(strains))
        tensor = (value[0], value[1], value[2] / 2, value[3] / 2, value[4] / 2)
        return ufl.diff(strain_energy(self.symbolic, elastic, tensor, weights), value)

    def tensile_strain(self, elastic, strain, stress, wf=1):
        return wf * ufl.max_value(strain[0] + elastic.nu12 * stress[1] / elastic.E1, 0)

    def onset(self, elastic, strain, thresholds):
        """Left-hand sides of Eq. (22) with the energy of this law in the fibre condition."""
        stress = self.stress(elastic, strain)
        ff, tt, ft, fn, tn = (stress[i] for i in range(5))
        e = self.tensile_strain(elastic, strain, stress)
        energy, _, _ = self.symbolic.terms(e)
        complementary = e * ufl.max_value(ff, 0) - energy
        return ((complementary + (ft**2 + fn**2) / (2 * elastic.G12)) / thresholds[0],
                ufl.max_value(tt, 0)**2 / (2 * elastic.E2 * thresholds[1]),
                ft**2 / (2 * elastic.G12 * thresholds[2]) + tn**2 / (2 * elastic.G23 * thresholds[3]))


def network_parameters():
    return json.loads((Path(__file__).with_name("fibre_network.json")).read_text())["parameters"]


def load_law(name, modulus):
    """`quadratic`, `stiffening` or `network`."""
    if name == "quadratic":
        return FibreLaw(name, SymbolicQuadratic(modulus), Quadratic(modulus))
    if name == "stiffening":
        return FibreLaw(name, SymbolicStiffening(modulus), Stiffening(modulus))
    if name == "network":
        parameters = network_parameters()
        return FibreLaw(name, SymbolicNetwork(modulus, parameters), Network(modulus, parameters))
    raise ValueError(f"Unknown fibre law {name!r}")
