"""Ply data, strain-energy thresholds and calibration of the cohesive law (Sections 3.1, 3.2 and 5)."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Ply:
    """Elastic constants and strengths in MPa, toughnesses in N/mm."""

    E1: float
    E2: float
    G12: float
    nu12: float
    nu23: float
    XT: float | None = None
    YT: float | None = None
    SL: float | None = None
    ST: float | None = None
    Gf: float | None = None
    Gn: float | None = None
    Gs: float | None = None

    @classmethod
    def isotropic(cls, E, nu):
        return cls(E, E, E / (2 * (1 + nu)), nu, nu)

    def elasticity(self):
        return Elasticity(
            self.E1, self.E2, self.nu12, self.nu12 * self.E2 / self.E1,
            self.G12, self.E2 / (2 * (1 + self.nu23)),
        )

    def fracture(self, lengths=None):
        """Thresholds of Eq. (21) and coefficients a_Y of Eq. (20) for the lengths (l_f, l_n, l_s) in mm.

        Without given lengths each one is a third of the largest length for which the cohesive law exists,
        rounded down to 0.01 mm.
        """
        if None in (self.XT, self.YT, self.SL, self.ST, self.Gf, self.Gn, self.Gs):
            raise ValueError("Fracture requires the strengths and toughnesses")
        elastic = self.elasticity()
        thresholds = (
            self.XT**2 / (2 * self.E1),
            self.YT**2 / (2 * self.E2),
            self.SL**2 / (2 * elastic.G12),
            self.ST**2 / (2 * elastic.G23),
        )
        toughnesses = (self.Gf, self.Gn, self.Gs)
        coefficients = tuple(
            2 * G / (np.pi * threshold)
            for G, threshold in zip((*toughnesses, self.Gs), thresholds)
        )
        if lengths is None:
            limits = (*coefficients[:2], min(coefficients[2:]))
            lengths = tuple(np.floor(limit * 100 / 3) / 100 for limit in limits)
        if min(lengths) <= 0:
            raise ValueError("Regularisation lengths must be positive")
        a1 = tuple(value / ell for value, ell in zip(coefficients, (*lengths, lengths[-1])))
        return FractureMaterial(tuple(float(x) for x in lengths), toughnesses, thresholds, a1)


@dataclass(frozen=True)
class Elasticity:
    E1: float
    E2: float
    nu12: float
    nu21: float
    G12: float
    G23: float

    @property
    def Q(self):
        """Stiffness for (eps_11, eps_22, gamma_12, gamma_13, gamma_23)."""
        denominator = 1 - self.nu12 * self.nu21
        result = np.diag([self.E1 / denominator, self.E2 / denominator, self.G12, self.G12, self.G23])
        result[0, 1] = result[1, 0] = self.nu12 * self.E2 / denominator
        return result


def crack_plane_response(elastic, strain, weights=(1, 1, 1, 1)):
    """NumPy version of the constitutive law, Eqs. (16) to (18), with engineering shear strains."""
    ff, tt, ft, fn, tn = np.moveaxis(np.asarray(strain), -1, 0)
    wf, wn, wl, wt = np.moveaxis(np.asarray(weights), -1, 0)
    ff_n = ff + wn * elastic.nu21 * tt
    ff_u = ff + elastic.nu21 * tt
    tt_f = tt + wf * elastic.nu12 * ff
    tt_u = tt + elastic.nu12 * ff
    pp = (ff_n >= 0) & (tt_f >= 0)
    pn = (ff_u >= 0) & (tt_f < 0)
    np_branch = (ff_n < 0) & (tt_u >= 0)
    a = np.where(pp | pn, wf, 1)
    b = np.where(pp | (~pn & np_branch), wn, 1)
    denominator = 1 - a * b * elastic.nu12 * elastic.nu21
    stress = np.stack((a * elastic.E1 * (ff + b * elastic.nu21 * tt) / denominator,
                       b * elastic.E2 * (tt + a * elastic.nu12 * ff) / denominator,
                       wl * elastic.G12 * ft, wf * elastic.G12 * fn, wt * elastic.G23 * tn), axis=-1)
    return 0.5 * np.sum(stress * strain, axis=-1), stress


def complementary_energy(elastic, stress, weights):
    """Complementary energy of Eq. (13)."""
    ff, tt, ft, fn, tn = np.moveaxis(np.asarray(stress), -1, 0)
    wf, wn, wl, wt = np.moveaxis(np.asarray(weights), -1, 0)
    normal = ff**2 / (2 * elastic.E1 * np.where(ff >= 0, wf, 1))
    normal += tt**2 / (2 * elastic.E2 * np.where(tt >= 0, wn, 1))
    normal -= elastic.nu12 * ff * tt / elastic.E1
    return normal + ft**2 / (2 * wl * elastic.G12) + fn**2 / (2 * wf * elastic.G12) + tn**2 / (2 * wt * elastic.G23)


@dataclass(frozen=True)
class FractureMaterial:
    """Lengths and toughnesses of the fields f, n, s; thresholds and a_Y of the mechanisms f, n, L, T."""

    lengths: tuple[float, float, float]
    toughnesses: tuple[float, float, float]
    thresholds: tuple[float, float, float, float]
    a1: tuple[float, float, float, float]
    uniform_through_thickness: bool = False

    def layers(self, thickness):
        """Sub-layers of each field; 0 stands for one value through the thickness."""
        return (0, 0, 0) if self.uniform_through_thickness else self._layers(thickness)

    def sections(self, thickness):
        """Thickness segments of the quadrature: the sub-layers of the finest field of the layered model."""
        return max(self._layers(thickness))

    def _layers(self, thickness):
        """Smallest power of two with l / h' >= 0.3, see Eq. (29)."""
        assert thickness > 0
        levels = []
        for length in self.lengths:
            count = 1
            while length * count / thickness < 0.3:
                count *= 2
            levels.append(count)
        return tuple(levels)


def im7_8552():
    return Ply(171420, 9080, 5290, 0.32, 0.487, 2326.2, 62.3, 92.3, 75.3, 81.5, 0.2774, 0.7879)


def hta_6376():
    return Ply(139000, 10000, 5200, 0.30, 0.487, 2170, 73.26, 89.0, 72.6, 81.5, 0.2774, 0.7879)


PLIES = {"IM7/8552": im7_8552, "HTA/6376": hta_6376}


def case_ply(case):
    """The ply of a case; `ply_constants` replaces single constants."""
    ply = PLIES[case.get("material", "IM7/8552")]()
    return replace(ply, **case.get("ply_constants", {}))


def case_fracture(case, ply):
    material = ply.fracture(case.get("lengths"))
    return replace(material, uniform_through_thickness=case.get("uniform_damage_through_thickness", False))
