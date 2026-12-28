"""Cohesive law of the one-dimensional bar, Eq. (23), and of a strip at finite strain (Section 6.2, Appendix C)."""

from functools import lru_cache
from math import pi

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from plyshell.material import im7_8552
from plyshell.problems.bar import Bar, solve
from plyshell.problems.cohesive import compare_with_linear_law


@pytest.mark.parametrize("mechanism", (0, 2))
def test_bar_follows_the_linear_law(mechanism):
    """Bar with 10 elements per length. Stress and strain are in units of the strength and the critical strain, so
    that energies are in units of twice the threshold times the length."""
    a1 = im7_8552().fracture().a1[mechanism]
    rows = []

    def record(row):
        rows.append({**row, "crack_energy": row["crack_energy"] / 2})

    status, _, _, reason = solve(Bar(a1, elements=200), pi / 200, record)
    assert status == "completed", reason
    law = compare_with_linear_law(rows, 1., pi * a1 / 4)
    print(mechanism, {key: law[key] for key in ("peak_stress_ratio", "largest_opening_error", "largest_energy_error")})
    assert law["peak_stress_ratio"] == pytest.approx(1., abs=.01)
    assert law["largest_opening_error"] <= .03 and law["largest_energy_error"] <= .02


# Deviation of opening and crack energy from 1 - sigma / s at finite strain, for the fibre and the opening field.
FINITE_STRAIN = {
    .9: (-.000892, -.000897, -.000476, -.000478),
    .5: (-.002262, -.003378, -.001230, -.001840),
    .2: (+.006779, -.003716, +.003785, -.002161),
    .1: (+.023425, -.003102, +.013743, -.001958),
}


@lru_cache
def finite_strain_strip(field, stress_ratio):
    """Opening over 2 G / s and crack energy over G of a uniform strip, from the first integral of Appendix C."""
    ply = im7_8552()
    modulus, strength, toughness = ((ply.E1, ply.XT, ply.Gf), (ply.E2, ply.YT, ply.Gn))[field]
    fracture = ply.fracture()
    a1, length = fracture.a1[field], fracture.lengths[field]
    a = a1 * fracture.thresholds[field] / 2
    compliance = (1 - ply.nu12**2 * ply.E2 / ply.E1) / modulus

    def stretch(stress, c):
        rhs = 2 * stress * c
        return brentq(lambda x: x * (x - 1) * (x + 1) - rhs, 1., 1. + np.cbrt(rhs), xtol=1e-14)

    def local(phi, stress, outside):
        alpha = phi * (2 - phi)
        slope = a1 / (2 * modulus * (1 - phi)**2)
        inside = stretch(stress, compliance + alpha * slope)
        cubic = inside**2 + inside * outside + outside**2 - 1
        return alpha, inside, alpha * slope, a - stress**2 * slope * (3 - 1 / (inside * outside)) / (2 * cubic)

    def centre(stress):
        outside = stretch(stress, compliance)
        phi = brentq(lambda value: local(value, stress, outside)[3], 0., np.nextafter(1., 0.), xtol=1e-14)
        return phi, outside, local(phi, stress, outside)[1]

    peak = strength * np.sqrt(1 + 2 * strength * compliance)
    stress = brentq(lambda value: value / ((centre(value)[2] if value < peak else stretch(peak, compliance)) * strength)
                    - stress_ratio, strength * stress_ratio, peak, xtol=1e-12)
    largest, outside, _ = centre(stress)

    def integrand(theta, index):
        phi = largest * np.sin(theta)**2
        alpha, inside, extra, reduced = local(phi, stress, outside)
        gradient = np.sqrt(alpha * reduced / a)
        dx = length * 2 * largest * np.sin(theta) * np.cos(theta) / gradient
        return (stress * extra / inside if index == 0 else a * (alpha + gradient**2)) * dx

    opening, energy = (2 * quad(integrand, 0., pi / 2, args=(i,), epsabs=2e-12, epsrel=2e-10, limit=500)[0] for i in (0, 1))
    return opening / (2 * toughness / strength), energy / toughness


@pytest.mark.parametrize("field", (0, 1))
@pytest.mark.parametrize("stress_ratio", FINITE_STRAIN)
def test_finite_strain_reference(field, stress_ratio):
    for value, expected in zip(finite_strain_strip(field, stress_ratio), FINITE_STRAIN[stress_ratio][2 * field:]):
        assert value - (1 - stress_ratio) == pytest.approx(expected, abs=2e-5)
