"""Constitutive law, degradation, onset and calibration (Sections 3.1 and 3.2), evaluated without a mesh."""

import basix.ufl
import numpy as np
import pytest
import ufl
from ufl.algorithms import expand_derivatives
from ufl.utils.stacks import StackDict

from plyshell.constitutive import (
    RESIDUAL_STIFFNESS, crack_plane_stress, degradations, onset_functionals, strain_energy,
)
from plyshell.material import complementary_energy, crack_plane_response, hta_6376, im7_8552


PLIES = (im7_8552(), hta_6376())
LIMIT = 1e-10


def constants(count):
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "interval", 1, shape=(1,)))
    return tuple(ufl.Constant(domain) for _ in range(count))


def values(expression, inputs, samples):
    return np.array([expression.evaluate((0,), dict(zip(inputs, row)), (), StackDict()) for row in samples])


def relative(actual, expected):
    return np.linalg.norm(actual - expected, axis=-1) / np.linalg.norm(expected, axis=-1)


def check(name, error):
    print(f"{name}: {error:.12g} (limit {LIMIT:g})")
    assert error <= LIMIT


@pytest.mark.parametrize("ply", PLIES)
def test_undamaged_stiffness(ply):
    elastic = ply.elasticity()
    rng = np.random.default_rng(59)
    states = rng.normal(0, 0.01, (10_000, 5))
    normal_compliance = np.array([[1 / ply.E1, -ply.nu12 / ply.E1],
                                  [-ply.nu12 / ply.E1, 1 / ply.E2]])
    independent = np.diag([0., 0., ply.G12, ply.G12, ply.E2 / (2 * (1 + ply.nu23))])
    independent[:2, :2] = np.linalg.inv(normal_compliance)
    energy, stress = crack_plane_response(elastic, states)
    expected_stress = states @ independent.T
    expected_energy = 0.5 * np.einsum("ij,ij->i", states, expected_stress)
    check("undamaged orthotropic Q", relative(elastic.Q.flatten(), independent.flatten()))
    check("undamaged stress", max(relative(stress, expected_stress)))
    check("undamaged energy", max(abs(energy / expected_energy - 1)))
    q = elastic.Q
    check("longitudinal modulus", abs((q[0, 0] - q[0, 1]**2 / q[1, 1]) / ply.E1 - 1))


@pytest.mark.parametrize("ply", PLIES)
def test_legendre_and_stress_gradient(ply):
    rng = np.random.default_rng(60)
    elastic = ply.elasticity()
    weights = rng.uniform(RESIDUAL_STIFFNESS, 1, (10_000, 4))
    stress = rng.normal(0, 100, (10_000, 5))
    ff, tt, ft, fn, tn = stress.T
    wf, wn, wl, wt = weights.T
    strain = np.column_stack((
        ff / (ply.E1 * np.where(ff >= 0, wf, 1)) - ply.nu12 * tt / ply.E1,
        tt / (ply.E2 * np.where(tt >= 0, wn, 1)) - ply.nu12 * ff / ply.E1,
        ft / (wl * ply.G12), fn / (wf * ply.G12), tn / (wt * elastic.G23),
    ))
    energy, recovered = crack_plane_response(elastic, strain, weights)
    work = np.einsum("ij,ij->i", stress, strain)
    check("compliance inverse", max(relative(recovered, stress)))
    check("Legendre identity", max(abs((energy + complementary_energy(elastic, stress, weights)) / work - 1)))

    inputs = constants(9)
    e = ufl.variable(ufl.as_vector(inputs[:5]))
    symbolic_stress = crack_plane_stress(elastic, e, inputs[5:])
    tensor_strain = (e[0], e[1], e[2] / 2, e[3] / 2, e[4] / 2)
    potential = strain_energy(elastic, tensor_strain, inputs[5:])
    gradient = expand_derivatives(ufl.diff(potential, e))
    # The samples come from the compliance and cover the four sign combinations of the normal stresses.
    samples = np.column_stack((strain, weights))
    indices = np.unique(np.r_[np.arange(0, len(samples), 97), np.argmin(weights, axis=0)])
    selected = samples[indices]
    observed = np.column_stack([values(gradient[i], inputs, selected) for i in range(5)])
    direct = np.column_stack([values(symbolic_stress[i], inputs, selected) for i in range(5)])
    check("UFL stress", max(relative(direct, stress[indices])))
    check("UFL strain-energy gradient", max(relative(observed, stress[indices])))


@pytest.mark.parametrize("ply", PLIES)
def test_crack_plane_release_and_isolated_compliance(ply):
    rng = np.random.default_rng(61)
    elastic, fracture = ply.elasticity(), ply.fracture()
    states = rng.normal(0, 0.01, (10_000, 5))
    kr = RESIDUAL_STIFFNESS
    for damage, released in (((1, 0, 0), (0, 2, 3)), ((0, 1, 0), (1,)), ((0, 0, 1), (2, 4))):
        weights = degradations(*damage, fracture.a1)
        _, stress = crack_plane_response(elastic, states, tuple(map(float, weights)))
        for index in released:
            assert float(weights[(0, 1, 2, 0, 3)[index]]) == kr
            measured = np.maximum(stress[:, index], 0) if index < 2 else abs(stress[:, index])
            scale = np.max(abs(states), axis=1) * elastic.Q[index, index]
            ratio = max(measured / (kr * scale))
            print(f"crack {damage}, traction {index}: residual-scaled bound {ratio:.12g}")
            assert ratio <= 1 + max(elastic.nu12, elastic.nu21)

    phi = rng.uniform(0, 1, 10_000)
    for mechanism, index, field, modulus in ((0, 0, 0, ply.E1), (1, 1, 1, ply.E2),
                                            (2, 2, 2, ply.G12), (3, 4, 2, elastic.G23)):
        damage = [0., 0., 0.]
        damage[field] = phi
        wf = 1 - damage[0]
        wn = 1 - damage[1]
        ws = 1 - damage[2]
        a_f, a_n, a_l, a_t = fracture.a1
        w_f = kr + (1 - kr) * wf**2 / (wf**2 + a_f * (1 - wf**2) / 2)
        w_n = kr + (1 - kr) * wn**2 / (wn**2 + a_n * (1 - wn**2) / 2)
        w_l = kr + (1 - kr) * (ws**2 / (ws**2 + a_l * (1 - ws**2) / 2)) * (
            wf**2 / (wf**2 + a_f * (1 - wf**2) / 2))
        w_t = kr + (1 - kr) * ws**2 / (ws**2 + a_t * (1 - ws**2) / 2)
        weights = np.column_stack(np.broadcast_arrays(w_f, w_n, w_l, w_t, phi)[:4])
        weight = weights[:, mechanism]
        strength = np.sqrt(2 * modulus * fracture.thresholds[mechanism])
        imposed = rng.uniform(0.1, 1, len(phi)) * strength
        strain = np.zeros((len(phi), 5))
        strain[:, index] = imposed / (weight * modulus)
        if index == 0:
            strain[:, 1] = -ply.nu12 * imposed / ply.E1
        if index == 1:
            strain[:, 0] = -ply.nu12 * imposed / ply.E1
        energy, stresses = crack_plane_response(elastic, strain, weights)
        target = np.zeros_like(strain)
        target[:, index] = imposed
        check(f"isolated mechanism {mechanism} traction", max(relative(stresses, target)))
        check(f"isolated mechanism {mechanism} energy", max(abs(energy / (imposed * strain[:, index] / 2) - 1)))
        field_length = fracture.lengths[field]
        toughness = np.pi * field_length * fracture.thresholds[mechanism] * fracture.a1[mechanism] / 2
        check(f"isolated mechanism {mechanism} cohesive dissipation", abs(toughness / fracture.toughnesses[field] - 1))


@pytest.mark.parametrize("ply", PLIES)
def test_onset(ply):
    rng = np.random.default_rng(62)
    elastic, fracture = ply.elasticity(), ply.fracture()
    stress = rng.normal(0, 100, (10_000, 5))
    engineering = np.linalg.solve(elastic.Q, stress.T).T
    tensor = engineering.copy()
    tensor[:, 2:] /= 2
    ff, tt, ft, fn, tn = stress.T
    expected = np.column_stack(((np.maximum(ff, 0) / ply.XT)**2 + (ft**2 + fn**2) / (2 * ply.G12 * fracture.thresholds[0]),
                                (np.maximum(tt, 0) / ply.YT)**2, (ft / ply.SL)**2 + (tn / ply.ST)**2))
    inputs = constants(5)
    onset = onset_functionals(elastic, inputs, fracture.thresholds)
    observed = np.column_stack([values(expr, inputs, tensor) for expr in onset])
    check("intact onset identities", max(relative(observed, expected)))

    phase = constants(3)
    phi = tuple(ufl.variable(value) for value in phase)
    energy = strain_energy(elastic, inputs, degradations(*phi, fracture.a1))
    derivatives = [expand_derivatives(ufl.diff(energy, value)) for value in phi]
    samples = np.column_stack((tensor[::97], np.zeros((len(tensor[::97]), 3))))
    driving = -np.column_stack([values(derivative, (*inputs, *phase), samples) for derivative in derivatives])
    expected_density = expected[::97] * (1 - RESIDUAL_STIFFNESS) * (
        2 * np.array(fracture.toughnesses) / (np.pi * np.array(fracture.lengths)))
    check("degradation derivative onset identities", max(relative(driving, expected_density)))


def test_reference_constants():
    names = ("psi_f", "psi_n", "psi_L", "psi_T", "ell_f", "ell_n", "ell_s",
             "a1_f", "a1_n", "a1_L", "a1_T", "Q11", "Q12", "Q22", "G23", "l_ch_n")
    references = (
        ("IM7/8552", (
            15.7834746237312, 0.213727422907489, 0.805225897920605, 0.928570906387665,
            1.09, 0.27, 0.18, 3.01584222441999, 3.06028988201285, 3.46067634176887,
            3.00098376499215, 172354.862749654, 2921.44609266944, 9129.519039592,
            3053.12710154674, 0.648957434255106,
        )),
        ("HTA/6376", (
            16.9384892086331, 0.26835138, 0.761634615384615, 0.783762012, 1.02, 0.21, 0.21,
            3.00305224744056, 3.13374354203179, 3.13606643818634, 3.04752810023747,
            139905.865314989, 3019.55104996379, 10065.170166546, 3362.47478143914, 0.516859648718781,
        )),
    )
    failures = []
    for ply, (label, expected_values) in zip(PLIES, references):
        elastic, fracture = ply.elasticity(), ply.fracture()
        q = elastic.Q
        derived = (*fracture.thresholds, *fracture.lengths, *fracture.a1, q[0, 0], q[0, 1], q[1, 1],
                   elastic.G23, ply.Gn * ply.E2 / ply.YT**2)
        for name, actual, expected in zip(names, derived, expected_values):
            error = abs(actual / expected - 1)
            print(f"{label} {name}: {actual:.15g}, ref {expected:.15g}, relative error {error:.12g}")
            if error > LIMIT:
                failures.append(f"{label} {name} ({error:.6g})")
        for h, expected in ((0.5, (1, 1, 1)), (1, (1, 2, 2)), (2, (1, 4, 4)), (4, (2, 8, 8))):
            assert fracture.layers(h) == expected
    print(f"Reference constant relative tolerance: {LIMIT:g}")
    assert not failures, f"Relative tolerance {LIMIT:g} exceeded by " + ", ".join(failures)
