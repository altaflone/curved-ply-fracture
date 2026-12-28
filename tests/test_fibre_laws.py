"""Fibre laws of Section 8.5: the quadratic law gives the energy of Eq. (18), and every law its tangent at zero strain."""

from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import pytest
import ufl

from plyshell.constitutive import strain_energy
from plyshell.fibre_laws import dual, load_law, normal_energy, strain_at
from plyshell.fibre_laws import strain_energy as exchanged_energy
from plyshell.material import im7_8552

LAWS = "quadratic", "stiffening", "network"


def response(energy, strains):
    stress = ufl.diff(energy, strains)
    tangent = ufl.diff(stress, strains)
    return [energy, *[stress[i] for i in range(5)], *[tangent[i, j] for i in range(5) for j in range(5)]]


def test_quadratic_law_gives_the_energy_of_the_ply():
    elastic = im7_8552().elasticity()
    domain = mesh.create_unit_square(MPI.COMM_SELF, 40, 40)
    strains = fem.Function(fem.functionspace(domain, ("DG", 0, (5,))))
    degradation = fem.Function(fem.functionspace(domain, ("DG", 0, (4,))))
    rng = np.random.default_rng(29)
    strains.x.array[:] = rng.uniform(-.015, .02, strains.x.array.shape)
    degradation.x.array[:] = 10**rng.uniform(-6., 0., degradation.x.array.shape)
    variable = ufl.variable(strains)
    tensor = (variable[0], variable[1], variable[2], variable[3], variable[4])
    weights = tuple(degradation[i] for i in range(4))
    law = load_law("quadratic", elastic.E1).symbolic
    cells = np.arange(domain.topology.index_map(2).size_local, dtype=np.int32)
    base, exchanged = (
        fem.Expression(ufl.as_vector(response(value, variable)), np.array([[1 / 3, 1 / 3]])).eval(domain, cells)
        .reshape(len(cells), -1)
        for value in (strain_energy(elastic, tensor, weights), exchanged_energy(law, elastic, tensor, weights)))
    for name, columns in (("energy", slice(0, 1)), ("stress", slice(1, 6)), ("tangent", slice(6, None))):
        error = abs(exchanged[:, columns] - base[:, columns]).max() / abs(base[:, columns]).max()
        print(f"quadratic law, {name}: relative error {error:.6g}")
        assert error <= 1e-12


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("wf", (1., .3))
def test_tangent_at_zero_strain(name, wf):
    """With T the slope of the law at zero, c = nu12 nu21 and k = w_f T / (1 - w_f c T / E1), the Hessian of the
    normal energy is [[k, k nu21], [k nu21, E2 + k nu21^2]] for an intact opening field."""
    elastic = im7_8552().elasticity()
    law = load_law(name, elastic.E1)
    slope = float(law.numeric.T(np.array([0.]))[0])
    k = slope * wf / (1 - wf * elastic.nu12 * elastic.nu21 * slope / elastic.E1)
    expected = np.array([[k, k * elastic.nu21], [k * elastic.nu21, elastic.E2 + k * elastic.nu21**2]])
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    state = fem.Function(fem.functionspace(domain, ("DG", 0, (4,))))
    state.x.array.reshape(-1, 4)[:] = (0., 0., wf, 1.)
    v = ufl.variable(state)
    hessian = ufl.diff(ufl.diff(normal_energy(law.symbolic, elastic, v[0], v[1], v[2], v[3]), v), v)
    expression = fem.Expression(ufl.as_vector([hessian[i, j] for i in range(2) for j in range(2)]),
                                np.array([[1 / 3, 1 / 3]]))
    value = expression.eval(domain, np.array([0], dtype=np.int32))[0].reshape(2, 2)
    error = np.max(np.abs(value - expected)) / np.max(np.abs(expected))
    print(f"{name}, w_f = {wf}: relative error {error:.3e}")
    assert error <= 1e-12


@pytest.mark.parametrize("name", LAWS)
def test_stress_tangent_and_complementary_energy(name):
    ply = im7_8552()
    law = load_law(name, ply.E1).numeric
    e = np.linspace(1e-4, .02, 60)
    d = 1e-7
    np.testing.assert_allclose((law.W(e + d) - law.W(e - d)) / (2 * d), law.S(e), rtol=1e-6)
    np.testing.assert_allclose((law.S(e + d) - law.S(e - d)) / (2 * d), law.T(e), rtol=1e-6)
    np.testing.assert_allclose(strain_at(law, law.S(e)), e, rtol=1e-12)
    np.testing.assert_allclose(dual(law, law.S(e)) + law.W(e), e * law.S(e), rtol=1e-12)


@pytest.mark.parametrize("name", LAWS)
def test_toughness_is_kept(name):
    """Eq. (41): the threshold and a_f change with the law, the toughness does not."""
    ply = im7_8552()
    base = ply.fracture()
    material = load_law(name, ply.E1).material(base, ply.XT)
    assert material.toughnesses == base.toughnesses and material.thresholds[1:] == base.thresholds[1:]
    toughness = np.pi * material.lengths[0] * material.thresholds[0] * material.a1[0] / 2
    assert toughness == pytest.approx(ply.Gf, rel=1e-13)
    if name == "quadratic":
        assert material.thresholds[0] == pytest.approx(base.thresholds[0], rel=1e-13)
