"""Replaced ply constants, and crack fields that are uniform through the thickness."""

from dataclasses import fields as members
from math import pi

from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import pytest

from plyshell.charts import chart
from plyshell.forms import build, field_spaces
from plyshell.material import case_fracture, case_ply, hta_6376, im7_8552
from plyshell.postprocess import face_asymmetry


def test_default_ply():
    assert case_ply({"material": "HTA/6376"}) == hta_6376() and case_ply({}) == im7_8552()
    material = case_fracture({"lengths": [1.09, .27, .18]}, im7_8552())
    assert material == im7_8552().fracture([1.09, .27, .18]) and not material.uniform_through_thickness
    assert material.layers(2.) == (1, 4, 4) and material.sections(2.) == 4 and material.layers(1.) == (1, 2, 2)


def test_a_larger_toughness_changes_only_the_opening():
    case = {"material": "HTA/6376", "lengths": [1.02, .21, .21], "ply_constants": {"Gn": .7879}}
    ply, base = case_ply(case), hta_6376()
    assert [m.name for m in members(ply) if getattr(ply, m.name) != getattr(base, m.name)] == ["Gn"]
    new, old = case_fracture(case, ply), base.fracture()
    assert new.lengths == old.lengths and new.thresholds == old.thresholds and new.layers(1.) == old.layers(1.)
    assert (new.a1[0], *new.a1[2:]) == (old.a1[0], *old.a1[2:])
    assert new.a1[1] == pytest.approx(2 * .7879 / (pi * 73.26**2 / (2 * 10000)) / .21, rel=1e-14)


def test_isotropic_constants():
    E, nu = 70000., .3
    G, plane = E / (2 * (1 + nu)), E / (1 - nu**2)
    ply = case_ply({"ply_constants": {"E1": E, "E2": E, "G12": G, "nu12": nu, "nu23": nu}})
    expected = np.diag([plane, plane, G, G, G])
    expected[0, 1] = expected[1, 0] = nu * plane
    np.testing.assert_allclose(ply.elasticity().Q, expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("radius, split", [(None, True), (None, False), (20., False)])
def test_uniform_fields_equal_layers_with_equal_values(radius, split):
    comm, h, case = MPI.COMM_WORLD, 2., {"lengths": [1.09, .27, .18]}
    ply = case_ply(case)
    domain = mesh.create_rectangle(comm, ((0., 0.), (2., 1.5)), (3, 2))
    surface = chart(domain, "plate") if radius is None else chart(domain, "cyl_z", radius)
    results = []
    nodal = None
    for uniform in (False, True):
        material = case_fracture({**case, "uniform_damage_through_thickness": uniform}, ply)
        layers = material.layers(h)
        assert layers == ((0, 0, 0) if uniform else (1, 4, 4))
        fields = field_spaces(domain, 3, layers=layers, segments=material.sections(h))
        forms = build(fields, surface, ply.elasticity(), h, degree=3, angle=pi / 2, fracture_material=material,
                      split_segments=split)
        nodes = fields.damage.x.array.size // sum(n + 1 for n in layers)
        if nodal is None:
            random = np.random.default_rng(53)
            nodal = random.uniform(0, .98, (nodes, 3))
            motion = random.uniform(-.02, .02, fields.motion.x.array.size)
        fields.motion.x.array[:] = motion
        fields.damage.x.array[:] = np.repeat(nodal, [n + 1 for n in layers], axis=1).ravel()
        residual = fem.assemble_vector(fem.form(forms.motion_residual)).array.copy()
        levels = [fem.assemble_scalar(fem.form(form)) for form in forms.crack_by_level]
        starts = np.cumsum([0, *(n + 1 for n in layers)])
        gradient = fem.assemble_vector(fem.form(forms.damage_gradient)).array.reshape(nodes, -1)
        results.append((fem.assemble_scalar(fem.form(forms.elastic_energy)),
                        [sum(levels[a:b]) for a, b in zip(starts, starts[1:])], residual,
                        np.stack([gradient[:, a:b].sum(axis=1) for a, b in zip(starts, starts[1:])], axis=1),
                        [mean for mean, _ in face_asymmetry(fields, surface, 3)]))
    layered, uniform = results
    assert abs(uniform[0] / layered[0] - 1) <= 1e-12
    for i in (1, 4):
        np.testing.assert_allclose(uniform[i], layered[i], rtol=1e-12, atol=0)
    for i in (2, 3):
        assert np.linalg.norm(uniform[i] - layered[i]) <= 1e-12 * np.linalg.norm(layered[i])
