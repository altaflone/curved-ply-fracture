"""Conditions that end a study, and the crack tip in a tube (Sections 7 and 8.4)."""

from math import pi

from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import pytest

from plyshell.charts import chart
from plyshell.end_rules import Burst, EdgeTip, split_end, steady_load, tip_position
from plyshell.forms import build, field_spaces
from plyshell.material import im7_8552


def test_steady_load_over_ten_millimetres():
    assert not steady_load([(2., 1000.), (11.9, 1002.)])
    assert steady_load([(0., 930.), (10., 1000.), (15., 1004.), (20., 1007.)])
    assert not steady_load([(0., 1000.), (10., 1010.)])
    assert not steady_load([(0., 1000.), (5., 1020.), (10., 1001.)])


def test_splits_end_at_a_grip_or_after_the_load_has_fallen():
    assert split_end([(1., 900.)], 900., 1000., .9) is None
    assert "grip" in split_end([(1., 900.)], 900., 1000., .900001)
    assert split_end([(1., 300.)], 300., 1000., 0.) is None
    assert "maximum" in split_end([(1., 299.)], 299., 1000., 0.)


def test_the_first_pressure_maximum_stays_the_reference():
    burst = Burst()
    for number, pressure, crack in ((1, .3, 0), (2, .32, .4), (3, .319, .6), (4, .315, 1), (5, .34, 5.39)):
        assert not burst.accept(number, number / 100, pressure, crack)
    assert burst.accept(6, .06, .35, 5.4)
    assert (burst.first["step"], burst.drop["step"], burst.later_maximum["step"]) == (2, 4, 6)


def test_tip_position():
    y = np.array([12., 10., 11., 9., 10.5, 11.5])
    phi = np.array([.1, 1., .97, 1., .99, .93])
    assert tip_position(y, phi, 10.) == pytest.approx(11.25)
    assert tip_position(y, .5 * phi, 10.) is None


def test_tip_and_energy_of_an_ideal_crack():
    """One half of the crack lies in the quarter model, so that its energy grows by G_n h da / 2, Eq. (24)."""
    ply = im7_8552()
    material = ply.fracture()
    length, h = material.lengths[1], 1.
    domain = mesh.create_rectangle(MPI.COMM_SELF, ((0., 8.), (.6, 14.)), (60, 60))
    layers = material.layers(h)
    fields = field_spaces(domain, 3, layers=layers, segments=material.sections(h))
    forms = build(fields, chart(domain, "cyl_z", 50.), ply.elasticity(), h, degree=3, angle=pi / 2, fracture_material=material)
    space = fields.damage.function_space
    x = space.tabulate_dof_coordinates()
    tip, energies = EdgeTip(space, layers, 10.), []
    crack = [fem.form(form) for form in forms.crack_by_level]
    for end in (11., 13.):
        # Profile of a one-dimensional crack: 1 - sin(x / l) for x < pi l / 2. It ends at y = end.
        profile = np.where(x[:, 0] < pi * length / 2, 1 - np.sin(np.minimum(x[:, 0] / length, pi / 2)), 0.)
        damage = fields.damage.x.array.reshape(len(x), -1)
        damage[:] = 0.
        damage[:, layers[0] + 1:layers[0] + layers[1] + 2] = (profile * (x[:, 1] <= end + 1e-9))[:, None]
        assert end <= tip(fields.damage.x.array) <= end + .1
        energies.append(sum(fem.assemble_scalar(form) for form in crack))
    assert (energies[1] - energies[0]) / (2. * material.toughnesses[1] * h) == pytest.approx(.5, rel=5e-3)
