"""Refined bands, the check that cracks stay inside, and the restart from zero on a wider band (Section 4.2)."""

import csv
import json
from math import cos, pi, sin

from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import pytest

from plyshell.material import hta_6376, im7_8552
from plyshell.meshing import CrackRefinement, strip_layout
from plyshell.refinement import RefinementCheck, crack_bands, run_with_restarts


@pytest.mark.parametrize("ply", (im7_8552(), hta_6376()))
def test_target_sizes_and_widths(ply):
    lf, ln, ls = lengths = ply.fracture().lengths
    bands = crack_bands({}, lengths, ((9.6, 75.),), (1., 0.), (1., 0.))
    assert bands.matrix_size == min(ln, ls) / 4 and bands.fibre_size == lf / 4
    assert bands.matrix_width == pytest.approx(3 * pi / 4 * max(ln, ls)) and bands.fibre_width == pytest.approx(3 * pi / 4 * lf)
    wide = crack_bands({"band_scales": {"matrix": 2}, "elements_per_length": 6}, lengths, bands.tips, (1., 0.), (1., 0.))
    assert wide.matrix_width == 2 * bands.matrix_width and wide.matrix_size == min(ln, ls) / 6


def test_prescribed_size_inside_and_outside_the_bands():
    angle = pi / 6
    bands = CrackRefinement(((5., 5.),), (cos(angle), sin(angle)), (1., 0.), .05, .25, .4, 2.)
    along = np.array([[5 + 8 * cos(angle), 5 + 8 * sin(angle)]])
    normal = np.array([-sin(angle), cos(angle)])
    assert bands.prescribed(along)[0] == .05
    assert bands.prescribed(along + .39 * normal)[0] == .05
    assert bands.prescribed(along + 1.4 * normal)[0] == pytest.approx(.05 + 1.95 / 10)


@pytest.mark.parametrize("distance, outside", ((.05, False), (.10, True)))
def test_a_crack_beside_the_band_is_found(distance, outside):
    """The size grows by 1.95 mm over 10 mm, so that 4/3 of the target is passed at less than 0.1 mm from the band."""
    bands = CrackRefinement(((2., 6.),), (1., 0.), (1., 0.), .05, .2, .25, .25)
    y = 6.25 + distance
    domain = mesh.create_rectangle(MPI.COMM_SELF, ((0., y - 1.), (12., y + 1.)), (24, 4))
    space = fem.functionspace(domain, ("Lagrange", 1, (6,)))
    damage = np.zeros((len(space.tabulate_dof_coordinates()), 6))
    points = space.tabulate_dof_coordinates()
    damage[np.isclose(points[:, 1], y) & (points[:, 0] > 6.), 2] = .6
    check = RefinementCheck(space, (1, 1, 1), bands)
    assert check.bands_to_widen(damage.ravel()) == (["matrix"] if outside else [])


def test_restart_on_a_wider_band(tmp_path):
    calls = []

    def attempt(case, output, comm, given):
        calls.append((case.get("band_scales"), given, case.get("replay_openings")))
        output.mkdir(exist_ok=True)
        with (output / "history.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("number", "load", "reaction", "crack_energy_n"))
            writer.writerows((i + 1, .01 * (i + 1), 100. * (i + 1), .02 * i) for i in range(8))
        (output / "status.json").write_text(json.dumps({"status": "restart"}))
        return ["matrix"]

    case = {"replay_after_restart": True, "thickness": 1.}
    run_with_restarts(attempt, case, tmp_path / "run", MPI.COMM_SELF, "mesh of the first attempt")
    output = tmp_path / "run"
    # The first attempt is kept, the second has twice the width of the matrix band and its own mesh; there is no third.
    assert calls == [(None, "mesh of the first attempt", None),
                     ({"matrix": 2, "fibre": 1}, None, str(output / "replay_openings.json"))]
    assert (output / "attempt_1/history.csv").is_file()
    assert json.loads((output / "status.json").read_text())["status"] == "stopped_refinement"
    openings = json.loads((output / "replay_openings.json").read_text())
    assert [round(row["opening"], 6) for row in openings] == [.01, .02, .03, .04, .05, .06, .07]  # without the last state
    assert [row["selected"] for row in openings] == [True, True, True, False, False, True, True]


@pytest.mark.parametrize("refinement", (2, 4))
def test_refined_strip_is_conforming(refinement):
    points, triangles, sides, spacing = strip_layout(20., .5, 101, 3, .8, refinement)
    corners = points[triangles - 1][:, :, :2]  # nodes are numbered from 1
    area = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 2
    assert np.all(area > 0) and area.sum() == pytest.approx(10.)
    edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = sum(len(side) - 1 for side in sides)
    assert counts.max() == 2 and np.sum(counts == 1) == boundary
    assert spacing[1] == pytest.approx(.5 / 3 / refinement)
