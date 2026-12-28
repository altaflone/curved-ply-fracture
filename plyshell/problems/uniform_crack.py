"""Crack energy of a crack that is uniform through the thickness, and of a difference between the levels (Section 6.2)."""

import csv
from math import ceil, pi
from time import perf_counter

from dolfinx import fem, mesh
import numpy as np
import ufl

from ..crack_energy import density, quadrature, station_levels
from ..material import im7_8552
from ..motion import assemble_scalar
from ..output import run_parameters, write_json, write_rows


def run(case, output, comm, mesh_file=None):
    start = perf_counter()
    if comm.size != 1:
        raise ValueError("This test runs on one process")
    output.mkdir(parents=True, exist_ok=True)
    material = im7_8552().fracture()
    rows = []
    for index, (field, length, toughness) in enumerate(zip("fns", material.lengths, material.toughnesses)):
        # The exact profile of a developed crack, interpolated linearly on 32 elements.
        half_count = ceil(5 * pi)
        x = np.linspace(-pi * length / 2, pi * length / 2, 2 * half_count + 1)
        domain = mesh.create_rectangle(comm, ((x[0], 0), (x[-1], 1)), (2 * half_count, 1))
        profile = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))
        profile.interpolate(lambda points: 1 - np.sin(abs(points[0]) / length))
        dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 2})
        for count in (1, 2):
            h = length * count / 0.4
            layers = material.layers(h)
            assert layers[index] == count
            integrand = 0
            for _, weight, position in quadrature(h, 5, max(layers)):
                phase, _, _ = station_levels((profile,) * (count + 1), position)
                integrand += weight * toughness * density(phase, profile, profile, ufl.Identity(2), h / count, length)
            energy = assemble_scalar(fem.form(integrand * dx), comm) / h
            rows.append({"field": field, "layers": count, "thickness": h, "length": length, "crack_energy": energy,
                         "toughness": toughness, "relative_error": abs(energy / toughness - 1)})
    write_rows(output / "history.csv", rows)
    with (output / "level_difference.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("length_over_layer_height", "coefficient", "relative_error"))
        for ratio in case["ratios"]:
            difference = 0.5
            reference = (ratio - 1 / (12 * ratio)) / pi  # Eq. (29)
            integrated = sum(weight * (difference * zeta - (difference * zeta)**2 + (ratio * difference)**2) / (pi * ratio)
                             for zeta, weight, _ in quadrature(1.0, 5))
            measured = integrated / difference**2
            writer.writerow((ratio, measured, abs(measured / reference - 1)))
    write_json(output / "params.json", run_parameters(comm, case))
    write_json(output / "status.json", {"status": "completed", "wall_time_seconds": perf_counter() - start})
