"""Strips in tension: cohesive law of the fibre and opening fields (Sections 6.2 and 8.5).

The strip is 20 mm long and 0.5 mm wide. The displacement across it is zero on both long edges, so that the lateral
strain vanishes as in a wide ply. One row of elements in the middle has 0.99 of the strength and fixes the position
of the crack. The opening is measured over a gauge length of pi times the regularisation length.
"""

from dataclasses import replace
from math import ceil, cos, pi, sin, sqrt
from time import perf_counter

from dolfinx import fem
import numpy as np
from scipy.optimize import brentq
import ufl

from ..charts import chart
from ..crack_energy import level_groups
from ..damage import DamageProblem
from ..fibre_laws import LARGEST_FIBRE_STRAIN, dual, load_law
from ..forms import build, field_spaces
from ..loads import component_bc, reaction
from ..material import im7_8552
from ..meshing import rectangular_mesh, stored_mesh, strip_layout, strip_mesh
from ..motion import OpeningProblem
from ..output import RunWriter, read_rows, write_json
from ..probes import opening_vector
from ..sampling import FibreStrainMaximum, LineIntegral, PointExpression, onset_max, station_response, station_stress
from ..steps import Outcome, solve_steps
from .cohesive import compare_with_linear_law

RADIUS = 100.  # of the curved strip, mm


def chord_chart(domain, length, radius):
    """Cylinder along y, turned so that the ends of the strip lie on the x axis."""
    surface = chart(domain, "cyl_y", radius)
    midpoint = length / (2 * radius)
    c, s = cos(midpoint), sin(midpoint)
    rotation = ufl.as_matrix(((c, 0, -s), (0, 1, 0), (s, 0, c)))
    centre = ufl.as_vector((0., 0., radius))
    return replace(surface, r0=rotation * (surface.r0 + centre) - centre,
                   A=tuple(rotation * base for base in surface.A), N=rotation * surface.N,
                   T1=rotation * surface.T1, T2=rotation * surface.T2,
                   e1=rotation * surface.e1, e2=rotation * surface.e2, radial=rotation * surface.radial)


def strip_state(case, comm, mesh_path, mesh=None):
    """Mesh, fields, surface, material and the local strength factor.

    `band_refinement` makes the elements of the cohesive zone 2 or 4 times smaller than l/4 of the matrix fields.
    """
    ply = im7_8552()
    material = ply.fracture()
    length, width, h = case["length"], case["width"], case["thickness"]
    size = min(material.lengths[1:]) / 4
    nx, ny = ceil(length / size), ceil(width / size)
    nx += nx % 2 == 0
    spacing = (length / nx, width / ny)
    refinement = case.get("band_refinement", 1)
    if refinement > 1:
        mechanism = int(case["angle_degrees"] == 90)
        points, triangles, sides, spacing = strip_layout(length, width, nx, ny, pi * material.lengths[mechanism], refinement)
    if mesh or mesh_path.is_file():
        data = stored_mesh(mesh_path if mesh_path.is_file() else mesh, comm)
    elif refinement > 1:
        data = strip_mesh(comm, points, triangles, sides, mesh_path)
    else:
        data = rectangular_mesh(comm, ((0, length), (0, width)), divisions=(nx, ny), mesh_path=mesh_path)
    domain = data.mesh
    fields = field_spaces(domain, case["degree"], layers=material.layers(h))
    surface = chord_chart(domain, length, RADIUS) if case.get("curved") else chart(domain, "plate")
    factor = fem.Function(fem.functionspace(domain, ("DG", 0)))
    middle = length / 2
    factor.interpolate(lambda x: np.where(abs(x[0] - middle) < spacing[0] / 2, 0.99, 1.0))
    return data, fields, surface, ply, material, factor, spacing


def cohesive_opening(case, fields, surface, elastic, material, factor, fibre_law=None):
    """Integral over the centre line of the strain that is not elastic strain of the undamaged ply."""
    angle = case["angle_degrees"] * pi / 180
    field = int(case["angle_degrees"] == 90)
    strain, stress, weights = station_response(fields, surface, elastic, material, case["thickness"], angle, 0,
                                              strength_factor=factor, fibre_law=fibre_law, with_weights=True)
    if fibre_law is None:
        density = strain[field] - stress[field] / float(elastic.Q[field, field])
    else:
        wf, wn, _, _ = weights
        e = ufl.conditional(ufl.ge(stress[0], 0), fibre_law.tensile_strain(elastic, strain, stress, wf), stress[0] / elastic.E1)
        c = ufl.conditional(ufl.ge(stress[1], 0), wn, 1) * elastic.nu12 * elastic.nu21
        density = strain[0] - (e - c * stress[0] / elastic.E1)
    yc = case["width"] / 2
    return LineIntegral(density, fields.motion.function_space.mesh, (0, yc), (case["length"], yc))


def write_fields_of_largest_load(writer, fields, comm):
    rows = comm.bcast(read_rows(writer.history) if comm.rank == 0 else None, root=0)
    row = max(rows, key=lambda row: float(row["traction"]))
    number, load = int(row["number"]), float(row["load"])
    final = fields.motion.x.array.copy(), fields.damage.x.array.copy()
    with np.load(writer.root / f"checkpoint_{number:08d}" / f"rank_{comm.rank:04d}.npz") as data:
        fields.motion.x.array[:], fields.damage.x.array[:] = data["motion"], data["damage"]
    writer.write_fields(number, load)
    fields.motion.x.array[:], fields.damage.x.array[:] = final


def run(case, output, comm, mesh=None):
    start = perf_counter()
    if comm.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    data, fields, surface, ply, material, factor, spacing = strip_state(case, comm, output / "mesh.msh", mesh)
    domain, tags = data.mesh, data.facet_tags
    length, width, h = case["length"], case["width"], case["thickness"]
    middle = length / 2
    degree, stations = case["degree"], 5
    layers = fields.layers
    elastic = ply.elasticity()
    curved = case.get("curved", False)
    along = case["angle_degrees"] == 0
    fibre_law = None
    if name := case.get("fibre_law"):
        if not along:
            raise ValueError("A fibre law is tested on the strip with fibres along its length")
        fibre_law = load_law(name, ply.E1)
        material = fibre_law.material(material, ply.XT)
    mechanism = 0 if along else 1
    strength = ply.XT if along else ply.YT
    angle = case["angle_degrees"] * pi / 180
    forms = build(
        fields, surface, elastic, h, degree=degree, angle=angle,
        fracture_material=material, strength_factor=factor, stations=stations, fibre_law=fibre_law,
        split_segments=case.get("split_thickness_integrals", False),
    )
    motion = fields.motion
    bcs = [component_bc(motion, 0, 0, 1, tags.find(4))[0]]
    if curved:
        # Pinned ends: the ends keep their height and turn freely about y.
        ends = np.concatenate((tags.find(4), tags.find(2)))
        bcs.extend(component_bc(motion, field, component, 1, ends)[0]
                   for field, component in ((0, 2), (1, 1)))
    else:
        # Membrane state: no deflection and no tilt anywhere.
        dim = domain.topology.dim
        cell_map = domain.topology.index_map(dim)
        cells = np.arange(cell_map.size_local + cell_map.num_ghosts, dtype=np.int32)
        bcs.extend(component_bc(motion, field, component, dim, cells)[0]
                   for field, component in ((0, 2), (1, 0), (1, 1)))
    long_edges = np.concatenate((tags.find(1), tags.find(3)))
    bcs.append(component_bc(motion, 0, 1, 1, long_edges)[0])
    loaded, displacement = component_bc(motion, 0, 0, 1, tags.find(2))
    bcs.append(loaded)
    half_gauge = pi * material.lengths[mechanism] / 2
    x_right, x_left = middle + half_gauge, middle - half_gauge
    opening = opening_vector(motion, degree, ((x_right, 0), (x_right, width)),
                             ((x_left, 0), (x_left, width)), (1, 0, 0))
    solver = OpeningProblem(fields, forms, bcs, opening, lambda value: setattr(displacement, "value", value), (loaded,),
                            relative_to_forces=case.get("tolerance", "forces") == "forces")
    try:
        solver.calibrate(case.get("calibration_factor", 1.0))
    except (RuntimeError, ValueError) as error:
        if comm.rank == 0:
            write_json(output / "status.json", {"status": "stopped_unconverged", "step": 0, "reason": str(error)})
        solver.close()
        return
    onset = onset_max(fields, surface, elastic, material, h, angle, degree, stations,
                      strength_factor=factor, fibre_law=fibre_law)
    # The linear estimate is too large for a curved strip, which straightens first; it takes the increment of the flat one.
    base = case.get("base_increment", solver.reference_opening / np.sqrt(onset) / 200)
    solver.reset()
    damage = DamageProblem(fields, forms)
    resume = (output / "checkpoint.json").is_file()
    writer = RunWriter(output, fields, forms, {
        **case, "cells": domain.topology.index_map(2).size_global, "dofs": fields.dofs,
        "cell_lengths": spacing, "stations": stations, "layers": list(layers), "lengths": list(material.lengths),
        "unit_opening": solver.reference_opening, "unit_onset": onset, "base_increment": base,
        "fibre_threshold": material.thresholds[0], "fibre_a": material.a1[0],
    }, write_every=case["write_every"], resume=resume, peak_fields=not curved)
    area = width * h
    peak, traction, peak_opening = 0.0, 0.0, 0.0
    material_stress = 0.0
    initial, previous = {}, None
    if resume:
        checkpoint = writer.restore()
        initial = {"initial_step": checkpoint["number"], "initial_load": checkpoint["load"],
                   "next_increment": checkpoint["next_increment"]}
        rows = read_rows(writer.history)
        peak_row = max(rows, key=lambda row: float(row["traction" if curved else "material_stress"]))
        peak, peak_opening = float(peak_row["traction" if curved else "material_stress"]), float(peak_row["load"])
        previous = rows[-1]
        traction, material_stress = float(previous["traction"]), float(previous["material_stress"])
        solver.restore_control((checkpoint["load"], float(previous["load_factor"])))

    def stress_at(zeta):
        return station_stress(fields, surface, elastic, material, h, angle, zeta, strength_factor=factor, fibre_law=fibre_law)

    stress = PointExpression(stress_at(0), domain, (middle, width / 2))
    separation = None if curved else cohesive_opening(case, fields, surface, elastic, material, factor, fibre_law)
    if separation is not None and fibre_law is not None:
        # The integrand of a nonlinear law is less smooth; an error of 1e-4 of the critical opening, Eq. (41), is allowed.
        separation.orders = (8, 16, 32, 64, 128)
        separation.accept = 1e-4 * ply.Gf * sqrt(2 / (ply.E1 * fibre_law.threshold(ply.XT)))
    strain = (FibreStrainMaximum(fields, surface, elastic, material, h, angle, degree, stations, fibre_law,
                                 strength_factor=factor) if fibre_law else None)
    largest_strain = 0.
    face_stress = float("inf")
    if curved:
        face_fields = next(iter(level_groups(ufl.split(fields.damage), layers)))
        face_damage = [PointExpression(phi, domain, (middle, width / 2)) for phi in (face_fields[0], face_fields[-1])]
        face_stresses = [PointExpression(stress_at(zeta)[0], domain, (middle, width / 2)) for zeta in (-h / 2, h / 2)]
        # The strip is separated when the fibre stress at both faces is below the stress whose energy is 1e-4 of U(X_T).
        threshold = material.thresholds[0]
        final_strength = brentq(lambda force: float(dual(fibre_law.numeric, np.array([force]))[0]) - threshold * .01**2,
                                0., strength)

    def record(step):
        nonlocal peak, traction, peak_opening, material_stress, largest_strain, face_stress
        solver.assemble_residual(solver.b)
        force = reaction(solver.b, (loaded,))
        traction = force / area
        material_stress = float(stress.evaluate()[mechanism])
        largest = traction if curved else material_stress
        values = {"load_factor": solver.factor, "reaction": force, "traction": traction, "material_stress": material_stress,
                  **solver.roundoff_statistics(previous)}
        if separation is not None:
            values["separation"] = separation.evaluate()
        if strain is not None:
            largest_strain = strain.evaluate()
            values["max_undamaged_fibre_strain"] = largest_strain
        if curved:
            sigmas = [float(probe.evaluate()[0]) for probe in face_stresses]
            face_stress = max(sigmas)
            values.update(fibre_lower_face=float(face_damage[0].evaluate()[0]),
                          fibre_upper_face=float(face_damage[1].evaluate()[0]),
                          fibre_lower_face_stress=sigmas[0], fibre_upper_face_stress=sigmas[1])
        writer.record(step, values, new_peak=largest > peak, checkpoint=fibre_law is not None)
        if largest > peak:
            peak, peak_opening = largest, step.load

    softened = False

    def increment_after_peak():
        """Strips with a fibre law: 1e-3 mm once the stress has fallen by 2 %, and the base increment before in a curved strip."""
        nonlocal softened
        softened = softened or (peak > 0 and (traction if curved else material_stress) < .98 * peak)
        return 1e-3 if softened else base if curved else None

    def stop(step):
        if largest_strain > LARGEST_FIBRE_STRAIN:
            return True
        if curved:
            return step.load > peak_opening and face_stress <= final_strength and traction < .01 * peak
        return step.load > peak_opening and material_stress <= 0.1 * strength

    try:
        outcome = solve_steps(
            solver, damage, update_load=solver.set_opening, record=record,
            stop=stop, target=float("inf"), base_increment=base, maximum_increment=16 * base, **initial,
            peak_passed=lambda: (traction if curved else material_stress) < peak,
            fixed_increment=increment_after_peak if case.get("fixed_increment_after_peak") else None,
        )
        if largest_strain > LARGEST_FIBRE_STRAIN:
            outcome = Outcome("stopped_strain_limit", outcome.step, outcome.load,
                              f"The strain of the undamaged fibre exceeded {LARGEST_FIBRE_STRAIN:g}")
        writer.finish(outcome, perf_counter() - start, **solver.roundoff_statistics(previous))
        if curved and outcome.status == "completed":
            write_fields_of_largest_load(writer, fields, comm)
        if comm.rank == 0 and outcome.step and fibre_law is None:
            write_json(output / "cohesive_law.json", compare_with_linear_law(
                read_rows(writer.history), strength, material.toughnesses[mechanism], field="fn"[mechanism], area=area))
    finally:
        damage.close()
        solver.close()
