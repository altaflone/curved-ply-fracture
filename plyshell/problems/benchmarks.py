"""Elastic shell benchmarks (Section 6.1).

Thin roof (Scordelis-Lo), pinched cylinder and pinched hemisphere are linear; a cantilever is rolled up to a full
circle with exact rotations. By symmetry a quarter of the roof and of the hemisphere, and an eighth of the cylinder,
is modelled.
"""

from math import cos, pi, sin
from time import perf_counter

from dolfinx import mesh
import numpy as np
import ufl

from ..charts import chart
from ..forms import build, field_spaces
from ..loads import PointLoad, component_bc, reaction, surface_work, symmetry
from ..material import Ply
from ..meshing import rectangular_mesh, stored_mesh
from ..motion import MotionProblem
from ..output import RunWriter, write_json
from ..steps import Outcome, Step, solve_steps


def displacement_at(motion, point):
    probe = PointLoad.at_vertex(motion, point, (0, 0, 0))
    comm = motion.function_space.mesh.comm
    local = np.array([motion.x.array[i] if i is not None else 0 for i in probe.dofs],
                     dtype=motion.x.array.dtype)
    result = np.empty_like(local)
    comm.Allreduce(local, result)
    return result


def run(case, output, comm, mesh_file=None):
    start = perf_counter()
    problem, degree, thickness, bounds = (case[key] for key in ("benchmark", "degree", "thickness", "bounds"))
    if comm.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    data = (stored_mesh(mesh_file, comm) if mesh_file else
            rectangular_mesh(comm, bounds, divisions=case["divisions"], mesh_path=output / "mesh.msh"))
    domain, tags = data.mesh, data.facet_tags
    surface = chart(domain, case["chart"], case.get("radius"))
    fields = field_spaces(domain, degree, fracture_active=False)
    motion = fields.motion
    elastic = Ply.isotropic(case["E"], case["nu"]).elasticity()
    bcs, points, dead_work = [], [], 0
    if problem in {"scordelis_lo", "pinched_cylinder"}:
        # Rigid diaphragm at the end, symmetry in the middle and along the crown.
        bcs.extend(component_bc(motion, 0, i, 1, tags.find(3))[0] for i in (1, 2))
        bcs.extend(symmetry(motion, tags.find(1), 0, 1))
        bcs.extend(symmetry(motion, tags.find(4), 1, 0))
        if problem == "scordelis_lo":
            dead_work = surface_work(motion, surface, ufl.as_vector((0, 0, -case["load"])), degree)
            probe = (bounds[0][1], bounds[1][0])
        else:
            bcs.extend(symmetry(motion, tags.find(2), 2, 0))
            probe = (bounds[0][0], bounds[1][0])
            points.append(PointLoad.at_vertex(motion, probe, (0, 0, -case["load"])))
    elif problem == "pinched_hemisphere":
        bcs.extend(symmetry(motion, tags.find(1), 1, 1))
        bcs.extend(symmetry(motion, tags.find(3), 0, 1))
        probe = (bounds[0][1], bounds[1][0])
        second = (bounds[0][1], bounds[1][1])
        points.extend((
            PointLoad.at_vertex(motion, probe, (case["load"], 0, 0)),
            PointLoad.at_vertex(motion, second, (0, -case["load"], 0)),
        ))
        # One point carries no load and only fixes the height.
        midpoint = (bounds[0][1], (bounds[1][0] + bounds[1][1]) / 2)
        vertices = mesh.locate_entities(
            domain, 0, lambda x: np.linalg.norm(x[:2].T - midpoint, axis=1) <= 1e-10,
        )
        gauge = component_bc(motion, 0, 2, 0, vertices)[0]
        bcs.append(gauge)
    elif problem == "rolled_cantilever":
        for field, count in ((0, 3), (1, 2)):
            bcs.extend(component_bc(motion, field, i, 1, tags.find(4))[0] for i in range(count))
        end_rotation, rotation = component_bc(motion, 1, 0, 1, tags.find(2))
        bcs.extend((end_rotation, component_bc(motion, 1, 1, 1, tags.find(2))[0]))
        probe = (bounds[0][1], (bounds[1][0] + bounds[1][1]) / 2)
    else:
        raise ValueError(f"Unknown benchmark {problem}")

    forms = build(fields, surface, elastic, thickness, degree=degree, dead_work=dead_work)
    solver = MotionProblem(fields, forms, bcs, points)
    resume = problem == "rolled_cantilever" and (output / "checkpoint.json").exists()
    writer = RunWriter(output, fields, forms, {
        **case, "cells": domain.topology.index_map(2).size_global, "dofs": fields.dofs,
    }, write_every=case["write_every"], resume=resume)
    try:
        if problem != "rolled_cantilever":
            unconstrained = solver.b.duplicate()
            solver.linear_step(unconstrained)
            displacement = displacement_at(motion, probe)
            result = {"displacement": float(displacement[0] if problem == "pinched_hemisphere" else -displacement[2])}
            if problem == "pinched_hemisphere":
                result["support_reaction"] = float(reaction(unconstrained, (gauge,)))
            unconstrained.destroy()
            step = Step(1, case["load"], case["load"], case["load"], 1, 1, 0)
            writer.record(step, result, new_peak=True)
            if comm.rank == 0:
                write_json(output / "benchmark.json", result)
            outcome = Outcome("completed", 1, step.load, "Linear solution")
        else:
            outcome = roll(case, solver, writer, motion, probe, rotation, end_rotation, resume)
        writer.finish(outcome, perf_counter() - start)
    finally:
        solver.close()


def roll(case, solver, writer, motion, probe, rotation, end_rotation, resume):
    """Prescribe the end rotation up to 2 pi and compare tip and moment with the exact circle."""
    bounds = case["bounds"]
    length, width = bounds[0][1] - bounds[0][0], bounds[1][1] - bounds[1][0]
    stiffness = case["E"] * width * case["thickness"]**3 / 12
    increment = 2 * pi / case["increments"]
    outcome = Outcome("completed", 0, 0.0, "Initial state")
    if resume:
        checkpoint = writer.restore()
        outcome = Outcome("completed", checkpoint["number"], checkpoint["load"], "Restored state")

    def record(step):
        solver.assemble_residual(solver.b)
        tip = displacement_at(motion, probe) + np.array((length, 0, 0))
        angle = step.load
        exact = (length * sin(angle) / angle, 0, -length * (1 - cos(angle)) / angle)
        moment = float(reaction(solver.b, (end_rotation,)))
        exact_moment = stiffness * angle / length
        writer.record(step, {
            "tip_x": tip[0], "tip_y_offset": tip[1], "tip_z": tip[2],
            "tip_x_reference": exact[0], "tip_z_reference": exact[2],
            "tip_error": np.linalg.norm(tip - exact),
            "moment": moment, "moment_reference": exact_moment,
            "moment_relative_error": abs(moment - exact_moment) / exact_moment,
        })

    for k in range(1, case["increments"] + 1):
        target = k * increment
        if outcome.load >= target:
            continue
        outcome = solve_steps(
            solver, None, update_load=lambda value: setattr(rotation, "value", value),
            record=record, stop=lambda step: False, target=target,
            base_increment=increment, maximum_increment=increment,
            initial_step=outcome.step, initial_load=outcome.load,
        )
        if outcome.status != "completed":
            break
    return outcome
