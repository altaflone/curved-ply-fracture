"""Isotropic elastic tube with an axial through-crack under internal pressure (Section 6.3).

The potential at two crack lengths gives the energy release rate and the bulging factor M(a) of Eq. (33). One quarter
is modelled; the crack is a free part of the symmetry edge.
"""

from time import perf_counter

from dolfinx import fem, mesh
import numpy as np
import ufl

from ..charts import chart
from ..forms import build, field_spaces
from ..loads import component_bc, line_work, reaction, surface_work, symmetry
from ..material import Ply
from ..meshing import TipRefinement, rectangular_mesh, stored_mesh
from ..motion import MotionProblem, assemble_scalar
from ..output import RunWriter, write_json
from ..steps import solve_steps


def parameter_mesh(comm, case, path=None):
    """Elements of 0.1 mm within 3 mm of the crack tip and 4 mm far from it."""
    radius, crack = case["radius"], case["crack_length"]
    return rectangular_mesh(
        comm, ((0, np.pi * radius), (0, case["half_length"])),
        splits=((), (), (), (crack,)),
        refinement=TipRefinement(((0, crack),), 0.1, 4.0),
        mesh_path=path,
    )


def run(case, output, comm, mesh_file=None):
    start = perf_counter()
    if comm.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    data = stored_mesh(mesh_file, comm) if mesh_file else parameter_mesh(comm, case, output / "mesh.msh")
    domain, tags = data.mesh, data.facet_tags
    degree = case["degree"]
    fields = field_spaces(domain, degree, fracture_active=False)
    radius, crack, h = case["radius"], case["crack_length"], case["thickness"]
    surface = chart(domain, "cyl_z", radius)
    pressure = fem.Constant(domain, 0.0)
    right = np.pi * radius
    edge = tags.find(4)
    intact = edge[mesh.compute_midpoints(domain, 1, edge)[:, 1] >= crack]
    motion = fields.motion
    bcs = [
        *symmetry(motion, np.concatenate((intact, tags.find(2))), 1, 0),
        *symmetry(motion, tags.find(1), 2, 1),
    ]
    point = (right, case["half_length"])
    domain.topology.create_connectivity(0, domain.topology.dim)
    vertex = mesh.locate_entities(domain, 0, lambda x: np.linalg.norm(x[:2].T - point, axis=1) <= 1e-10)
    support = component_bc(motion, 0, 0, 0, vertex)[0]
    bcs.append(support)
    # Pressure on the undeformed surface and the axial force of the closed ends.
    dead = line_work(motion, surface, ufl.as_vector((0, 0, pressure * radius / 2)), tags, 3, degree)
    dead += surface_work(motion, surface, pressure * surface.N, degree)
    elastic = Ply.isotropic(case["E"], case["nu"]).elasticity()
    forms = build(fields, surface, elastic, h, degree=degree, dead_work=dead, shifter=case["shifter"])
    solver = MotionProblem(fields, forms, bcs)
    writer = RunWriter(output, fields, forms, {
        **case, "cells": domain.topology.index_map(2).size_global, "dofs": fields.dofs,
    }, write_every=1)
    potential = fem.form(forms.potential)
    result = {}

    def record(step):
        solver.assemble_residual(solver.b)
        result.update(potential=assemble_scalar(potential, comm), support_reaction=float(reaction(solver.b, (support,))),
                      pressure=float(pressure.value))
        writer.record(step, result)

    try:
        p = case["hoop_stress"] * h / radius
        outcome = solve_steps(
            solver, None, update_load=lambda value: setattr(pressure, "value", value),
            record=record, stop=lambda step: False, target=p, base_increment=p, maximum_increment=p,
        )
        writer.finish(outcome, perf_counter() - start)
        if comm.rank == 0:
            write_json(output / "potential.json", result)
    finally:
        solver.close()
