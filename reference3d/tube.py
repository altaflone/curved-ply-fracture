"""Linear elastic tube with an axial through-crack: quadratic tetrahedra on the exact cylinder (Section 6.3)."""

from itertools import combinations
from time import perf_counter

from dolfinx import default_scalar_type, fem, mesh
from dolfinx.fem import petsc as fp
from dolfinx.io import XDMFFile
from dolfinx.io.gmsh import model_to_mesh
import gmsh
from mpi4py import MPI
import numpy as np
import ufl

from plyshell.motion import assemble_scalar
from plyshell.output import run_parameters, write_json, write_rows
from plyshell.problems.tube import parameter_mesh


def tetrahedral_columns(base, crack, thickness):
    """Extrude the triangles of the shell mesh: three layers within 3 mm of the crack tip, two elsewhere."""
    domain = base.mesh
    cells = np.arange(domain.topology.index_map(2).size_local, dtype=np.int32)
    triangles = mesh.entities_to_geometry(domain, 2, cells)
    coordinates = domain.geometry.x[:, :2]
    near = np.linalg.norm(coordinates - (0, crack), axis=1) <= 3
    columns = []
    vertices = []
    for coordinate, fine in zip(coordinates, near):
        levels = np.linspace(-thickness / 2, thickness / 2, 4 if fine else 3)
        columns.append(np.arange(len(vertices), len(vertices) + len(levels)))
        vertices.extend((*coordinate, level) for level in levels)
    vertices = np.array(vertices)
    tetrahedra = []
    for triangle in triangles:
        indices = [columns[vertex] for vertex in triangle]
        current = [row[0] for row in indices]
        advances = sorted(
            (vertices[node, 2], node, i) for i, nodes in enumerate(indices) for node in nodes[1:]
        )
        for _, node, i in advances:
            tetrahedra.append([*current, node])
            current[i] = node
    return vertices, np.array(tetrahedra, dtype=np.int64)


def orient_and_label(vertices, tetrahedra, case):
    """Orient the elements and sort the boundary: 1 symmetry edges, 2 mid-length, 3 end, 4 inside, 5 outside, 6 crack."""
    radius, thickness = case["radius"], case["thickness"]
    crack, end = case["crack_length"], case["half_length"]
    def physical(points):
        angle = points[:, 0] / radius
        r = radius + points[:, 2]
        return np.column_stack((r * np.cos(angle), r * np.sin(angle), points[:, 1]))

    x = physical(vertices)
    orientation = np.linalg.det(x[tetrahedra[:, 1:]] - x[tetrahedra[:, :1]])
    flip = orientation < 0
    tetrahedra[flip, 0], tetrahedra[flip, 1] = tetrahedra[flip, 1].copy(), tetrahedra[flip, 0].copy()

    facets = np.concatenate([tetrahedra[:, ids] for ids in combinations(range(4), 3)])
    facets = np.sort(facets, axis=1)
    unique, counts = np.unique(facets, return_counts=True, axis=0)
    exterior = unique[counts == 1]
    a, z, t = vertices[exterior].transpose(2, 0, 1)
    eps = 1e-9
    near = (np.abs(a) <= eps).all(axis=1)
    far = (np.abs(a - np.pi * radius) <= eps).all(axis=1)
    intact = (z >= crack - eps).all(axis=1)
    at_bottom = (np.abs(z) <= eps).all(axis=1)
    at_end = (np.abs(z - end) <= eps).all(axis=1)
    inner = (np.abs(t + thickness / 2) <= eps).all(axis=1)
    outer = (np.abs(t - thickness / 2) <= eps).all(axis=1)
    selectors = (far | (near & intact), at_bottom, at_end, inner, outer, near & ~intact)
    assert np.all(np.sum(selectors, axis=0) == 1)
    return physical, [exterior[selector] for selector in selectors]


def quadratic_elements(vertices, tetrahedra, facets, physical):
    """Share the same exact cylindrical edge midpoints between all elements."""
    geometry = list(vertices)
    nodes = {}

    def edge(a, b):
        key = (min(a, b), max(a, b))
        if key not in nodes:
            nodes[key] = len(geometry)
            geometry.append((vertices[a] + vertices[b]) / 2)
        return nodes[key]

    def extend(elements, ordering):
        return np.array([
            [*element, *(edge(element[a], element[b]) for a, b in ordering)] for element in elements
        ], dtype=np.int64) + 1

    volumes = extend(tetrahedra, ((0, 1), (1, 2), (2, 0), (0, 3), (3, 2), (3, 1)))
    surfaces = [extend(group, ((0, 1), (1, 2), (2, 0))) for group in facets]
    return physical(np.array(geometry)), volumes, surfaces


def solid_mesh(comm, case, output):
    initialized = False
    error = None
    if comm.rank == 0:
        try:
            base = parameter_mesh(MPI.COMM_SELF, case)
            vertices, tets = tetrahedral_columns(base, case["crack_length"], case["thickness"])
            physical, facets = orient_and_label(vertices, tets, case)
            xyz, volumes, surfaces = quadratic_elements(vertices, tets, facets, physical)
            gmsh.initialize(readConfigFiles=False)
            initialized = True
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("annular_cylinder")
            for tag in range(1, len(surfaces) + 1):
                gmsh.model.addDiscreteEntity(2, tag)
                gmsh.model.addPhysicalGroup(2, [tag], tag)
            gmsh.model.addDiscreteEntity(3, 1, list(range(1, len(surfaces) + 1)))
            gmsh.model.addPhysicalGroup(3, [1], 1)
            gmsh.model.mesh.addNodes(3, 1, np.arange(1, len(xyz) + 1), xyz.ravel())
            gmsh.model.mesh.addElementsByType(1, 11, [], volumes.ravel())
            for tag, cells in enumerate(surfaces, 1):
                gmsh.model.mesh.addElementsByType(tag, 9, [], cells.ravel())
            gmsh.model.mesh.reclassifyNodes()
            gmsh.write(str(output))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    try:
        error = comm.bcast(error, root=0)
        if error:
            raise RuntimeError(error)
        return model_to_mesh(gmsh.model, comm, 0, gdim=3)
    finally:
        if initialized:
            gmsh.finalize()


def stored_solid_mesh(path, comm):
    from dolfinx.io.gmsh import read_from_msh

    return read_from_msh(path, comm, rank=0, gdim=3)


def run(case, output, comm, mesh_file=None):
    start = perf_counter()
    if comm.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    info = stored_solid_mesh(mesh_file, comm) if mesh_file else solid_mesh(comm, case, output / "mesh.msh")
    domain, tags = info.mesh, info.facet_tags
    V = fem.functionspace(domain, ("Lagrange", 2, (3,)))
    u = fem.Function(V, name="displacement")
    trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
    E, nu = case["E"], case["nu"]
    shear = E / (2 * (1 + nu))
    lame = E * nu / ((1 + nu) * (1 - 2 * nu))
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 4})
    ds = ufl.Measure("ds", domain=domain, subdomain_data=tags, metadata={"quadrature_degree": 4})
    eps = lambda v: ufl.sym(ufl.grad(v))
    bilinear = (2 * shear * ufl.inner(eps(trial), eps(test)) + lame * ufl.div(trial) * ufl.div(test)) * dx
    pressure = case["hoop_stress"] * case["thickness"] / case["radius"]
    traction = -pressure * ufl.FacetNormal(domain)
    axial = pressure * case["radius"] / (2 * case["thickness"])
    work = ufl.dot(traction, test) * ds(4) + axial * test[2] * ds(3)
    bcs = []
    for component, label in ((1, 1), (2, 2)):
        space = V.sub(component)
        dofs = fem.locate_dofs_topological(space, 2, tags.find(label))
        bcs.append(fem.dirichletbc(default_scalar_type(0), dofs, space))
    point = np.array((-case["radius"] - case["thickness"] / 2, 0, 0))
    domain.topology.create_connectivity(0, domain.topology.dim)
    vertices = mesh.locate_entities(domain, 0, lambda x: np.linalg.norm(x.T - point, axis=1) <= 1e-9)
    space = V.sub(0)
    dofs = fem.locate_dofs_topological(space, 0, vertices)
    bcs.append(fem.dirichletbc(default_scalar_type(0), dofs, space))
    if comm.rank == 0:
        write_json(output / "params.json", run_parameters(comm, {
            **case, "cells": domain.topology.index_map(3).size_global,
            "dofs": V.dofmap.index_map.size_global * V.dofmap.index_map_bs}))
    problem = fp.LinearProblem(
        bilinear, work, u=u, bcs=bcs, petsc_options_prefix="tube_",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
                       "ksp_error_if_not_converged": True},
    )
    problem.solve()
    energy = 0.5 * assemble_scalar(fem.form(ufl.action(ufl.action(bilinear, u), u)), comm)
    load_work = assemble_scalar(fem.form(ufl.action(work, u)), comm)
    with XDMFFile(comm, output / "fields_00000001.xdmf", "w") as file:
        file.write_mesh(domain)
        file.write_function(u, pressure)
    if comm.rank == 0:
        metrics = {"pressure": pressure, "elastic_energy": energy, "potential": energy - load_work}
        write_rows(output / "history.csv", [metrics])
        write_json(output / "potential.json", metrics)
        write_json(output / "status.json", {
            "status": "completed", "step": 1, "load": pressure,
            "reason": "Linear solution", "wall_time_seconds": perf_counter() - start,
        })
