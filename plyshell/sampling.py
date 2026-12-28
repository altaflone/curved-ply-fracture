"""Onset functions, stresses and line integrals at quadrature points."""

import basix
from dolfinx import fem, geometry
from mpi4py import MPI
import numpy as np
import ufl

from .constitutive import crack_plane_stress, degradations, engineering_strain, onset_functionals
from .crack_energy import level_groups, quadrature, station_levels
from .kinematics import director, midsurface_bases, station
from .probes import line_segments


def onset_max(fields, surface, elastic, material, thickness, angle, degree, stations,
              *, shifter=True, strength_factor=1, fibre_law=None):
    """Largest left-hand side of Eq. (22) over all fields and quadrature points."""
    mesh = fields.motion.function_space.mesh
    u, theta = ufl.split(fields.motion)
    bases = midsurface_bases(surface, u)
    d = director(surface, theta)
    outputs = []
    for zeta, _, _ in quadrature(thickness, stations, fields.sections):
        strain = station(surface, bases, d, zeta, angle, shifter=shifter).strain
        onset = (onset_functionals(elastic, strain, material.thresholds) if fibre_law is None else
                 fibre_law.onset(elastic, strain, material.thresholds))
        outputs.extend(f / strength_factor**2 for f in onset)
    points, _ = basix.make_quadrature(mesh.basix_cell(), 2 * degree)
    expr = fem.Expression(ufl.as_vector(outputs), points)
    cells = np.arange(mesh.topology.index_map(2).size_local, dtype=np.int32)
    return mesh.comm.allreduce(np.max(expr.eval(mesh, cells), initial=0), op=MPI.MAX)


def station_stress(fields, surface, elastic, material, thickness, angle, zeta, *, strength_factor=1, fibre_law=None):
    return station_response(fields, surface, elastic, material, thickness, angle, zeta,
                            strength_factor=strength_factor, fibre_law=fibre_law)[1]


def station_response(fields, surface, elastic, material, thickness, angle, zeta, *, strength_factor=1, fibre_law=None,
                     with_weights=False):
    u, theta = ufl.split(fields.motion)
    section = station(surface, midsurface_bases(surface, u), director(surface, theta), zeta, angle)
    levels = level_groups(ufl.split(fields.damage), fields.layers)
    position = zeta / thickness + 0.5
    values = [station_levels(group, position)[0] for group in levels]
    coefficients = tuple(a1 / strength_factor**2 for a1 in material.a1)
    weights = degradations(*values, coefficients)
    stress = (crack_plane_stress(elastic, engineering_strain(section.strain), weights) if fibre_law is None else
              fibre_law.stress(elastic, section.strain, weights))
    if with_weights:
        return section.strain, stress, weights
    return section.strain, stress


class FibreStrainMaximum:
    """Strain of the undamaged fibre at the largest tensile fibre stress of all quadrature points."""

    def __init__(self, fields, surface, elastic, material, thickness, angle, degree, stations, fibre_law,
                 *, strength_factor=1):
        self.mesh = fields.motion.function_space.mesh
        self.law = fibre_law
        stresses = []
        for zeta, _, _ in quadrature(thickness, stations, fields.sections):
            stress = station_stress(fields, surface, elastic, material, thickness, angle, zeta,
                                    strength_factor=strength_factor, fibre_law=fibre_law)
            stresses.append(stress[0])
        points, _ = basix.make_quadrature(self.mesh.basix_cell(), 2 * degree)
        self.expression = fem.Expression(ufl.as_vector(stresses), points)
        self.cells = np.arange(self.mesh.topology.index_map(2).size_local, dtype=np.int32)

    def evaluate(self):
        local_max = np.max(self.expression.eval(self.mesh, self.cells), initial=0.)
        return self.law.strain_at_stress(self.mesh.comm.allreduce(local_max, op=MPI.MAX))


class LineIntegral:
    """Integrate a scalar expression on each affine cell crossed by a line."""

    def __init__(self, expression, mesh, start, end):
        self.mesh = mesh
        self.expression = expression
        self.length = np.linalg.norm(np.subtract(end, start))
        cells, params, selected = line_segments(mesh, start, end)
        self.groups = {}
        self.rules = {}
        for lo, hi, index in selected:
            point, endpoint = params[index]
            endpoints = point + np.array([lo, hi])[:, None] * (endpoint - point)
            # A mesh-aligned line repeats the reference edge of its incident cells.
            vertices = np.rint(endpoints)
            close = np.abs(endpoints - vertices) <= 64 * np.finfo(float).eps
            edge = tuple(np.where(close, vertices, endpoints).ravel())
            self.groups.setdefault(edge, []).append((cells[index], self.length * (hi - lo) / 2))
        self.edges = sorted({edge for group in mesh.comm.allgather(tuple(self.groups)) for edge in group})

    def with_order(self, order):
        if order not in self.rules:
            points, weights = np.polynomial.legendre.leggauss(order)
            rules = []
            for edge in self.edges:
                left, right = np.array(edge).reshape(2, 2)
                positions = left + (1 + points[:, None]) * (right - left) / 2
                # Construction of a dolfinx expression is collective, including on ranks
                # which own no cells of this reference segment type.
                expression = fem.Expression(self.expression, positions, comm=self.mesh.comm)
                local = self.groups.get(edge)
                if local:
                    cells, factors = zip(*local)
                    rules.append((expression, np.array(cells, dtype=np.int32), np.array(factors)[:, None] * weights))
            self.rules[order] = rules
        local = sum(np.sum(weights * expression.eval(self.mesh, cells))
                    for expression, cells, weights in self.rules[order])
        return float(self.mesh.comm.allreduce(local, op=MPI.SUM))

    # A strip with another fibre law raises the order to 128 and, short of round-off, accepts a last change up to `accept`.
    orders = (8, 16, 32, 64)
    accept = None
    last_change = None

    def evaluate(self):
        # The degraded stress is a rational function of the crack field, so the order is raised to round-off.
        previous = self.with_order(4)
        for order in self.orders:
            value = self.with_order(order)
            self.last_change = abs(value - previous)
            if self.last_change <= 128 * np.finfo(float).eps * max(1., self.length, abs(value)):
                return value
            previous = value
        if self.accept is not None and self.last_change <= self.accept:
            return value
        raise RuntimeError("The integral of the cohesive opening did not converge to round-off"
                           + (f": last change {self.last_change:.3e} above {self.accept:.3e}" if self.accept else ""))


class PointExpression:
    """Evaluate a UFL expression at a fixed point on its owning cell."""

    def __init__(self, expression, mesh, point):
        self.mesh = mesh
        coords = np.array([(*point, 0.0)])
        tree = geometry.bb_tree(mesh, mesh.topology.dim, padding=1e-10)
        hits = geometry.compute_colliding_cells(mesh, geometry.compute_collisions_points(tree, coords), coords)
        cells = hits.links(0)
        owned = cells[cells < mesh.topology.index_map(2).size_local]
        self.owner = mesh.comm.allreduce(mesh.comm.rank if len(owned) else mesh.comm.size, op=MPI.MIN)
        if self.owner == mesh.comm.size:
            raise ValueError(f"Evaluation point {point} is outside the parameter mesh")
        self.cell = owned[:1] if mesh.comm.rank == self.owner else None
        reference = None
        if self.cell is not None:
            vertices = mesh.geometry.x[mesh.geometry.dofmap[self.cell[0], :3], :2]
            reference = np.linalg.solve((vertices[1:] - vertices[0]).T, coords[0, :2] - vertices[0])[None, :]
        reference = mesh.comm.bcast(reference, root=self.owner)
        self.expression = fem.Expression(expression, reference)

    def evaluate(self):
        value = None if self.cell is None else self.expression.eval(self.mesh, self.cell).reshape(-1)
        return self.mesh.comm.bcast(value, root=self.owner)
