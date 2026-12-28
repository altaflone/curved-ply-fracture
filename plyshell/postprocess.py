"""Resultants, means of the crack fields and direction of a crack."""

from dolfinx import fem
from mpi4py import MPI
import numpy as np
import ufl

from .constitutive import degradations, strain_energy
from .forms import measure
from .crack_energy import level_groups, quadrature, station_levels, thickness_mean
from .kinematics import director, midsurface_bases, station


def damage_statistics(damage):
    """Largest nodal value and number of nodes above 0.5 for each level."""
    space = damage.function_space
    comm = space.mesh.comm
    owned = space.dofmap.index_map.size_local
    values = damage.x.array.reshape(-1, space.dofmap.index_map_bs)[:owned]
    maxima = np.max(values, axis=0, initial=0.0)
    counts = np.count_nonzero(values > 0.5, axis=0)
    max_global, count_global = np.empty_like(maxima), np.empty_like(counts)
    comm.Allreduce(maxima, max_global, op=MPI.MAX)
    comm.Allreduce(counts, count_global, op=MPI.SUM)
    return max_global, count_global


def face_asymmetry(fields, surface, degree, region=1):
    """For each field: integral over the surface of the thickness mean, and of the difference of the faces relative to it."""
    domain = fields.damage.function_space.mesh
    dx = measure(domain, "dx", degree)
    area = reference_area(surface) * region
    results = []
    for levels in level_groups(ufl.split(fields.damage), fields.layers):
        mean = domain.comm.allreduce(fem.assemble_scalar(fem.form(thickness_mean(levels) * area * dx)),
                                     op=MPI.SUM)
        difference = domain.comm.allreduce(fem.assemble_scalar(fem.form((levels[-1] - levels[0]) * area * dx)),
                                           op=MPI.SUM)
        results.append((mean, difference / mean if mean else None))
    return tuple(results)


def crack_points(fields, tip, inner_radius=1, outer_radius=6, *, mechanism=1):
    """Nodes with a thickness mean above 0.5 in a ring around a notch tip."""
    damage = fields.damage
    space = damage.function_space
    owned = space.dofmap.index_map.size_local
    xy = space.tabulate_dof_coordinates()[:owned, :2]
    values = damage.x.array.reshape(-1, space.dofmap.index_map_bs)[:owned].T
    levels = tuple(level_groups(values, fields.layers))[mechanism]
    damage_values = thickness_mean(levels)
    distances = np.linalg.norm(xy - tip, axis=1)
    selection = (damage_values > 0.5) & (distances >= inner_radius) & (distances <= outer_radius)
    return np.concatenate(space.mesh.comm.allgather(xy[selection]))


def principal_angle(points):
    """Direction of the longest axis of a point set, in degrees between 0 and 180."""
    if len(points) < 30:
        return None
    centred = points - points.mean(axis=0)
    _, vectors = np.linalg.eigh(centred.T @ centred)
    direction = vectors[:, -1]
    return float(np.degrees(np.arctan2(direction[1], direction[0])) % 180)


def reference_area(surface):
    cross = ufl.cross(*surface.A)
    return ufl.sqrt(ufl.dot(cross, cross))


def resultants(fields, surface, elastic, thickness, angle=0, *, stations=5,
               fracture_material=None, shifter=True):
    """Membrane forces N and moments M as contravariant components on the reference surface."""
    displacement, theta = ufl.split(fields.motion)
    current = midsurface_bases(surface, displacement)
    d = director(surface, theta)
    N, M = 0, 0
    if fields.damage is not None:
        groups = tuple(level_groups(ufl.split(fields.damage), fields.layers))

    fibre = ufl.cos(angle) * surface.e1 + ufl.sin(angle) * surface.e2
    transverse = ufl.cross(surface.N, fibre)
    for zeta, weight, position in quadrature(thickness, stations, fields.sections):
        section = station(surface, current, d, zeta, angle, shifter=shifter)
        channel_weights = None
        if fracture_material is not None:
            values = [station_levels(levels, position)[0] for levels in groups]
            channel_weights = degradations(*values, fracture_material.a1)
        strain = ufl.variable(ufl.as_vector(section.strain))
        energy = strain_energy(elastic, tuple(strain), channel_weights)
        stress = ufl.diff(energy, strain)
        reciprocal = tuple(
            sum(section.inverse_metric[i, j] * section.G[j] for j in range(2))
            for i in range(2)
        )
        m = ufl.as_vector([ufl.dot(base, fibre) for base in reciprocal])
        t = ufl.as_vector([ufl.dot(base, transverse) for base in reciprocal])
        tensor = (
            stress[0] * ufl.outer(m, m) + stress[1] * ufl.outer(t, t)
            + 0.5 * stress[2] * (ufl.outer(m, t) + ufl.outer(t, m))
        )
        factor = weight * section.volume_factor
        N += factor * tensor
        M += factor * zeta * tensor
    return N, M


def bending_ratio(N, M, surface, thickness):
    """Bending stress over membrane stress, 6 |M| / (h |N|)."""
    g0 = ufl.as_matrix([[ufl.dot(a, b) for b in surface.A] for a in surface.A])
    norm_n = ufl.sqrt(ufl.inner(N, g0 * N * g0))
    norm_m = ufl.sqrt(ufl.inner(M, g0 * M * g0))
    return ufl.conditional(ufl.gt(norm_n, 0), 6 * norm_m / (thickness * norm_n), 0)
