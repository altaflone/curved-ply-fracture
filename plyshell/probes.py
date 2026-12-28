"""Linear displacement measurements, among them the opening c(q) of Eq. (30)."""

import numpy as np

from .loads import PointLoad, reverse_add


def point_vector(motion, point, weights):
    probe = PointLoad.at_vertex(motion, point, weights)
    vector = motion.x.petsc_vec.duplicate()
    vector.set(0)
    for index, value in zip(probe.dofs, weights):
        if index is not None:
            vector.array[index] += value
    return vector


def line_segments(domain, start, end):
    """Owned cells on a line, the end points in their reference cells and the interval of each cell."""
    start, end = np.asarray(start), np.asarray(end)
    comm = domain.comm
    owned = domain.topology.index_map(2).size_local
    points = domain.geometry.x[domain.geometry.dofmap[:owned, :3], :2]
    minimum, maximum = np.minimum(start, end), np.maximum(start, end)
    margin = 1e-10
    candidate = (points.max(axis=1) >= minimum - margin).all(axis=1)
    candidate &= (points.min(axis=1) <= maximum + margin).all(axis=1)
    cells = np.flatnonzero(candidate)
    vertices = points[cells]
    map_jacobian = (vertices[:, 1:] - vertices[:, :1]).transpose(0, 2, 1)
    inverse = np.linalg.inv(map_jacobian)
    params = np.einsum("cij,cpj->cpi", inverse, np.array((start, end)) - vertices[:, :1])
    barycentric = np.concatenate((1 - params.sum(axis=2, keepdims=True), params), axis=2)
    local_intervals = []
    for index, (a, b) in enumerate(barycentric):
        lower, upper = 0.0, 1.0
        for value, slope in zip(a, b - a):
            if abs(slope) <= 1e-12:
                if value < -1e-10:
                    upper = -1.0
            elif slope > 0:
                lower = max(lower, -value / slope)
            else:
                upper = min(upper, -value / slope)
        if upper - lower > 1e-10:
            local_intervals.append((lower, upper, comm.rank, index))

    all_intervals = sorted(item for group in comm.allgather(local_intervals) for item in group)
    selected = []
    total = 0.0
    previous = None
    for lower, upper, rank, i in all_intervals:
        if previous is not None and abs(lower - previous[0]) <= 1e-10 and abs(upper - previous[1]) <= 1e-10:
            continue
        if rank == comm.rank:
            selected.append((lower, upper, i))
        total += upper - lower
        previous = (lower, upper)
    assert abs(total - 1) <= 1e-8, f"Opening line {start}–{end} is covered by the mesh to {total:.12g}"
    return cells, params, selected


def line_vector(motion, start, end, weights, degree, *, tilt=()):
    """Vector whose product with the nodal values gives the mean of weights·u + tilt·theta over a line."""
    cells, params, selected = line_segments(motion.function_space.mesh, start, end)
    xq, wq = np.polynomial.legendre.leggauss((degree + 2) // 2)
    components = [(motion.function_space.sub(field).sub(i).collapse(), scale)
                  for field, coefficients in enumerate((weights, tilt))
                  for i, scale in enumerate(coefficients) if scale]
    vector = motion.x.petsc_vec.duplicate()
    with vector.localForm() as local:
        local.set(0)
        for lower, upper, index in selected:
            cell = cells[index]
            factor = (upper - lower) / 2
            position = (upper + lower) / 2 + factor * xq
            xy = params[index, :1] + position[:, None] * (params[index, 1] - params[index, 0])
            for (space, parent), scale in components:
                basis = space.element.basix_element.tabulate(0, xy)[0, :, :, 0]
                dofs = parent[space.dofmap.cell_dofs(cell)]
                local.array[dofs] += scale * factor * (wq @ basis)
    reverse_add(vector)
    return vector


def opening_vector(motion, degree, positive, negative, direction, *, tilt=()):
    """Mean relative displacement of two lines in the given direction."""
    upper = line_vector(motion, *positive, direction, degree, tilt=tilt)
    lower = line_vector(motion, *negative, direction, degree, tilt=tilt)
    upper.axpy(-1, lower)
    lower.destroy()
    return upper
