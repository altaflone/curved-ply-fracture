"""Crack energy and interpolation of the crack fields through the thickness (Sections 3.3 and 4.2)."""

import math

import numpy as np
import ufl


def density(phi, upper, lower, inverse_metric, thickness, ell):
    """gamma_X of Eq. (24) in a sub-layer of the given thickness between two levels of the field."""
    gradient = ufl.grad(phi)
    slope_normal = (upper - lower) / thickness
    return (
        2 * phi - phi**2
        + ell**2 * (ufl.dot(gradient, inverse_metric * gradient) + slope_normal**2)
    ) / (math.pi * ell)


def level_groups(values, layers):
    """Split the nodal levels into those of the fields f, n and s."""
    start = 0
    for count in layers:
        yield values[start:start + count + 1]
        start += count + 1


def station_levels(levels, coordinate):
    """Interpolate at a coordinate between 0 (bottom surface) and 1 (top surface)."""
    count = len(levels) - 1
    if count == 0:
        return levels[0], 0, 0.
    position = coordinate * count
    index = min(int(position), count - 1)
    fraction = position - index
    lower, upper = levels[index:index + 2]
    return (1 - fraction) * lower + fraction * upper, index, fraction


def quadrature(thickness, stations, segments=1):
    """Gauss points in each thickness segment: zeta, weight and coordinate between 0 and 1."""
    points, weights = np.polynomial.legendre.leggauss(stations)
    for segment in range(segments):
        for point, weight in zip(points, weights):
            position = (segment + (float(point) + 1) / 2) / segments
            yield (position - 0.5) * thickness, float(weight) * thickness / (2 * segments), position


def thickness_mean(levels):
    """Mean over the thickness of a field that is linear between its levels."""
    if len(levels) == 1:
        return levels[0]
    return ((levels[0] + levels[-1]) / 2 + sum(levels[1:-1])) / (len(levels) - 1)
