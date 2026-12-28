"""Mid-surfaces on the parameter plane of the finite-element mesh, Eq. (1)."""

from dataclasses import dataclass

from dolfinx import fem
from mpi4py import MPI
import numpy as np
import ufl


@dataclass(frozen=True)
class Chart:
    """Position r0, base vectors A, normal N, and the orthonormal frame (T1, T2) that carries the tilts.

    The fibre angle is measured from e1 = T1 towards e2 = T2. `radial` is the outward direction of the surface.
    """

    r0: ufl.core.expr.Expr
    A: tuple
    N: ufl.core.expr.Expr
    T1: ufl.core.expr.Expr
    T2: ufl.core.expr.Expr
    e1: ufl.core.expr.Expr
    e2: ufl.core.expr.Expr
    radial: ufl.core.expr.Expr


def chart(domain, name, radius=None):
    """`plate`; `cyl_x`, `cyl_y`, `cyl_z`: cylinders along x, y and z; `sphere`: polar angle and azimuth, times the radius."""
    xi, eta = ufl.SpatialCoordinate(domain)
    if name == "plate":
        r0 = ufl.as_vector((xi, eta, 0))
        radial = ufl.as_vector((0, 0, 1))
    else:
        if radius is None or radius <= 0:
            raise ValueError("A curved chart requires a positive radius")
        s, c = ufl.sin(xi / radius), ufl.cos(xi / radius)
        if name == "cyl_y":
            r0 = ufl.as_vector((radius * s, eta, radius * (c - 1)))
            radial = ufl.as_vector((s, 0, c))
        elif name == "cyl_z":
            r0 = ufl.as_vector((radius * c, radius * s, eta))
            radial = ufl.as_vector((c, s, 0))
        elif name == "cyl_x":
            r0 = ufl.as_vector((eta, -radius * s, radius * c))
            radial = ufl.as_vector((0, -s, c))
        elif name == "sphere":
            radial = ufl.as_vector((s * ufl.cos(eta / radius), s * ufl.sin(eta / radius), c))
            r0 = radius * radial
        else:
            raise ValueError(f"Unknown chart {name!r}")

    A = (r0.dx(0), r0.dx(1))
    N = unit(ufl.cross(*A))
    T1 = unit(A[0])
    T2 = ufl.cross(N, T1)
    return Chart(r0, A, N, T1, T2, T1, T2, radial)


def unit(vector):
    return vector / ufl.sqrt(ufl.dot(vector, vector))


def assert_outward(domain, surface):
    """Compare the normal with the outward direction at the mesh vertices."""
    space = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    error = fem.Function(space)
    expression = fem.Expression(surface.N - surface.radial, space.element.interpolation_points)
    error.interpolate(expression)
    owned = space.dofmap.index_map.size_local
    values = error.x.array.reshape(-1, 3)[:owned]
    local_error = np.max(np.linalg.norm(values, axis=1), initial=0)
    maximum = domain.comm.allreduce(local_error, op=MPI.MAX)
    assert maximum <= 1e-14, f"The normal differs from the outward direction by {maximum:.6g}"
