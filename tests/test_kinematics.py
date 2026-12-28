"""Kinematics (Section 2) and crack energy (Section 3.3) on small meshes."""

import numpy as np
import pytest
from dolfinx import fem, mesh
from dolfinx.fem import petsc as fp
from mpi4py import MPI
from scipy.spatial.transform import Rotation
import ufl

from plyshell.charts import assert_outward, chart
from plyshell.forms import build, field_spaces, measure
from plyshell.crack_energy import density, quadrature, station_levels
from plyshell.material import Ply
from plyshell.postprocess import resultants
from plyshell.motion import assemble_scalar
from plyshell.loads import reverse_add


def square(length=1, n=2):
    return mesh.create_rectangle(
        MPI.COMM_WORLD, np.array([[0, 0], [length, length]], dtype=float), (n, n),
    )


def energy(form, domain):
    return assemble_scalar(fem.form(form), domain.comm)


def test_rigid_rotations():
    domain = square(10)
    fields = field_spaces(domain, fracture_active=False)
    surface = chart(domain, "plate")
    forms = build(fields, surface, Ply.isotropic(70000, 0.3).elasticity(), 0.1)
    elastic = fem.form(forms.elastic_energy)
    fields.motion.sub(0).interpolate(lambda x: np.array([1e-3 * x[0], 0 * x[0], 0 * x[0]]))
    fields.motion.x.scatter_forward()
    reference = assemble_scalar(elastic, domain.comm)
    normal = np.array([0, 0, 1])
    for angle in (0.1, 1.0, 2.0, 3.0):
        Q = Rotation.from_rotvec(angle * np.ones(3) / np.sqrt(3)).as_matrix()
        director = Q @ normal
        t = np.arccos(normal @ director)
        theta = t * (director - np.cos(t) * normal) / np.sin(t)
        fields.motion.sub(0).interpolate(lambda x: (Q - np.eye(3)) @ x)
        fields.motion.sub(1).interpolate(lambda x: np.tile(theta[:2, None], (1, x.shape[1])))
        fields.motion.x.scatter_forward()
        ratio = assemble_scalar(elastic, domain.comm) / reference
        print(f"rigid rotation {angle:g} rad relative energy: {ratio:.12g} (limit 1e-12)")
        assert abs(ratio) <= 1e-12


def test_distorted_membrane_patch():
    domain = square(1, 3)
    x, y = domain.geometry.x[:, :2].T.copy()
    domain.geometry.x[:, :2] += 0.05 * (
        np.sin(np.pi * x) * np.sin(np.pi * y) * np.column_stack((np.sin(7 * y), np.cos(7 * x))).T
    ).T
    fields = field_spaces(domain, fracture_active=False)
    extension, h = 1e-3, 0.1
    fields.motion.sub(0).interpolate(lambda x: np.array([extension * x[0], 0 * x[0], 0 * x[0]]))
    fields.motion.x.scatter_forward()
    surface = chart(domain, "plate")
    E, nu = 70000, 0.3
    elastic = Ply.isotropic(E, nu).elasticity()
    N, _ = resultants(fields, surface, elastic, h)
    strain = ((1 + extension)**2 - 1) / 2
    expected = h * E / (1 - nu**2) * strain * ufl.as_matrix(((1, 0), (0, nu)))
    dx = measure(domain, "dx", 2)
    error = np.sqrt(energy(ufl.inner(N - expected, N - expected) * dx, domain)
                    / energy(ufl.inner(expected, expected) * dx, domain))
    print(f"relative membrane stress error: {error:.12g} (limit 1e-10)")
    assert error <= 1e-10


@pytest.mark.parametrize("layers, finest", [(1, 1), (1, 4), (2, 4), (4, 4)])
def test_crack_density(layers, finest):
    domain = square(n=4)
    V = fem.functionspace(domain, ("Lagrange", 1))
    levels = [fem.Function(V) for _ in range(layers + 1)]
    for seed, field in enumerate(levels, 62):
        rng = np.random.default_rng(seed + domain.comm.rank)
        field.x.array[:V.dofmap.index_map.size_local] = rng.uniform(0, 1, V.dofmap.index_map.size_local)
        field.x.scatter_forward()
    h, ell = 1, 0.4
    local_h = h / layers
    dx = measure(domain, "dx", 2)
    closed = 0
    for lower, upper in zip(levels[:-1], levels[1:]):
        midpoint, delta = (upper + lower) / 2, upper - lower
        closed += (
            local_h * (2 * midpoint - midpoint**2 - delta**2 / 12)
            + ell**2 * local_h * (ufl.inner(ufl.grad(midpoint), ufl.grad(midpoint))
                                + ufl.inner(ufl.grad(delta), ufl.grad(delta)) / 12)
            + ell**2 * delta**2 / local_h
        ) / (np.pi * ell)
    total = 0
    for _, weight, position in quadrature(h, 5, finest):
        phi, index, _ = station_levels(levels, position)
        lower, upper = levels[index:index + 2]
        total += weight * density(phi, upper, lower, ufl.Identity(2), local_h, ell)
    expected = energy(closed * dx, domain)
    error = abs(energy(total * dx, domain) - expected) / abs(expected)
    print(f"relative thickness-integrated crack energy error: {error:.12g} (limit 1e-12)")
    assert error <= 1e-12


@pytest.mark.parametrize("name", ["cyl_y", "cyl_z", "cyl_x", "sphere"])
def test_outward_normal(name):
    domain = mesh.create_rectangle(
        MPI.COMM_WORLD, np.array([[0.25, 0.25], [1.25, 1.25]]), (2, 2),
    )
    surface = chart(domain, name, 1)
    rng = np.random.default_rng(64)
    coordinates = rng.uniform(0.25, 1.25, (1000, 2))
    evaluated = [ufl.algorithms.expand_derivatives(surface.N[i] - surface.radial[i]) for i in range(3)]
    errors = np.array([[component(tuple(point)) for component in evaluated] for point in coordinates])
    error = np.max(np.linalg.norm(errors, axis=1))
    print(f"{name} maximum radial vector error: {error:.12g} (limit 1e-14)")
    assert error <= 1e-14
    assert_outward(domain, surface)


def test_zero_tilt_residual_and_tangent():
    domain = square()
    fields = field_spaces(domain, fracture_active=False)
    surface = chart(domain, "plate")
    elastic = Ply.isotropic(70000, 0.3).elasticity()
    forms = build(fields, surface, elastic, 0.1)
    # Second variation of the energy for small rotations, assembled on its own.
    u, theta = ufl.split(fields.motion)
    gradient = ufl.grad(u)
    small_tilt = ufl.as_vector((theta[0], theta[1], 0))
    stretch = ufl.sym(ufl.as_tensor([[gradient[i, j] for j in range(2)] for i in range(2)]))
    curvature = ufl.sym(ufl.as_tensor([[small_tilt[i].dx(j) for j in range(2)] for i in range(2)]))
    transverse = ufl.as_vector((u[2].dx(0) + theta[0], u[2].dx(1) + theta[1]))
    h, E, nu = 0.1, 70000, 0.3
    shear = E / (2 * (1 + nu))
    coupling = E * nu / (1 - nu**2)
    linear = (
        h * (shear * ufl.inner(stretch, stretch) + coupling / 2 * ufl.tr(stretch)**2)
        + h**3 / 12 * (shear * ufl.inner(curvature, curvature)
                       + coupling / 2 * ufl.tr(curvature)**2)
        + h * shear / 2 * ufl.dot(transverse, transverse)
    ) * measure(domain, "dx", 2)
    r_linear = ufl.derivative(linear, fields.motion)
    k_linear = ufl.derivative(r_linear, fields.motion)
    exact = fp.assemble_matrix(fem.form(forms.motion_jacobian))
    reference = fp.assemble_matrix(fem.form(k_linear))
    exact.assemble()
    reference.assemble()
    residual = fp.assemble_vector(fem.form(forms.motion_residual))
    reverse_add(residual)
    residual_norm = residual.norm()
    exact.axpy(-1, reference)
    relative = exact.norm() / reference.norm()
    print(f"zero-tilt residual norm {residual_norm:.12g}, relative tangent error {relative:.12g}")
    assert residual_norm <= 1e-12
    assert relative <= 1e-12
    for obj in (residual, exact, reference):
        obj.destroy()
