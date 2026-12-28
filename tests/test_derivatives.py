"""Taylor tests of the potential, its first derivatives and the coupled second derivatives (Section 4.1)."""

from dolfinx import fem, mesh
from dolfinx.fem import petsc as fp
from mpi4py import MPI
import numpy as np
import pytest
import ufl

from plyshell.charts import chart
from plyshell.forms import build, field_spaces
from plyshell.loads import reverse_add
from plyshell.material import im7_8552
from plyshell.motion import assemble_scalar


def residual_array(form):
    vector = fp.assemble_vector(form)
    reverse_add(vector)
    try:
        return vector.array_r.copy()
    finally:
        vector.destroy()


def rates(errors):
    return np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))


@pytest.mark.parametrize("name", ["plate", "cyl_y", "cyl_z", "cyl_x", "sphere"])
def test_coupled_derivatives(name):
    comm = MPI.COMM_WORLD
    domain = mesh.create_rectangle(comm, np.array([[1.0, 1.0], [2.0, 2.0]]), (2, 2))
    surface = chart(domain, name, 5)
    ply = im7_8552()
    layers = ply.fracture().layers(0.5)
    fields = field_spaces(domain, layers=layers)
    direction = field_spaces(domain, layers=layers)
    forms = build(
        fields, surface, ply.elasticity(), 0.5,
        fracture_material=ply.fracture(), angle=0.31, pressure=0.8,
    )
    rng = np.random.default_rng(65 + comm.rank)
    displacement = fields.motion.sub(0)
    displacement.interpolate(fem.Expression(
        0.03 * surface.r0, displacement.function_space.element.interpolation_points,
    ))
    fields.motion.sub(1).interpolate(lambda x: np.array([0.03 + 0.01 * x[0], 0.01 * x[1]]))
    fields.motion.x.array[:] += rng.uniform(-0.001, 0.001, fields.motion.x.array.size)
    fields.damage.x.array[:] = rng.uniform(0.2, 0.3, fields.damage.x.array.size)
    direction.motion.x.array[:] = rng.uniform(-0.01, 0.01, direction.motion.x.array.size)
    direction.damage.x.array[:] = rng.uniform(-0.06, 0.06, direction.damage.x.array.size)
    for field in (fields.motion, fields.damage, direction.motion, direction.damage):
        field.x.scatter_forward()

    potential = fem.form(forms.potential)
    energy_derivative = fem.form(
        ufl.derivative(forms.potential, fields.motion, direction.motion)
        + ufl.derivative(forms.potential, fields.damage, direction.damage)
    )
    motion_residual = fem.form(forms.motion_residual)
    damage_residual = fem.form(forms.damage_gradient)
    motion_derivative = fem.form(
        ufl.action(forms.motion_jacobian, direction.motion)
        + ufl.derivative(forms.motion_residual, fields.damage, direction.damage)
    )
    damage_derivative = fem.form(
        ufl.action(forms.damage_hessian, direction.damage)
        + ufl.derivative(forms.damage_gradient, fields.motion, direction.motion)
    )
    base_motion = fields.motion.x.array.copy()
    base_damage = fields.damage.x.array.copy()
    e0 = assemble_scalar(potential, comm)
    de = assemble_scalar(energy_derivative, comm)
    ru0, dru = residual_array(motion_residual), residual_array(motion_derivative)
    rd0, drd = residual_array(damage_residual), residual_array(damage_derivative)
    errors = {"energy": [], "displacement residual (with pressure)": [], "damage residual": []}
    for eps in (2**-8, 2**-9, 2**-10, 2**-11):
        fields.motion.x.array[:] = base_motion + eps * direction.motion.x.array
        fields.damage.x.array[:] = base_damage + eps * direction.damage.x.array
        errors["energy"].append(abs(assemble_scalar(potential, comm) - e0 - eps * de))
        for key, form, base, derivative in (
            ("displacement residual (with pressure)", motion_residual, ru0, dru),
            ("damage residual", damage_residual, rd0, drd),
        ):
            remainder = residual_array(form) - base - eps * derivative
            norm = np.sqrt(comm.allreduce(np.dot(remainder, remainder), op=MPI.SUM))
            errors[key].append(norm)
    for key, values in errors.items():
        observed = rates(values)
        print(f"{name} {key}: {observed} (required 2.00 ± 0.05)")
        assert np.max(np.abs(observed - 2)) <= 0.05
