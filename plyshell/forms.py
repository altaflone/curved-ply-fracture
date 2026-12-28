"""Finite-element spaces and the weak forms that follow from the energy (Sections 4.1 and 4.2)."""

from dataclasses import dataclass

import basix.ufl
from dolfinx import fem
import numpy as np
import ufl

from . import crack_energy, fibre_laws
from .charts import assert_outward
from .constitutive import degradations, strain_energy
from .kinematics import director, midsurface_bases, station


@dataclass(frozen=True)
class Fields:
    """`motion`: displacement (3) and tilts (2). `damage`: all levels of phi_f, phi_n and phi_s, bottom to top."""

    motion: fem.Function
    damage: fem.Function | None
    layers: tuple[int, ...]
    segments: int | None = None

    @property
    def sections(self):
        """Thickness segments of the quadrature."""
        return self.segments or max(self.layers, default=1)

    @property
    def dofs(self):
        """Number of unknowns."""
        return sum(f.function_space.dofmap.index_map.size_global * f.function_space.dofmap.index_map_bs
                   for f in (self.motion, self.damage) if f is not None)


@dataclass(frozen=True)
class ShellForms:
    potential: ufl.Form
    motion_residual: ufl.Form
    motion_jacobian: ufl.Form
    damage_gradient: ufl.Form | None
    damage_hessian: ufl.Form | None
    elastic_energy: ufl.Form
    crack_by_level: tuple
    internal_residual: ufl.Form


def field_spaces(domain, degree=2, *, fracture_active=True, layers=(1, 1, 1), segments=None):
    cell = domain.basix_cell()
    motion_element = basix.ufl.mixed_element([
        basix.ufl.element("Lagrange", cell, degree, shape=(3,)),
        basix.ufl.element("Lagrange", cell, degree, shape=(2,)),
    ])
    motion = fem.Function(fem.functionspace(domain, motion_element), name="kinematics")
    damage = None
    if fracture_active:
        damage_element = basix.ufl.element("Lagrange", cell, 1, shape=(sum(count + 1 for count in layers),))
        damage = fem.Function(fem.functionspace(domain, damage_element), name="crack_fields")
    return Fields(motion, damage, tuple(layers) if fracture_active else (), segments)


def measure(domain, kind, degree, **kwargs):
    return ufl.Measure(kind, domain=domain, metadata={"quadrature_degree": 2 * degree}, **kwargs)


def build(fields, surface, elastic, thickness, *, degree=2, angle=0.0,
          fracture_material=None, stations=5, dead_work=0, pressure=None,
          shifter=True, strength_factor=1, fibre_law=None, split_segments=False):
    """The potential of Eq. (25), its derivatives and the pressure term of Eq. (28).

    `split_segments` writes one integral for each thickness segment. Each becomes its own compiled function, so
    that the size of a function does not grow with the number of sub-layers. The quadrature is unchanged.
    `strength_factor` lowers the strengths locally (strips of Section 6.2).
    """
    domain = fields.motion.function_space.mesh
    assert_outward(domain, surface)
    if thickness <= 0:
        raise ValueError("Thickness must be positive")
    if (fields.damage is None) != (fracture_material is None):
        raise ValueError("Crack fields and fracture data must be provided together")
    if fracture_material is not None:
        assert fields.layers == fracture_material.layers(thickness)
        assert fields.sections == fracture_material.sections(thickness)
    dx = measure(domain, "dx", degree)
    displacement, theta = ufl.split(fields.motion)
    bases = midsurface_bases(surface, displacement)
    d = director(surface, theta)
    segments = fields.sections if split_segments else 1
    if split_segments:
        owned = np.arange(domain.topology.index_map(domain.topology.dim).size_local, dtype=np.int32)
        slab = measure(domain, "dx", degree, subdomain_data=[(k + 1, owned) for k in range(segments)])
    elastic_parts, crack_parts = [0] * segments, [0] * segments
    level_integrands = [0] * sum(count + 1 for count in fields.layers)
    if fields.damage is not None:
        groups = tuple(crack_energy.level_groups(ufl.split(fields.damage), fields.layers))
        coefficients = tuple(a1 / strength_factor**2 for a1 in fracture_material.a1)
    for zeta, weight, position in crack_energy.quadrature(thickness, stations, fields.sections):
        kinematics = station(surface, bases, d, zeta, angle, shifter=shifter)
        factor = weight * kinematics.volume_factor
        segment = min(int(position * segments), segments - 1)
        weights = None
        if fracture_material is not None:
            phase_values = []
            offset = 0
            for levels, length, toughness in zip(groups, fracture_material.lengths, fracture_material.toughnesses):
                phi, index, fraction = crack_energy.station_levels(levels, position)
                last = len(levels) - 1
                lower, upper = levels[index], levels[min(index + 1, last)]
                phase_values.append(phi)
                local_thickness = thickness / max(last, 1)
                crack = factor * toughness * crack_energy.density(
                    phi, upper, lower, kinematics.inverse_metric, local_thickness, length,
                )
                crack_parts[segment] += crack
                level_integrands[offset + index] += (1 - fraction) * crack
                if last:
                    level_integrands[offset + index + 1] += fraction * crack
                offset += len(levels)
            weights = degradations(*phase_values, coefficients)
        if fibre_law is None:
            elastic_parts[segment] += factor * strain_energy(elastic, kinematics.strain, weights)
        else:
            elastic_parts[segment] += factor * fibre_laws.strain_energy(
                fibre_law.symbolic, elastic, kinematics.strain, weights if weights is not None else (1, 1, 1, 1))
    if split_segments:
        elastic_energy = sum(part * slab(k + 1) for k, part in enumerate(elastic_parts))
    else:
        elastic_energy = elastic_parts[0] * dx
    potential = elastic_energy - dead_work
    level_energies = ()
    gradient, hessian = None, None
    if fields.damage is not None:
        level_energies = tuple(integrand * dx for integrand in level_integrands)
        if split_segments:
            potential += sum(part * slab(k + 1) for k, part in enumerate(crack_parts))
        else:
            potential += sum(level_energies)
        gradient = ufl.derivative(potential, fields.damage)
        hessian = ufl.derivative(gradient, fields.damage)

    test = ufl.TestFunction(fields.motion.function_space)
    residual = ufl.derivative(potential, fields.motion, test)
    if pressure is not None:
        delta_u, _ = ufl.split(test)
        residual -= pressure * ufl.dot(ufl.cross(*bases), delta_u) * dx
    jacobian = ufl.derivative(residual, fields.motion)
    internal = ufl.derivative(elastic_energy, fields.motion, test)
    return ShellForms(potential, residual, jacobian, gradient, hessian, elastic_energy, level_energies, internal)
