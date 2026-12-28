"""Boundary conditions, dead loads and reactions."""

from dataclasses import dataclass

from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
import ufl

from .forms import measure


def component_space(motion, field, component):
    return motion.function_space.sub(field).sub(component)


def component_bc(motion, field, component, entity_dim, entities, value=0):
    domain = motion.function_space.mesh
    scalar = fem.Constant(domain, default_scalar_type(value))
    space = component_space(motion, field, component)
    dofs = fem.locate_dofs_topological(space, entity_dim, entities)
    return fem.dirichletbc(scalar, dofs, space), scalar


def symmetry(motion, facets, displacement_component, tilt_component):
    """Zero displacement across a symmetry edge and zero tilt out of its plane."""
    facet_dim = motion.function_space.mesh.topology.dim - 1
    return (
        component_bc(motion, 0, displacement_component, facet_dim, facets)[0],
        component_bc(motion, 1, tilt_component, facet_dim, facets)[0],
    )


def line_work(motion, surface, traction, facet_tags, label, degree):
    displacement, _ = ufl.split(motion)
    domain = motion.function_space.mesh
    normal = ufl.FacetNormal(domain)
    tangent = -normal[1] * surface.A[0] + normal[0] * surface.A[1]
    length = ufl.sqrt(ufl.dot(tangent, tangent))
    ds = measure(domain, "ds", degree, subdomain_data=facet_tags)
    return ufl.dot(traction, displacement) * length * ds(label)


def surface_work(motion, surface, traction, degree):
    displacement, _ = ufl.split(motion)
    cross = ufl.cross(*surface.A)
    area = ufl.sqrt(ufl.dot(cross, cross))
    dx = measure(motion.function_space.mesh, "dx", degree)
    return ufl.dot(traction, displacement) * area * dx


@dataclass
class PointLoad:
    dofs: tuple[int | None, int | None, int | None]
    components: tuple[float, float, float]

    @classmethod
    def at_vertex(cls, motion, point, components):
        space = motion.function_space
        domain = space.mesh
        domain.topology.create_connectivity(0, domain.topology.dim)
        vertices = np.arange(
            domain.topology.index_map(0).size_local + domain.topology.index_map(0).num_ghosts,
            dtype=np.int32,
        )
        geometry = mesh.entities_to_geometry(domain, 0, vertices)
        positions = domain.geometry.x[geometry[:, 0], :2]
        vertices = vertices[np.linalg.norm(positions - point, axis=1) <= 1e-10]
        dofs = []
        for i in range(3):
            subspace = component_space(motion, 0, i)
            located = fem.locate_dofs_topological(subspace, 0, vertices)
            owned = located[located < space.dofmap.index_map.size_local * space.dofmap.index_map_bs]
            number = domain.comm.allreduce(len(owned), op=MPI.SUM)
            assert number == 1, f"Point load at {point} requires one coincident vertex, found {number}"
            dofs.append(int(owned[0]) if len(owned) else None)
        return cls(tuple(dofs), tuple(components))

    def add_to_residual(self, vector):
        with vector.localForm() as local:
            for dof, force in zip(self.dofs, self.components):
                if dof is not None:
                    local.array[dof] -= force

    def work(self, motion):
        return motion.function_space.mesh.comm.allreduce(
            sum(motion.x.array[dof] * force for dof, force in zip(self.dofs, self.components)
                if dof is not None),
            op=MPI.SUM,
        )


def reverse_add(vector):
    vector.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)


def reaction(unconstrained_residual, loaded_bcs):
    """Sum the residual over the dofs of the loaded components."""
    owned_dofs = [bc.dof_indices()[0][:bc.dof_indices()[1]] for bc in loaded_bcs]
    local = 0.0
    if owned_dofs:
        indices = np.unique(np.concatenate(owned_dofs))
        local = unconstrained_residual.array_r[indices].sum()
    return unconstrained_residual.comm.tompi4py().allreduce(local, op=MPI.SUM)
