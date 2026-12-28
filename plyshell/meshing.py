"""Meshes of the parameter plane: notches, refined bands and strips (Section 4.2, Appendix E)."""

from dataclasses import dataclass
from math import ceil

from dolfinx.io.gmsh import model_to_mesh
import gmsh
import numpy as np


@dataclass(frozen=True)
class Slot:
    """Notch of 0.3 mm width with round tips. An edge notch goes from `start` on the edge to its tip `end`."""
    start: tuple[float, float]
    end: tuple[float, float]
    edge: bool = True

    @property
    def direction(self):
        vector = np.subtract(self.end, self.start)
        return vector / np.linalg.norm(vector)

    @property
    def tips(self):
        return (self.end,) if self.edge else (self.start, self.end)

    def cut_regions(self, factory):
        radius = 0.15
        direction = self.direction
        normal = np.array((-direction[1], direction[0]))
        start = np.asarray(self.start) + (-radius if self.edge else radius) * direction
        end = np.asarray(self.end) - radius * direction
        if np.dot(end - start, direction) <= 0:
            raise ValueError("Slot length is too short for the semicircular tips")
        shape = polygon(factory, (start - radius * normal, end - radius * normal,
                                  end + radius * normal, start + radius * normal))
        cutters = [(2, shape), (2, factory.addDisk(*end, 0, radius, radius))]
        if not self.edge:
            cutters.append((2, factory.addDisk(*start, 0, radius, radius)))
        fused, _ = factory.fuse(cutters[:1], cutters[1:])
        return fused


def polygon(factory, vertices):
    points = [factory.addPoint(float(x), float(y), 0) for x, y in vertices]
    lines = [factory.addLine(a, b) for a, b in zip(points, points[1:] + points[:1])]
    return factory.addPlaneSurface([factory.addCurveLoop(lines)])


def rectangular_mesh(comm, bounds, *, splits=((), (), (), ()), divisions=None,
                     slots=(), refinement=None, mesh_path=None):
    """Linear triangles on a rectangle without its slots. Sides 1 to 4: bottom, right, top, left; 5: slots.

    `splits` places vertices on the four sides, `divisions` gives a structured mesh, and `refinement` a size function.
    """
    if len(bounds) != 2 or any(high <= low for low, high in bounds):
        raise ValueError("The parameter domain must be a nondegenerate rectangle")
    (x0, x1), (y0, y1) = bounds
    failure = None
    initialized = False
    if comm.rank == 0:
        try:
            gmsh.initialize(readConfigFiles=False)
            initialized = True
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("parameter_domain")
            factory = gmsh.model.occ
            bottom, right, top, left = splits
            vertices = (
                [(x0, y0)] + [(x, y0) for x in sorted(bottom)]
                + [(x1, y0)] + [(x1, y) for y in sorted(right)]
                + [(x1, y1)] + [(x, y1) for x in sorted(top, reverse=True)]
                + [(x0, y1)] + [(x0, y) for y in sorted(left, reverse=True)]
            )
            surface = polygon(factory, vertices)
            cutters = [tag for slot in slots for tag in slot.cut_regions(factory)]
            domain_tags = [(2, surface)]
            if cutters:
                domain_tags, _ = factory.cut(domain_tags, cutters)
            factory.synchronize()
            gmsh.model.addPhysicalGroup(2, [tag for dim, tag in domain_tags if dim == 2], 1)
            sides = {i: [] for i in range(1, 6)}
            for _, tag in gmsh.model.getBoundary(domain_tags, oriented=False):
                xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, tag)
                eps = 2e-7
                checks = (
                    max(abs(ymin - y0), abs(ymax - y0)),
                    max(abs(xmin - x1), abs(xmax - x1)),
                    max(abs(ymin - y1), abs(ymax - y1)),
                    max(abs(xmin - x0), abs(xmax - x0)),
                )
                side = next((i for i, error in enumerate(checks, 1) if error <= eps), 5)
                sides[side].append(tag)
            for side, tags in sides.items():
                if tags:
                    gmsh.model.addPhysicalGroup(1, tags, side)
            if divisions is not None:
                if cutters or len(vertices) != 4:
                    raise ValueError("Structured divisions require an intact four-sided rectangle")
                nx, ny = divisions
                for side in range(1, 5):
                    gmsh.model.mesh.setTransfiniteCurve(sides[side][0], (nx if side % 2 else ny) + 1)
                gmsh.model.mesh.setTransfiniteSurface(surface)
            elif refinement is not None:
                gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
                gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
                refinement.install()
            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            gmsh.model.mesh.generate(2)
            if mesh_path is not None:
                gmsh.write(str(mesh_path))
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"

    try:
        failure = comm.bcast(failure, root=0)
        if failure is not None:
            raise RuntimeError(failure)
        return model_to_mesh(gmsh.model, comm, 0, gdim=2)
    finally:
        if initialized:
            gmsh.finalize()


def stored_mesh(path, comm):
    from dolfinx.io.gmsh import read_from_msh

    return read_from_msh(path, comm, rank=0, gdim=2)


@dataclass(frozen=True)
class TipRefinement:
    """Size `refined_size` within `radius` of the points `tips`, then linear growth to `far_size` over 10 mm."""

    tips: tuple
    refined_size: float
    far_size: float
    radius: float = 3.0

    def install(self):
        expressions = []
        for tip in self.tips:
            x = f"(x-({tip[0]:.17g}))"
            y = f"(y-({tip[1]:.17g}))"
            expressions.append(f"Sqrt({x}^2+{y}^2)-{self.radius:.17g}")
        distance = expressions[0]
        for expression in expressions[1:]:
            distance = f"Min({distance},{expression})"
        law = (
            f"{self.refined_size:.17g}+({self.far_size - self.refined_size:.17g})"
            f"*Min(1,Max(0,{distance})/10)"
        )
        field = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(field, "F", law)
        gmsh.model.mesh.field.setAsBackgroundMesh(field)


@dataclass(frozen=True)
class CrackRefinement:
    """Bands along the possible crack paths (Section 4.2).

    The matrix band follows the fibres through every notch tip, the fibre band continues the notch. The widths are
    half widths. Disks of 1 mm radius around the tips have the size of the matrix band. Outside, the size grows
    linearly to 2 mm over 10 mm.
    """

    tips: tuple
    matrix_direction: tuple
    notch_direction: tuple
    matrix_size: float
    fibre_size: float
    matrix_width: float
    fibre_width: float

    @staticmethod
    def graded(length, distance):
        distance = max(0., distance)
        return length + (2 - length) * min(1., distance / 10)

    def distances(self, points):
        """Distance to the disks, the matrix band and the fibre band; negative inside."""
        relative = np.asarray(points)[..., None, :] - self.tips
        radius = np.min(np.linalg.norm(relative, axis=-1), axis=-1) - 1
        matrix_normal = (-self.matrix_direction[1], self.matrix_direction[0])
        notch_normal = (-self.notch_direction[1], self.notch_direction[0])
        matrix = np.min(abs(relative @ matrix_normal), axis=-1) - self.matrix_width
        fibre = np.min(abs(relative @ notch_normal), axis=-1) - self.fibre_width
        return radius, matrix, fibre

    def prescribed(self, points):
        """The element size that `install` prescribes at each point."""
        disk, matrix, fibre = self.distances(points)
        graded = np.vectorize(self.graded, otypes=[float])
        return np.minimum(graded(self.matrix_size, np.minimum(disk, matrix)), graded(self.fibre_size, fibre))

    def install(self):
        def size(dim, tag, x, y, z, previous):
            disk, matrix, fibre = self.distances((x, y))
            return min(self.graded(self.matrix_size, min(disk, matrix)), self.graded(self.fibre_size, fibre))

        gmsh.model.mesh.setSizeCallback(size)


def strip_layout(length, width, nx, ny, half_width, refinement=2):
    """Structured strip whose elements are `refinement` times smaller within `half_width` of its middle."""
    if refinement not in (2, 4):
        raise ValueError("The strip can be refined two or four times")
    left, right = length / 2 - half_width, length / 2 + half_width
    coarse = length / nx
    exterior = ceil(left / coarse)
    interior = ceil(2 * half_width / (coarse / refinement))
    interior += interior % 2 == 0
    xs = np.concatenate((np.linspace(0, left, exterior, endpoint=False), np.linspace(left, right, interior, endpoint=False),
                         np.linspace(right, length, exterior + 1)))
    counts = [refinement * ny if exterior <= i <= exterior + interior else ny for i in range(len(xs))]
    offsets = np.r_[0, np.cumsum(np.array(counts) + 1)] + 1
    columns = [np.arange(a, b) for a, b in zip(offsets, offsets[1:])]
    points = [(x, y, 0.) for x, count in zip(xs, counts) for y in np.linspace(0, width, count + 1)]
    triangles = []
    for a, b in zip(columns, columns[1:]):
        if len(a) == len(b):
            triangles.extend(item for a0, a1, b0, b1 in zip(a, a[1:], b, b[1:])
                             for item in ((a0, b0, b1), (a0, b1, a1)))
        elif len(a) < len(b):
            middle = refinement // 2
            for row, (lower, upper) in enumerate(zip(a, a[1:])):
                fine = b[row * refinement:(row + 1) * refinement + 1]
                triangles.extend((lower, fine[j], fine[j + 1]) for j in range(middle))
                triangles.append((lower, fine[middle], upper))
                triangles.extend((upper, fine[j], fine[j + 1]) for j in range(middle, refinement))
        else:
            middle = refinement // 2
            for row, (lower, upper) in enumerate(zip(b, b[1:])):
                fine = a[row * refinement:(row + 1) * refinement + 1]
                triangles.extend((lower, fine[j + 1], fine[j]) for j in range(middle))
                triangles.append((lower, upper, fine[middle]))
                triangles.extend((upper, fine[j + 1], fine[j]) for j in range(middle, refinement))
    sides = ([column[0] for column in columns], columns[-1], [column[-1] for column in columns], columns[0])
    return np.array(points), np.array(triangles), sides, (2 * half_width / interior, width / (refinement * ny))


def strip_mesh(comm, points, triangles, sides, path):
    if comm.rank == 0:
        gmsh.initialize(readConfigFiles=False)
    try:
        if comm.rank == 0:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("refined_strip")
            gmsh.model.addDiscreteEntity(2, 1)
            gmsh.model.mesh.addNodes(2, 1, np.arange(1, len(points) + 1), points.ravel())
            gmsh.model.mesh.addElementsByType(1, 2, [], triangles.ravel())
            gmsh.model.addPhysicalGroup(2, [1], 1)
            for tag, side in enumerate(sides, 1):
                gmsh.model.addDiscreteEntity(1, tag)
                gmsh.model.mesh.addElementsByType(tag, 1, [], np.column_stack((side[:-1], side[1:])).ravel())
                gmsh.model.addPhysicalGroup(1, [tag], tag)
            gmsh.write(str(path))
        return model_to_mesh(gmsh.model, comm, 0, gdim=2)
    finally:
        if comm.rank == 0:
            gmsh.finalize()
