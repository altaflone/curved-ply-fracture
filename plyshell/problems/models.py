"""Geometry, supports, loads, measured quantities and end condition of each fracture study.

A model provides
  geometry()        bounds of the parameter plane, vertices on its sides, notches, notch tips, direction of the
                    notch and angle of the fibres in the parameter plane;
  chart             name of the mid-surface and its radius;
  prepare(state)    load terms of the potential, `dead_work` and `pressure`;
  control(state)    the problem with opening control and a function for the load;
  measure(state)    further columns of history.csv;
  end(state)        the reason to end the study after an accepted state, or None.
`state` is the run of `fracture.py`, with the mesh, the fields, the material and the largest load so far.
"""

from math import cos, pi, sin

from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import ufl

from ..end_rules import Burst, EdgeTip, split_end
from ..forms import measure
from ..kinematics import midsurface_bases
from ..loads import component_bc, line_work, reaction, symmetry
from ..meshing import Slot
from ..motion import MotionProblem, OpeningProblem
from ..output import write_json
from ..postprocess import bending_ratio, crack_points, face_asymmetry, principal_angle, resultants
from ..probes import opening_vector, point_vector

CLAMPED = [(field, c) for field, count in ((0, 3), (1, 2)) for c in range(count)]


class Model:
    degree = 3
    chart = ("plate", None)
    dead_work, pressure = 0, None

    def __init__(self, case):
        self.case = case

    def prepare(self, state):
        pass

    def parameters(self, state):
        """Further entries of params.json, computed from the elastic solution."""
        return {}

    def start(self, state, rows):
        """Called once before the first increment, with the accepted states of an interrupted run."""

    def undamaged_nodes(self, coordinates, bounds):
        return None

    def measure(self, state):
        return {}


class Tension(Model):
    """Notched ply in tension (Sections 6.4, 7, 8.1 and 8.5): 48 mm by 150 mm between clamped edges."""

    degree = 2

    def geometry(self):
        case = self.case
        width, length, notch = case["width"], case["length"], case["notch_length"]
        middle = length / 2
        if case["notch"] == "SEN":    # one edge notch
            self.slot = Slot((0, middle), (notch, middle))
            self.gauge = (0.0, 0.5)
        elif case["notch"] == "CNT":  # one central notch
            self.slot = Slot(((width - notch) / 2, middle), ((width + notch) / 2, middle), edge=False)
            self.gauge = (width / 2 - 0.5, width / 2 + 0.5)
        else:
            raise ValueError(f"Unknown notch {case['notch']}")
        angle = case["angle_degrees"] * pi / 180
        return ((0, width), (0, length)), ((), (), (), ()), (self.slot,), self.slot.tips, tuple(self.slot.direction), angle

    def control(self, state):
        motion, tags, middle = state.fields.motion, state.tags, self.case["length"] / 2
        bcs = [component_bc(motion, field, c, 1, tags.find(1))[0] for field, c in CLAMPED]
        bcs.extend(component_bc(motion, field, c, 1, tags.find(3))[0] for field, c in CLAMPED if (field, c) != (0, 1))
        loaded, displacement = component_bc(motion, 0, 1, 1, tags.find(3))
        bcs.append(loaded)
        # Mean opening between the notch faces, over 0.5 mm at the edge or 1 mm in the middle.
        flanks = (tuple((x, middle + side) for x in self.gauge) for side in (0.15, -0.15))
        opening = opening_vector(motion, self.degree, *flanks, (0, 1, 0))
        solver = OpeningProblem(state.fields, state.forms, bcs, opening, lambda x: setattr(displacement, "value", x),
                                (loaded,), reuse_tangent=True)
        return solver, lambda: reaction(solver.b, (loaded,))

    def start(self, state, rows):
        case, space = self.case, state.fields.damage.function_space
        self.angles = {(field, i): None for field in ("n", "s") for i in range(len(self.slot.tips))}
        self.splits = case["angle_degrees"] >= 75
        self.grips = np.minimum(state.coordinates[:, 1], case["length"] - state.coordinates[:, 1]) <= 10
        self.matrix_levels = slice(state.layers[0] + 1, space.dofmap.index_map_bs)
        self.points = [(state.crack_length_of(row), float(row["reaction"])) for row in rows]
        for field, i in self.angles:
            if rows and rows[-1].get(f"initiation_{field}_{i}"):
                self.angles[field, i] = float(rows[-1][f"initiation_{field}_{i}"])
        self.extensometer = None
        if case.get("extensometer"):
            (low, high), width = case["extensometer"], case["width"]
            self.extensometer = opening_vector(state.fields.motion, self.degree, ((0., high), (width, high)),
                                               ((0., low), (width, low)), (0., 1., 0.))

    def measure(self, state):
        """Direction of the first crack at each tip, for opening and sliding, and the extension of a gauge length."""
        for (field, i), value in self.angles.items():
            if value is None:
                self.angles[field, i] = principal_angle(
                    crack_points(state.fields, self.slot.tips[i], mechanism={"n": 1, "s": 2}[field]))
        values = {f"initiation_{field}_{i}": value for (field, i), value in self.angles.items()}
        if self.extensometer is not None:
            values["extensometer"] = self.extensometer.dot(state.fields.motion.x.petsc_vec)
        return values

    def end(self, state):
        if not self.splits:
            return "The load fell below 0.3 of its maximum" if state.force < 0.3 * state.peak else None
        # At 75 and 90 degrees the cracks are splits towards the grips and the load may rise until the end.
        self.points.append((state.crack, state.force))
        levels = state.fields.damage.x.array.reshape(-1, sum(n + 1 for n in state.layers))[:state.owned]
        at_grip = float(levels[self.grips, self.matrix_levels].max(initial=0.))
        return split_end(self.points, state.force, state.peak, state.comm.allreduce(at_grip, op=MPI.MAX))


class ShellModel(Model):
    """Studies with bending or curvature: the means of the crack fields over the surface are recorded."""

    region = 1

    def start(self, state, rows):
        self.largest_mean = max((float(row["mean_damage_n"]) for row in rows), default=0.)

    def measure(self, state):
        values = {}
        for name, (mean, asymmetry) in zip(("f", "n", "s"), face_asymmetry(state.fields, state.surface, self.degree, self.region)):
            values[f"mean_damage_{name}"] = mean
            values[f"face_asymmetry_{name}"] = asymmetry
        self.mean = values["mean_damage_n"]
        self.largest_mean = max(self.largest_mean, self.mean)
        return values


class Bending(ShellModel):
    """Notched cantilever, 60 mm by 24 mm (Section 8.2). The load factor is the deflection of the free edge."""

    def geometry(self):
        slot = Slot((10., 0.), (10., 6.))
        return ((0., 60.), (0., 24.)), ((), (), (), ()), (slot,), slot.tips, tuple(slot.direction), np.pi / 2

    def control(self, state):
        motion, tags = state.fields.motion, state.tags
        bcs = [component_bc(motion, field, c, 1, tags.find(4))[0] for field, c in CLAMPED]
        loaded, deflection = component_bc(motion, 0, 2, 1, tags.find(2))
        # The opening at the face in tension (zeta = -h/2): the notch faces move apart and turn.
        opening = opening_vector(motion, self.degree, ((10.15, 0.), (10.15, 0.5)), ((9.85, 0.), (9.85, 0.5)),
                                 (1., 0., 0.), tilt=(-1 * self.case["thickness"] / 2, 0.))
        solver = OpeningProblem(state.fields, state.forms, [*bcs, loaded], opening,
                                lambda x: setattr(deflection, "value", x), (loaded,), reuse_tangent=True)
        return solver, lambda: reaction(solver.b, (loaded,))

    def end(self, state):
        if state.force < 0.5 * state.peak and self.largest_mean >= 2.0:
            return "The load fell below half its maximum and the mean crack field reached 2 mm2"
        return None


class Curvature(ShellModel):
    """Notched cylindrical panel, 36 mm by 36 mm (Section 8.3), displaced along the axis or the circumference."""

    @property
    def chart(self):
        radius = self.case.get("radius")
        return ("cyl_y", radius) if radius is not None else ("plate", None)

    def geometry(self):
        self.axial = self.case["configuration"] == "axial"
        slot = Slot((0., 18.), (9., 18.)) if self.axial else Slot((18., 0.), (18., 9.))
        angle = np.pi / 2 + np.deg2rad(self.case["angle_degrees"])
        return ((0., 36.), (0., 36.)), ((), (), (), ()), (slot,), slot.tips, tuple(slot.direction), angle

    def undamaged_nodes(self, coordinates, bounds):
        """Tabs: the crack fields stay zero within `tab_width` (mm) of the clamped and the loaded edge."""
        width = self.case.get("tab_width")
        if not width:
            return None
        axis = 1 if self.axial else 0
        low, high = bounds[axis]
        return (coordinates[:, axis] <= low + width) | (coordinates[:, axis] >= high - width)

    def control(self, state):
        motion, tags, radius = state.fields.motion, state.tags, self.case.get("radius")
        fixed, active = (1, 3) if self.axial else (4, 2)
        phi = 36 / radius if radius is not None else 0.
        direction = (0., 1., 0.) if self.axial else (cos(phi), 0., -sin(phi))
        bcs = [component_bc(motion, field, c, 1, tags.find(fixed))[0] for field, c in CLAMPED]
        bcs.extend(component_bc(motion, 1, c, 1, tags.find(active))[0] for c in range(2))
        loaded = []
        for c, scale in enumerate(direction):
            bc, value = component_bc(motion, 0, c, 1, tags.find(active))
            bcs.append(bc)
            if scale:
                loaded.append((bc, value, scale))
        if self.axial:
            flanks = ((0., 18.15), (0.5, 18.15)), ((0., 17.85), (0.5, 17.85))
            across_notch = direction
        else:
            flanks = ((18.15, 0.), (18.15, 0.5)), ((17.85, 0.), (17.85, 0.5))
            at_notch = 18 / radius if radius is not None else 0.
            across_notch = (cos(at_notch), 0., -sin(at_notch))
        opening = opening_vector(motion, self.degree, *flanks, across_notch)

        def set_factor(factor):
            for _, value, scale in loaded:
                value.value = factor * scale

        solver = OpeningProblem(state.fields, state.forms, bcs, opening, set_factor, [bc for bc, _, _ in loaded],
                                reuse_tangent=True)
        return solver, lambda: sum(scale * reaction(solver.b, (bc,)) for bc, _, scale in loaded)

    def parameters(self, state):
        """Median ratio of bending to membrane stress in the elastic panel at a displacement of 0.01 mm."""
        solver, domain = state.solver, state.domain
        solver.apply_factor(0.01)
        success, _ = MotionProblem.solve(solver)
        if not success:
            raise RuntimeError("The elastic solution at a displacement of 0.01 mm failed")
        h = self.case["thickness"]
        membrane, bending = resultants(state.fields, state.surface, state.elastic, h, state.angle, stations=state.stations,
                                       shifter=state.shifter)
        sample = fem.Expression(bending_ratio(membrane, bending, state.surface, h), np.array([[1 / 3, 1 / 3]]))
        cells = np.arange(domain.topology.index_map(2).size_local, dtype=np.int32)
        return {"elastic_bending_ratio": float(np.median(np.concatenate(state.comm.allgather(sample.eval(domain, cells).ravel()))))}

    def end(self, state):
        return "The mean crack field reached 1.2 mm2" if self.mean >= 1.2 else None


class Pressure(ShellModel):
    """Notched tube of 200 mm length under internal pressure and its flat counterpart (Section 8.4).

    One quarter is modelled, with an axial through-notch of half length 10 mm. The load factor is the pressure.
    """

    NOTCH = 10.

    @property
    def chart(self):
        radius = self.case.get("radius")
        return ("cyl_z", radius) if radius is not None else ("plate", None)

    def geometry(self):
        radius = self.case.get("radius")
        width = pi * radius if radius is not None else 157.
        angle = np.pi / 2 + np.deg2rad(self.case["angle_degrees"])
        return ((0., width), (0., 100.)), ((), (), (), (self.NOTCH,)), (), ((0., self.NOTCH),), (0., 1.), angle

    def prepare(self, state):
        """Axial force of the closed ends, and the pressure of Eq. (28) on the deformed surface.

        The flat ply has the same membrane forces, p R along the circumference and p R / 2 along the axis.
        """
        motion, domain, radius = state.fields.motion, state.domain, self.case.get("radius")
        self.value = fem.Constant(domain, 0.)
        axial = (0., 0., radius / 2) if radius is not None else (0., 25., 0.)
        self.unit_work = line_work(motion, state.surface, ufl.as_vector(axial), state.tags, 3, self.degree)
        if radius is None:
            self.unit_work += line_work(motion, state.surface, ufl.as_vector((50., 0., 0.)), state.tags, 2, self.degree)
        self.dead_work = self.value * self.unit_work
        self.pressure = self.value if radius is not None else None

    def control(self, state):
        motion, domain, tags, radius = state.fields.motion, state.domain, state.tags, self.case.get("radius")
        edge = tags.find(4)
        intact = edge[mesh.compute_midpoints(domain, 1, edge)[:, 1] >= self.NOTCH]
        if radius is not None:
            bcs = [*symmetry(motion, np.concatenate((intact, tags.find(2))), 1, 0), *symmetry(motion, tags.find(1), 2, 1)]
            support_point, direction, component = (pi * radius, 100.), (0., 2., 0.), 0
        else:
            bcs = [*symmetry(motion, intact, 0, 0), *symmetry(motion, tags.find(1), 1, 1)]
            support_point, direction, component = (157., 100.), (2., 0., 0.), 2
        domain.topology.create_connectivity(0, domain.topology.dim)
        vertices = mesh.locate_entities(domain, 0, lambda x: np.linalg.norm(x[:2].T - support_point, axis=1) <= 1e-10)
        self.support = component_bc(motion, 0, component, 0, vertices)[0]
        bcs.append(self.support)
        force = ufl.derivative(self.unit_work, motion)
        if radius is not None:
            displacement, _ = ufl.split(motion)
            virtual_u, _ = ufl.split(ufl.TestFunction(motion.function_space))
            force += (ufl.dot(ufl.cross(*midsurface_bases(state.surface, displacement)), virtual_u)
                      * measure(domain, "dx", self.degree))
        # The opening is that of the full notch in its middle, twice the displacement of the quarter model.
        solver = OpeningProblem(state.fields, state.forms, bcs, point_vector(motion, (0., 0.), direction),
                                lambda x: setattr(self.value, "value", x), force=force, reuse_tangent=True)
        return solver, lambda: solver.factor

    def start(self, state, rows):
        super().start(state, rows)
        x = ufl.SpatialCoordinate(state.domain)
        self.region = ufl.conditional(ufl.le(x[0]**2 + (x[1] - self.NOTCH)**2, 25), 1, 0)  # disk of 5 mm at the tip
        self.burst = Burst()
        for row in rows:
            self.burst.accept(int(row["number"]), float(row["load"]), float(row["reaction"]), state.crack_length_of(row))
        self.tip = EdgeTip(state.fields.damage.function_space, state.layers, self.NOTCH) if "end_tip_growth" in self.case else None

    def measure(self, state):
        return {"support_reaction": reaction(state.solver.b, (self.support,)), **super().measure(state)}

    def end(self, state):
        self.burst.accept(state.step.number, state.step.load, state.force, state.crack)
        if state.comm.rank == 0:
            write_json(state.output / "burst.json", self.burst.report())
        if self.tip is not None:
            position, growth = self.tip(state.fields.damage.x.array), self.case["end_tip_growth"]
            if position is not None and position - self.NOTCH >= growth:
                return f"The crack has grown by {growth:g} mm at the tip of the notch"
        return "The crack has grown by 5 mm after the first pressure maximum" if self.burst.end else None


MODELS = {"tension": Tension, "bending": Bending, "curvature": Curvature, "pressure": Pressure}
