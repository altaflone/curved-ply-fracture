"""Fracture studies of notched plies, panels and tubes (Sections 6.4, 7 and 8)."""

import json
from time import perf_counter

import numpy as np

from ..charts import chart
from ..damage import DamageProblem, GrowthExtrapolation
from ..failed_states import FailedStates
from ..fibre_laws import LARGEST_FIBRE_STRAIN, load_law
from ..forms import build, field_spaces
from ..held_plate import HeldPlate
from ..journal import AlternationJournal
from ..material import case_fracture, case_ply
from ..meshing import rectangular_mesh, stored_mesh
from ..output import RunWriter, crack_length, read_rows, write_json
from ..refinement import RefinementCheck, crack_bands
from ..repartition import write_state
from ..sampling import FibreStrainMaximum, onset_max
from ..steps import Outcome, Replay, Step, StructuralSteps, solve_steps
from .compiler import optimise_kernels, raise_stack_limit
from .models import MODELS


class FractureRun:
    """One attempt on one mesh. `run()` returns the bands that must be wider for another attempt, or nothing."""

    def __init__(self, case, output, comm, mesh=None, repartition=False):
        self.case, self.output, self.comm = case, output, comm
        self.clock = perf_counter()
        optimise_kernels()
        if case.get("split_thickness_integrals"):
            raise_stack_limit()
        self.model = model = MODELS[case["problem"]](case)
        ply = case_ply(case)
        self.elastic = ply.elasticity()
        self.material = case_fracture(case, ply)
        self.fibre_law = None
        if name := case.get("fibre_law"):
            self.fibre_law = load_law(name, ply.E1)
            self.material = self.fibre_law.material(self.material, ply.XT)
        self.thickness, self.stations = case["thickness"], case.get("stations", 5)
        self.shifter = case.get("shifter", True)
        self.layers = self.material.layers(self.thickness)
        self.bounds, splits, slots, tips, notch_direction, self.angle = model.geometry()
        self.refinement = crack_bands(case, self.material.lengths, tips, (np.cos(self.angle), np.sin(self.angle)), notch_direction)

        if comm.rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        comm.barrier()
        own_mesh = output / "mesh.msh"
        source = own_mesh if own_mesh.is_file() else mesh
        data = (stored_mesh(source, comm) if source else
                rectangular_mesh(comm, self.bounds, splits=splits, slots=slots, refinement=self.refinement, mesh_path=own_mesh))
        self.domain, self.tags = data.mesh, data.facet_tags
        self.fields = field_spaces(self.domain, model.degree, layers=self.layers, segments=self.material.sections(self.thickness))
        if repartition:
            write_state(self.fields, output)
            return
        space = self.fields.damage.function_space
        self.owned = space.dofmap.index_map.size_local
        self.coordinates = space.tabulate_dof_coordinates()[:self.owned, :2]
        name, radius = model.chart
        self.surface = chart(self.domain, name, radius)
        model.prepare(self)
        self.forms = build(self.fields, self.surface, self.elastic, self.thickness, degree=model.degree, angle=self.angle,
                           fracture_material=self.material, stations=self.stations, shifter=self.shifter,
                           dead_work=model.dead_work, pressure=model.pressure, fibre_law=self.fibre_law,
                           split_segments=case.get("split_thickness_integrals", False))
        self.solver, self.applied_load = model.control(self)

    def crack_length_of(self, row):
        return crack_length(row, self.material.toughnesses, self.thickness)

    def onset(self):
        """Elastic opening at which a condition of Eq. (22) is first met."""
        self.solver.calibrate(self.case.get("calibration_factor", 1.0))
        maximum = onset_max(self.fields, self.surface, self.elastic, self.material, self.thickness, self.angle,
                            self.model.degree, self.stations, shifter=self.shifter, fibre_law=self.fibre_law)
        extra = self.model.parameters(self)
        return self.solver.reference_opening / np.sqrt(maximum), {
            "unit_opening": self.solver.reference_opening, "unit_onset": maximum, **extra}

    def load(self):
        self.solver.assemble_residual(self.solver.b)
        return self.applied_load()

    def controls(self, writer, base, rows, saved):
        """Step control, extrapolation and log of the alternations, from the options of the case."""
        case, comm = self.case, self.comm
        points = [(float(row["load"]), float(row["reaction"]), self.crack_length_of(row)) for row in rows]
        self.steps = StructuralSteps(base, points, fraction=case.get("load_fraction", 0.005),
                                     advance=case.get("crack_advance", 1.0), regrow=case.get("regrow_steps", False),
                                     rejected_openings=saved.get("rejected_openings", ()))
        jump = self.output / "first_jump.json"
        if case.get("coarse_steps") and not jump.is_file():
            self.steps.coarse()

        def jumped(trial):
            if comm.rank == 0:
                write_json(jump, {"opening": trial, "last_accepted": list(self.steps.latest)})
            comm.barrier()

        extrapolation = None
        if kind := case.get("growth_extrapolation"):
            guarded = {"plain": False, "guarded": True}[kind]
            extrapolation = lambda damage: GrowthExtrapolation(damage, guarded)  # noqa: E731
        replay = None
        if path := case.get("replay_openings"):
            with open(path) as stream:
                replay = Replay(json.load(stream), self.output / "replay.csv")
        return {"structural": self.steps, "on_jump": jumped, "on_reject": writer.remember_rejections,
                "measure": lambda: (float(self.load()), writer.crack_length(self.material.toughnesses, self.thickness)),
                "journal": AlternationJournal(writer, self.load), "extrapolation": extrapolation,
                "inexact": case.get("inexact_newton", False), "replay": replay}

    def run(self):
        case, output, comm, solver, model = self.case, self.output, self.comm, self.solver, self.model
        params = {**case, "cells": self.domain.topology.index_map(2).size_global, "dofs": self.fields.dofs,
                  "layers": list(self.layers), "lengths": list(self.material.lengths), "stations": self.stations,
                  "matrix_size": self.refinement.matrix_size, "matrix_width": self.refinement.matrix_width,
                  "fibre_size": self.refinement.fibre_size, "fibre_width": self.refinement.fibre_width}
        try:
            onset_opening, elastic = self.onset()
        except (RuntimeError, ValueError) as error:
            solver.reset()
            writer = RunWriter(output, self.fields, self.forms, params, write_every=10)
            writer.finish(Outcome("stopped_unconverged", 0, 0., str(error)), perf_counter() - self.clock)
            solver.close()
            return None
        base = onset_opening / 200
        first = case.get("first_increment_factor", 1) * base
        solver.reset()
        damage = DamageProblem(self.fields, self.forms, undamaged_nodes=model.undamaged_nodes(self.coordinates, self.bounds))
        resume = (output / "checkpoint.json").is_file()
        writer = RunWriter(output, self.fields, self.forms, {**params, **elastic, "base_increment": base},
                           write_every=case.get("write_every", 10), resume=resume)
        check = RefinementCheck(self.fields.damage.function_space, self.layers, self.refinement)
        strain = (FibreStrainMaximum(self.fields, self.surface, self.elastic, self.material, self.thickness, self.angle,
                                     model.degree, self.stations, self.fibre_law) if self.fibre_law else None)
        rows, saved, previous = [], {}, None
        initial = {"next_increment": first}
        self.peak = self.force = 0.
        if resume:
            saved = writer.restore()
            initial = {"initial_step": saved["number"], "initial_load": saved["load"], "next_increment": saved["next_increment"]}
            rows = read_rows(writer.history) if writer.history.is_file() else []
        if rows:
            previous = rows[-1]
            self.peak = max(float(row["reaction"]) for row in rows)
            solver.restore_control((saved["load"], float(previous["load_factor"])))
        controls = self.controls(writer, base, rows, saved)
        references = ()
        if path := case.get("opening_history"):
            references = tuple(float(row["load"]) for row in read_rows(path)[:case["max_steps"]])
        if not resume:
            writer.checkpoint(Step(0, 0., 0., first, 0, 0, 0))
        model.start(self, rows)
        if case.get("newton_fallback"):
            solver.newton_fallback = True
        if case.get("repeat_with_held_plate"):
            solver.plate = HeldPlate(solver, output)
            solver.plate.continue_run()
        if case.get("save_failed_states"):
            solver.failed_states = FailedStates(solver, output)
        self.reason, self.status, bands = None, "completed", []
        accepted_at = perf_counter()

        def record(step):
            nonlocal bands, accepted_at
            self.step = step
            self.force = float(self.load())
            values = {"load_factor": solver.factor, "reaction": self.force, **solver.roundoff_statistics(previous)}
            largest_strain = 0.
            if strain is not None:
                largest_strain = values["max_undamaged_fibre_strain"] = strain.evaluate()
            values.update(model.measure(self))
            now = perf_counter()
            values["wall_seconds"], accepted_at = now - accepted_at, now
            new_peak = self.force > self.peak
            writer.record(step, values, new_peak=new_peak, checkpoint=True, rejected_openings=self.steps.rejected_openings)
            self.peak = max(self.peak, self.force)
            self.crack = writer.crack_length(self.material.toughnesses, self.thickness)
            self.fields.damage.x.scatter_forward()
            self.reason = model.end(self)
            drop = case.get("end_load_drop")
            if self.reason is None and drop and self.force <= (1 - drop) * self.peak:
                self.reason = f"The load fell {drop:.0%} below its maximum"
            if largest_strain > LARGEST_FIBRE_STRAIN:
                self.status = "stopped_strain_limit"
                self.reason = f"The strain of the undamaged fibre exceeded {LARGEST_FIBRE_STRAIN:g}"
            if self.reason is None and self.force > 0.5 * self.peak:
                bands = check.bands_to_widen(self.fields.damage.x.array)
                if bands:
                    self.status, self.reason = "restart", "A crack field has left the refined zone"
            if self.reason is None and step.number >= case.get("max_steps", float("inf")):
                self.reason = "The number of increments of the study is reached"

        try:
            outcome = solve_steps(solver, damage, update_load=solver.set_opening, record=record,
                                  stop=lambda step: self.reason is not None, target=float("inf"), base_increment=base,
                                  maximum_increment=256 * base, reference_openings=references, **initial, **controls)
            if self.reason is not None:
                outcome = Outcome(self.status, outcome.step, outcome.load, self.reason)
            writer.finish(outcome, perf_counter() - self.clock, largest_load=self.peak, **solver.roundoff_statistics(previous))
            return bands
        finally:
            damage.close()
            solver.close()


def attempt(case, output, comm, mesh=None):
    return FractureRun(case, output, comm, mesh).run()
