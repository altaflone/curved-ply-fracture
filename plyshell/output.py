"""Results of a run: parameters, history, fields and restart states."""

import csv
from dataclasses import asdict
import importlib
import json
from pathlib import Path

from dolfinx import fem
from dolfinx.io import XDMFFile
import numpy as np
from petsc4py import PETSc

from .crack_energy import level_groups
from .motion import assemble_scalar
from .postprocess import damage_statistics

FIELDS = ("f", "n", "s")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, columns=None):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns or rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def append_row(path, values):
    new = not path.is_file()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values), lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(values)


def software_versions():
    versions = {key: importlib.import_module(key).__version__
                for key in ("dolfinx", "ufl", "basix", "petsc4py", "gmsh", "yaml", "numpy", "scipy", "mpi4py")}
    versions["petsc"] = ".".join(str(value) for value in PETSc.Sys.getVersion())
    return versions


def run_parameters(comm, parameters):
    return {**parameters, "versions": software_versions(), "nprocs": comm.size}


def crack_length(row, toughnesses, thickness):
    """Crack length of a row of history.csv: crack energy over toughness and thickness, summed over the fields."""
    return sum(float(row.get(f"crack_energy_{field}", 0)) / (toughness * thickness)
               for field, toughness in zip(FIELDS, toughnesses))


class RunWriter:
    """Writes `params.json`, `history.csv`, `fields_*.xdmf`, the restart states and `status.json` of one run."""

    def __init__(self, directory, fields, forms, parameters, *, write_every, resume=False, peak_fields=True):
        self.root = Path(directory)
        self.peak_fields = peak_fields
        self.fields = fields
        self.domain = fields.motion.function_space.mesh
        self.comm = self.domain.comm
        self.write_every = write_every
        self.elastic = fem.form(forms.elastic_energy)
        self.crack = tuple(fem.form(form) for form in forms.crack_by_level)
        self.history = self.root / "history.csv"
        self.level_names = [
            f"{mechanism}_{j}" for mechanism, count in zip(FIELDS, fields.layers)
            for j in range(count + 1)
        ]
        if self.comm.rank == 0:
            self.root.mkdir(parents=True, exist_ok=True)
            if not resume:
                write_json(self.root / "params.json", run_parameters(self.comm, parameters))
        self.comm.barrier()

    def record(self, step, reactions, *, new_peak=False, checkpoint=False, rejected_openings=()):
        """One accepted state: a line of the history, the fields every `write_every` steps and at a new maximum."""
        values = asdict(step)
        values.update(reactions)
        values["elastic_energy"] = assemble_scalar(self.elastic, self.comm)
        if self.crack:
            energies = [assemble_scalar(form, self.comm) for form in self.crack]
            values.update({f"crack_energy_{key}": value for key, value in zip(self.level_names, energies)})
            values["crack_energy"] = sum(energies)
            for mechanism, group in zip(FIELDS, level_groups(energies, self.fields.layers)):
                values[f"crack_energy_{mechanism}"] = sum(group)
            maxima, counts = damage_statistics(self.fields.damage)
            values.update({f"max_phi_{key}": value for key, value in zip(self.level_names, maxima)})
            values.update({f"nodes_phi_gt_half_{key}": value for key, value in zip(self.level_names, counts)})
        if self.comm.rank == 0:
            append_row(self.history, values)
        if step.number % self.write_every == 0 or (new_peak and self.peak_fields):
            self.write_fields(step.number, step.load)
        if checkpoint or step.number % 10 == 0:
            self.checkpoint(step, rejected_openings=rejected_openings)

    def write_fields(self, number, load):
        """Displacement, tilt and crack fields for ParaView; displacement and tilt at the mesh vertices."""
        motion = self.fields.motion
        output = []
        for i, shape, name in ((0, (3,), "displacement"), (1, (2,), "tilt")):
            source = motion.sub(i).collapse()
            space = fem.functionspace(self.domain, ("Lagrange", 1, shape))
            function = fem.Function(space, name=name)
            function.interpolate(source)
            output.append(function)
        if self.fields.damage is not None:
            for i, name in enumerate(self.level_names):
                function = self.fields.damage.sub(i).collapse()
                function.name = f"phi_{name}"
                output.append(function)
        with XDMFFile(self.comm, self.root / f"fields_{number:08d}.xdmf", "w") as stream:
            stream.write_mesh(self.domain)
            for function in output:
                stream.write_function(function, load)

    def _write_state(self, directory):
        if self.comm.rank == 0:
            directory.mkdir(parents=True, exist_ok=True)
        self.comm.barrier()
        path = directory / f"rank_{self.comm.rank:04d}.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            arrays = {"motion": self.fields.motion.x.array}
            if self.fields.damage is not None:
                arrays["damage"] = self.fields.damage.x.array
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
        self.comm.barrier()

    def checkpoint(self, step, *, rejected_openings=()):
        directory = self.root / f"checkpoint_{step.number:08d}"
        self._write_state(directory)
        if self.comm.rank == 0:
            write_json(self.root / "checkpoint.json", {**asdict(step), "nprocs": self.comm.size, "directory": directory.name,
                                                       "rejected_openings": sorted(rejected_openings)})
        self.comm.barrier()

    def remember_rejections(self, openings):
        path = self.root / "checkpoint.json"
        if self.comm.rank == 0 and path.is_file():
            write_json(path, {**json.loads(path.read_text()), "rejected_openings": sorted(openings)})
        self.comm.barrier()

    def crack_length(self, toughnesses, thickness):
        energies = [assemble_scalar(form, self.comm) for form in self.crack]
        return sum(sum(group) / (toughness * thickness)
                   for group, toughness in zip(level_groups(energies, self.fields.layers), toughnesses))

    def restore(self):
        """Read the last accepted state and remove later lines from the history."""
        checkpoint = json.loads((self.root / "checkpoint.json").read_text())
        directory = self.root / checkpoint["directory"]
        if checkpoint["nprocs"] != self.comm.size:
            from .repartition import read_state

            read_state(self.fields, directory / "any_nprocs.npz")
        else:
            with np.load(directory / f"rank_{self.comm.rank:04d}.npz") as data:
                self.fields.motion.x.array[:] = data["motion"]
                if self.fields.damage is not None:
                    self.fields.damage.x.array[:] = data["damage"]
        self.fields.motion.x.scatter_forward()
        if self.fields.damage is not None:
            self.fields.damage.x.scatter_forward()
        if self.comm.rank == 0 and self.history.exists():
            rows = read_rows(self.history)
            if rows:
                write_rows(self.history, [row for row in rows if int(row["number"]) <= checkpoint["number"]], rows[0])
        self.comm.barrier()
        return checkpoint

    def finish(self, outcome, wall_time, **metrics):
        self.write_fields(outcome.step, outcome.load)
        self._write_state(self.root / "last_state")
        if self.comm.rank == 0:
            write_json(self.root / "status.json", {**asdict(outcome), "wall_time_seconds": wall_time, **metrics})
        self.comm.barrier()
