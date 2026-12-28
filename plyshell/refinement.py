"""Check that cracks stay in the refined zone, and restart on a mesh with wider bands (Section 4.2)."""

import json
from math import pi

from mpi4py import MPI
import numpy as np

from .meshing import CrackRefinement
from .output import crack_length, read_rows, write_json

LIMIT = 4 / 3     # largest allowed element size at a node with a crack field above 0.05, relative to the target
WIDEST_BAND = 2


def crack_bands(case, lengths, tips, matrix_direction, notch_direction):
    """The refined bands of a case: target sizes min(l_n, l_s) / 4 and l_f / 4, half widths 3 pi / 4 times the length.

    `elements_per_length` replaces the 4 of the matrix band; `band_scales` widens the bands.
    """
    lf, ln, ls = lengths
    scales = {"matrix": 1, "fibre": 1, **case.get("band_scales", {})}
    return CrackRefinement(
        tips, matrix_direction, notch_direction,
        min(ln, ls) / case.get("elements_per_length", 4), lf / 4,
        scales["matrix"] * 0.75 * pi * max(ln, ls), scales["fibre"] * 0.75 * pi * lf,
    )


class RefinementCheck:
    """Compares the prescribed element size at damaged nodes with the target of each field."""

    def __init__(self, space, layers, refinement):
        self.comm = space.mesh.comm
        self.boundaries = np.cumsum([n + 1 for n in layers])[:-1]
        self.prescribed = refinement.prescribed(space.tabulate_dof_coordinates()[:, :2])
        self.targets = refinement.fibre_size, refinement.matrix_size, refinement.matrix_size

    def ratios(self, damage):
        """Largest ratio for the fields f, n and s."""
        levels = np.split(damage.reshape(len(self.prescribed), -1), self.boundaries, axis=1)
        local = np.array([np.max(self.prescribed[field.max(axis=1) > .05], initial=0.) / target
                          for field, target in zip(levels, self.targets)])
        self.comm.Allreduce(MPI.IN_PLACE, local, op=MPI.MAX)
        return local

    def bands_to_widen(self, damage):
        """`fibre` or `matrix`, for the fields that have left the refined zone."""
        fibre, opening, sliding = self.ratios(damage) > LIMIT
        return [name for name, outside in (("fibre", fibre), ("matrix", opening or sliding)) if outside]


def rows_for_replay(folder, toughnesses, thickness):
    """Openings of the first attempt without its last state, which had left the refined zone.

    All openings until the crack has grown by 0.1 mm are selected, then every third one and the last.
    """
    rows = read_rows(folder / "history.csv")[:-1]
    lengths = [crack_length(row, toughnesses, thickness) for row in rows]
    first = next((i for i, length in enumerate(lengths) if length > .1), len(rows) - 1)
    return [{"opening": float(row["load"]), "reaction": float(row["reaction"]), "crack_length": length,
             "selected": i <= first or (i - first) % 3 == 0 or i == len(rows) - 1}
            for i, (row, length) in enumerate(zip(rows, lengths))]


def current_attempt(case, output, comm, mesh):
    """The case with the changes of its last restart from zero, if there was one."""
    plan = output / "restart.json"
    if plan.is_file():
        return {**case, **json.loads(plan.read_text())}, output, comm, None
    return case.copy(), output, comm, mesh


def run_with_restarts(attempt, case, output, comm, mesh=None):
    """Run `attempt(case, output, comm, mesh)`; repeat it from zero while it returns bands that must be wider.

    The earlier attempt is kept in `attempt_1`. A given mesh belongs to the first attempt.
    """
    plan = output / "restart.json"
    case, output, comm, mesh = current_attempt(case, output, comm, mesh)
    while bands := attempt(case, output, comm, mesh):
        scales = {"matrix": 1, "fibre": 1, **case.get("band_scales", {})}
        wider = {name: min(WIDEST_BAND, 2 * scale) if name in bands else scale for name, scale in scales.items()}
        if wider == scales:
            if comm.rank == 0:
                write_json(output / "status.json", {**json.loads((output / "status.json").read_text()),
                                                    "status": "stopped_refinement",
                                                    "reason": "The bands already have twice their original width"})
            break
        mesh = None
        if comm.rank == 0:
            number = len(list(output.glob("attempt_*"))) + 1
            archive = output / f"attempt_{number}"
            children = [child for child in output.iterdir() if not child.name.startswith("attempt_")]
            archive.mkdir()
            for child in children:
                child.rename(archive / child.name)
            changes = {"band_scales": wider}
            if case.get("replay_after_restart"):
                from .material import case_fracture, case_ply

                toughnesses = case_fracture(case, case_ply(case)).toughnesses
                write_json(output / "replay_openings.json", rows_for_replay(archive, toughnesses, case["thickness"]))
                changes["replay_openings"] = str(output / "replay_openings.json")
            write_json(plan, changes)
            print(f"A crack has left the refined zone. Restart from zero with the bands {wider}.", flush=True)
        comm.barrier()
        case.update(json.loads(plan.read_text()))
