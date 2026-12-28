"""Keep the state of a failed displacement solve for a later diagnosis. The run itself is unchanged.

Each failed solve gives one folder `failed_states/<increment>_<alternation>` with one file for each process
(`motion_start`: displacement and tilts at the start of the solve, `motion_end`: at its end, `damage`) and
`state.json` with the opening, the load factors and the reason.
"""

import numpy as np

from .output import write_json


class FailedStates:
    def __init__(self, problem, root):
        self.problem, self.root, self.comm = problem, root / "failed_states", problem.comm
        self.start = None

    def before(self):
        problem = self.problem
        self.start = problem.motion.x.array.copy(), float(problem.factor)

    def save(self, increment, trial, alternation, reason, damage):
        problem, (start, factor) = self.problem, self.start
        folder = self.root / f"{increment:08d}_{alternation:05d}"
        if self.comm.rank == 0:
            count = len(list(self.root.glob(folder.name + "*")))
            folder = folder.with_name(f"{folder.name}_{count + 1}") if count else folder
            folder.mkdir(parents=True)
        folder = self.comm.bcast(folder, root=0)
        np.savez_compressed(folder / f"rank_{self.comm.rank:04d}.npz", motion_start=start,
                            motion_end=problem.motion.x.array, damage=damage.fields.damage.x.array)
        if self.comm.rank == 0:
            write_json(folder / "state.json", {
                "increment": increment, "opening": trial, "alternation": alternation, "reason": reason,
                "load_factor_start": factor, "load_factor_end": float(problem.factor), "nprocs": self.comm.size})
            print(f"The state of the failed displacement solve is kept in {folder.name}.", flush=True)
