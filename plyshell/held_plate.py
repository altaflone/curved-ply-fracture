"""Repeat a failed displacement solve of a flat ply with the ply held in its plane.

A thin ply in tension can buckle beside a long open crack. Holding means u_z = 0 and zero tilts everywhere. After
a failed solve, the in-plane and out-of-plane parts of its Newton corrections are written to `held_plate.jsonl` and
the solve is repeated from the same start with the ply held. If the repeat converges, the ply stays held for the rest
of the run; otherwise the state of the failed solve is put back and the run goes on as without this module.
"""

import json

from mpi4py import MPI
from petsc4py import PETSc
import numpy as np

from .loads import component_bc


PARTS = {"in_plane": ((0, 0), (0, 1)), "u_z": ((0, 2),), "tilts": ((1, 0), (1, 1))}


class HeldPlate:
    def __init__(self, problem, root):
        self.problem, self.comm = problem, problem.comm
        self.log = root / "held_plate.jsonl"
        motion = problem.motion
        topology = motion.function_space.mesh.topology
        topology.create_connectivity(topology.dim, topology.dim)
        index_map = topology.index_map(topology.dim)
        cells = np.arange(index_map.size_local + index_map.num_ghosts, dtype=np.int32)
        conditions = {name: [component_bc(motion, field, c, topology.dim, cells)[0] for field, c in components]
                      for name, components in PARTS.items()}
        self.owned = {}
        for name, bcs in conditions.items():
            pairs = [bc.dof_indices() for bc in bcs]
            self.owned[name] = np.concatenate([dofs[:count] for dofs, count in pairs])
        self.conditions = (*conditions["u_z"], *conditions["tilts"])
        self.dofs = np.concatenate([bc.dof_indices()[0] for bc in self.conditions])
        self.owned_held = np.concatenate([self.owned["u_z"], self.owned["tilts"]])
        self.free = problem.bcs
        self.held = False
        self.start = None
        self.trail = []

    def continue_run(self):
        """After a restart: hold the ply if a repeat had converged before."""
        def read():
            return self.log.is_file() and any(json.loads(line)["held_converged"] for line in self.log.read_text().splitlines())

        if self.comm.bcast(read() if self.comm.rank == 0 else None, root=0):
            self.hold()

    def hold(self):
        self.held = True
        self.problem.bcs = (*self.free, *self.conditions)
        self.flatten()
        self.clean(self.problem.reference)

    def release(self):
        self.held = False
        self.problem.bcs = self.free

    def flatten(self):
        if self.held:
            self.problem.motion.x.array[self.dofs] = 0.

    def clean(self, vector):
        """Set the held entries of a correction to zero; the iterative solver returns about 1e-20 there."""
        if self.held:
            vector.array[self.owned_held] = 0.

    def begin(self):
        """Called at the start of every displacement solve."""
        self.flatten()
        if not self.held:
            problem = self.problem
            self.start = problem.motion.x.array.copy(), problem.factor, problem.predict
        self.trail = []

    def split(self, vector):
        """Euclidean norm and largest entry of the in-plane, u_z and tilt parts of a vector."""
        values = vector.array_r
        parts = [values[dofs] for dofs in self.owned.values()]
        squares = np.array([part @ part for part in parts])
        largest = np.array([np.max(np.abs(part), initial=0.) for part in parts])
        self.comm.Allreduce(MPI.IN_PLACE, squares, op=MPI.SUM)
        self.comm.Allreduce(MPI.IN_PLACE, largest, op=MPI.MAX)
        return {name: [float(np.sqrt(square)), float(top)] for name, square, top in zip(self.owned, squares, largest)}

    def observe(self, iteration, residual, correction, scale=None):
        """Called with every Newton correction, and again with the accepted step length."""
        self.clean(correction)
        if scale is not None:
            self.trail[-1]["accepted_scale"] = scale
            return
        self.trail.append({"iteration": iteration, "residual": float(residual),
                           "correction_parts": self.split(correction), "accepted_scale": None})

    def repeat(self, increment, trial, alternation, failure):
        """Repeat a failed solve with the ply held. Returns success and the number of Newton steps."""
        problem = self.problem
        if self.held or self.start is None:
            return False, 0
        failed = problem.motion.x.array.copy(), problem.factor, problem.predict
        entry = {"increment": increment, "opening": trial, "alternation": alternation, "failure": failure, "free": self.trail}
        self._put(*self.start)
        self.hold()
        try:
            converged, iterations = problem.solve()
        except PETSc.Error as error:
            converged, iterations = False, 0
            problem.failure_reason = f"PETSc error {error.ierr}"
        entry.update(held=self.trail, held_converged=bool(converged), held_iterations=iterations,
                     held_failure=None if converged else problem.failure_reason)
        if converged:
            problem.motion.x.scatter_forward()
        else:
            self.release()
            self._put(*failed)
            problem.failure_reason = failure
        if self.comm.rank == 0:
            with self.log.open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
        return bool(converged), iterations

    def _put(self, array, factor, predict):
        motion = self.problem.motion
        motion.x.array[:] = array
        motion.x.scatter_forward()
        self.problem.apply_factor(factor)
        self.problem.predict = predict
