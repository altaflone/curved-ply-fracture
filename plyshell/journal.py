"""Log of the alternations and restart inside an increment."""

import csv
import json
from time import perf_counter

from dolfinx.fem import assemble_scalar as assemble_local
from mpi4py import MPI
import numpy as np

from .crack_energy import level_groups
from .output import write_json


class AlternationJournal:
    """Writes one line of `alternations.csv` for each alternation and the present iterate every 50 alternations.

    The iterate holds both fields, the last accepted state and the history of the extrapolation, so that a run
    that was interrupted continues with the next alternation. Two folders are used in turn, and the older one is
    removed after the newer one is complete.
    """

    def __init__(self, writer, reaction):
        self.writer = writer
        self.comm = writer.comm
        self.reaction = reaction
        self.log = writer.root / "alternations.csv"
        self.index = writer.root / "alternation_checkpoint.json"
        self.started = 0.

    def _root(self, action):
        result, error = None, None
        if self.comm.rank == 0:
            try:
                result = action()
            except (OSError, ValueError, TypeError) as exc:
                error = str(exc)
        result, error = self.comm.bcast((result, error), root=0)
        if error is not None:
            raise RuntimeError(f"The log of the alternations could not be read or written: {error}")
        return result

    def begin(self):
        self.started = perf_counter()

    def record(self, step, trial, j, change, newton, damage_iterations, kept, mixer, damage, failure=None):
        """Write the line of an alternation and return the load."""
        reaction = potential = None
        energies = (None,) * 3
        if failure is None:
            reaction = self.reaction()
            potential = self.comm.allreduce(assemble_local(damage.objective), op=MPI.SUM)
            local = [assemble_local(form) for form in self.writer.crack]
            energies = self.comm.allreduce(np.array([sum(group) for group in
                                                    level_groups(local, self.writer.fields.layers)]), op=MPI.SUM)

        def append():
            values = {"increment": step, "opening": trial, "alternation": j, "max_damage_change": change,
                      "newton_iterations": newton, "damage_iterations": damage_iterations, "reaction": reaction,
                      "total_potential": potential,
                      **dict(zip(("crack_energy_f", "crack_energy_n", "crack_energy_s"), energies)),
                      "mixture_kept": kept, "extrapolation_resumed": mixer.resumptions,
                      "seconds": perf_counter() - self.started, "outcome": failure or "completed"}
            new = not self.log.is_file()
            with self.log.open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=values, lineterminator="\n")
                if new:
                    writer.writeheader()
                writer.writerow(values)

        self._root(append)
        return reaction

    def _potentials(self, step, trial):
        """Total potential after each alternation of one increment."""
        if not self.log.is_file():
            return {}
        with self.log.open(newline="") as stream:
            return {int(row["alternation"]): float(row["total_potential"]) for row in csv.DictReader(stream)
                    if int(row["increment"]) == step and float(row["opening"]) == trial and row["total_potential"]}

    def fallback(self, step, trial, j, failure, motion, damage):
        """The second Newton method after a failed solve. Its result must not raise the total potential."""
        before = self._root(lambda: next(reversed(self._potentials(step, trial).values()), None))
        result = motion.fallback_solve()
        after = None
        accepted = result["converged"]
        if accepted:
            after = self.comm.allreduce(assemble_local(damage.objective), op=MPI.SUM)
            if before is not None and not after <= before + 1e-10 * abs(before):
                accepted = False
                result["reason"] = "the total potential is higher than in the last converged state"
        entry = {"increment": step, "opening": trial, "alternation": j, "accepted": accepted, "failure_before": failure,
                 "potential_before": before, "potential_after": after, **result}

        def append():
            with (self.writer.root / "newton_fallback.jsonl").open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
            print(f"Newton fallback at opening {trial:.12g}, alternation {j}: {'accepted' if accepted else 'failed'}, "
                  f"{result['reason']}.", flush=True)

        self._root(append)
        return accepted, result["iterations"]

    def settling(self, step, trial, j):
        """The total potential fell over the last 100 alternations, and by less than over the 100 before."""
        def decide():
            values = self._potentials(step, trial)
            levels = [values[max(number for number in values if number <= limit)] for limit in (j - 200, j - 100, j)]
            falls = levels[0] - levels[1], levels[1] - levels[2]
            return 0 < falls[1] < falls[0]

        return self._root(decide)

    def _metadata(self):
        return self._root(lambda: json.loads(self.index.read_text()) if self.index.is_file() else None)

    def _directory(self, slot):
        return self.writer.root / f"alternation_checkpoint_{slot}"

    def _remove(self, slot):
        directory = self._directory(slot)
        for path in directory.glob("rank_*.npz*"):
            path.unlink()
        if directory.is_dir():
            directory.rmdir()

    def save(self, state, motion, damage, mixer, old_motion, old_damage):
        previous = self._metadata()
        slot = 0 if previous is None else 1 - previous["slot"]
        directory = self._directory(slot)
        self._root(lambda: directory.mkdir(exist_ok=True))
        state = {**state, "slot": slot, "nprocs": self.comm.size, "motion_control": motion.snapshot_control(),
                 "predict": motion.predict}
        phase = damage.fields.damage
        arrays = {"accepted_motion": old_motion, "accepted_damage": old_damage,
                  "motion": motion.motion.x.array, "damage": phase.x.array}
        anderson = getattr(mixer, "anderson", mixer)
        if anderson is not mixer:
            state.update(growth=True, growth_factor=float(mixer.factor), growth_near=bool(mixer.near),
                         resumed=bool(mixer.resumed), resumptions=int(mixer.resumptions))
            if mixer.previous is not None:
                arrays["growth_previous"] = mixer.previous
            if mixer.saved is not None:
                plain, displacement, control = mixer.saved
                arrays.update(growth_saved_plain=plain, growth_saved_motion=displacement)
                state["growth_saved_control"] = control
        for i, (before, after) in enumerate(anderson.history):
            arrays[f"input_{i}"] = before
            arrays[f"output_{i}"] = after
        state["mixer_entries"] = len(anderson.history)
        if anderson.fallback is not None:
            norm, plain, displacement, control = anderson.fallback
            arrays.update(plain=plain, fallback_motion=displacement)
            state.update(fallback_norm=norm, fallback_control=control)
        path = directory / f"rank_{self.comm.rank:04d}.npz"
        temp = path.with_suffix(".npz.tmp")
        error = None
        try:
            with temp.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            temp.replace(path)
        except (OSError, ValueError) as exc:
            error = str(exc)
        if errors := [msg for msg in self.comm.allgather(error) if msg is not None]:
            raise RuntimeError(f"The iterate could not be saved: {errors[0]}")

        def commit():
            write_json(self.index, {**state, "log_bytes": self.log.stat().st_size})
            if previous is not None:
                self._remove(previous["slot"])

        self._root(commit)

    def restore(self, state, motion, damage, mixer, old_motion, old_damage):
        phase = damage.fields.damage
        anderson = getattr(mixer, "anderson", mixer)
        path = self._directory(state["slot"]) / f"rank_{self.comm.rank:04d}.npz"
        error = None
        try:
            with np.load(path, allow_pickle=False) as arrays:
                if (not np.array_equal(arrays["accepted_motion"], old_motion)
                        or not np.array_equal(arrays["accepted_damage"], old_damage)):
                    raise ValueError("it does not belong to the last accepted state")
                motion.motion.x.array[:] = arrays["motion"]
                phase.x.array[:] = arrays["damage"]
                anderson.history.extend((arrays[f"input_{i}"], arrays[f"output_{i}"])
                                        for i in range(state["mixer_entries"]))
                if "fallback_norm" in state:
                    anderson.fallback = (state["fallback_norm"], arrays["plain"], arrays["fallback_motion"],
                                         state["fallback_control"])
                if state.get("growth"):
                    mixer.previous = arrays["growth_previous"] if "growth_previous" in arrays else None
                    mixer.factor, mixer.near = state["growth_factor"], state["growth_near"]
                    mixer.resumed, mixer.resumptions = state["resumed"], state["resumptions"]
                    mixer.saved = (arrays["growth_saved_plain"], arrays["growth_saved_motion"],
                                   state["growth_saved_control"]) if "growth_saved_control" in state else None
        except (OSError, ValueError, KeyError) as exc:
            error = str(exc)
        if errors := [msg for msg in self.comm.allgather(error) if msg is not None]:
            raise RuntimeError(f"The iterate could not be restored: {errors[0]}")
        motion.restore_control(state["motion_control"])
        motion.predict = state["predict"]
        motion.motion.x.scatter_forward()
        phase.x.scatter_forward()

        def truncate():
            with self.log.open("r+b") as stream:
                if stream.seek(0, 2) < state["log_bytes"]:
                    raise ValueError("alternations.csv is shorter than at the saved iterate")
                stream.truncate(state["log_bytes"])

        self._root(truncate)

    def pending(self, step, load):
        """The saved iterate of the increment after this accepted state, if there is one for this number of processes."""
        state = self._metadata()
        if state is not None and (state["step"], state["load"], state["nprocs"]) != (step, load, self.comm.size):
            self.clear()
            return None
        return state

    def clear(self):
        def discard():
            if self.index.is_file():
                state = json.loads(self.index.read_text())
                self.index.unlink()
                self._remove(state["slot"])

        self._root(discard)
