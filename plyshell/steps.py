"""Choice of the increments and the loop over increments and alternations (Sections 4.4 and 4.5)."""

import csv
from dataclasses import dataclass
from math import inf, nextafter

from mpi4py import MPI
import numpy as np
from petsc4py import PETSc

from .damage import AndersonMixing


@dataclass(frozen=True)
class Step:
    """An accepted increment. `load` is the prescribed quantity: the opening, or the load in elastic studies."""

    number: int
    load: float
    increment: float
    next_increment: float
    alternations: int
    newton_iterations: int
    damage_iterations: int


@dataclass(frozen=True)
class Outcome:
    status: str
    step: int
    load: float
    reason: str


class StructuralSteps:
    """Increments of the fracture studies (Section 4.5).

    On the loading branch an increment that has not converged after `early_limit` alternations is rejected, unless
    the expected change of the load is at most `fraction`. During crack growth the increments aim at `advance`
    (mm) of crack length; an advance above 1 mm returns to 1 mm once the load is below 0.35 of its maximum.

    `coarse()` sets a fraction of 2 % for a long stable rise. A larger increment may then use up to 1000
    alternations while the potential settles, and the first fall of the load by more than 1 % within an increment
    returns to the last accepted state and to the fine fraction for the rest of the run.
    """

    SETTLING_LIMIT = 1000

    def __init__(self, base, points=(), *, fraction=0.005, advance=1.0, rejected_openings=(), regrow=False):
        self.base = base
        self.fine_fraction = self.fraction = fraction
        self.advance = advance
        self.low_advance = min(1.0, advance)
        self.regrow = regrow
        self.previous = self.latest = (0.0, 0.0, 0.0)
        self.peak = 0.0
        self.rejected_openings = set(rejected_openings)
        self.early_limit = 30
        self.is_coarse = False
        for point in points:
            self.previous, self.latest = self.latest, point
            self.peak = max(self.peak, point[1])

    @property
    def loading(self):
        return self.latest[1] >= self.peak

    @property
    def resolution(self):
        """Increment for which the load is expected to change by `fraction`."""
        opening, force, _ = self.latest
        old_opening, old_force, _ = self.previous
        difference = abs(force - old_force)
        if opening <= old_opening:
            return self.base
        if not difference:
            return inf if force > 0 else self.base
        return max(self.base, self.fraction * force * (opening - old_opening) / difference)

    def target(self, opening, increment, limit=inf):
        trial = min(limit, opening + increment)
        rejected_ahead = min((x for x in self.rejected_openings if x > opening), default=None)
        if self.loading and rejected_ahead is not None:
            ceiling = max((opening + rejected_ahead) / 2, opening + self.resolution)
            trial = min(trial, ceiling)
        while trial in self.rejected_openings and trial > opening:
            trial = nextafter(trial, opening)
        return trial

    def coarse(self):
        self.fraction, self.early_limit, self.is_coarse = 0.02, 400, True

    def fine(self):
        self.fraction, self.early_limit, self.is_coarse = self.fine_fraction, 30, False

    def beyond_resolution(self, increment):
        # The increment is a difference of openings and carries their rounding, so a step of exactly the
        # resolution needs a tolerance.
        return self.loading and increment > self.resolution * (1 + 1e-9)

    def settling_check(self, increment, alternations):
        """Coarse steps: due at 400 alternations and then every 100."""
        return (self.is_coarse and alternations >= self.early_limit and alternations % 100 == 0
                and self.beyond_resolution(increment))

    def early_rejection(self, increment, alternations):
        return not self.is_coarse and alternations >= self.early_limit and self.beyond_resolution(increment)

    def jumped(self, reaction):
        return self.is_coarse and reaction is not None and reaction < .99 * self.latest[1]

    def reject(self, opening, increment, failed=False):
        """The next increment, or None. After a failed solve the increments may be halved down to the first one."""
        floor = self.resolution if self.loading and not failed else self.base
        self.rejected_openings.add(opening)
        if increment <= floor * (1 + 1e-9):
            return None
        return max(floor, increment / 2)

    def accept(self, opening, force, crack, increment, alternations, damage_change):
        """The next increment after an accepted state with this load, crack length and change of the crack fields."""
        growth = crack - self.latest[2]
        self.previous, self.latest = self.latest, (opening, force, crack)
        self.peak = max(self.peak, force)
        if self.loading:
            if self.regrow and increment < self.resolution:
                return min(2 * increment, self.resolution)
            factor = 2 if alternations <= 10 and damage_change <= 0.2 else 1
            return min(256 * self.base, factor * increment)
        advance = self.advance if self.advance <= 1 or force >= .35 * self.peak else self.low_advance
        ratio = advance / growth if growth > 0 else 2
        return min(max(256 * self.base, 0.05 * opening),
                   max(self.base, increment * min(2, max(0.5, ratio))))


class Replay:
    """After a restart from zero on a wider mesh: repeat selected openings of the first attempt.

    `rows` holds the openings, loads and crack lengths of the first attempt; the rows marked `selected` are
    repeated. A load that differs by more than 0.5 % makes the replay use every opening; a second difference ends
    it, and the usual choice of increments continues.
    """

    def __init__(self, rows, log):
        self.rows = {row["opening"]: row for row in rows}
        self.log = log
        events = []
        if log.is_file():
            with log.open(newline="") as stream:
                events = list(csv.DictReader(stream))
        self.dense = any(row["event"] == "load_differs" for row in events)
        self.abandoned = any(row["event"] == "replay_ended" for row in events)
        self.rank = 0
        failures = [float(row["opening"]) for row in events if row["event"] == "solve_failed"]
        self.retry_before = max(failures, default=None)

    def next(self, load):
        if self.abandoned:
            return None
        return next((opening for opening, row in self.rows.items() if opening > load and (
            self.dense or row["selected"] or self.retry_before is not None and opening <= self.retry_before)), None)

    def _write(self, *row):
        if self.rank == 0:
            exists = self.log.is_file()
            with self.log.open("a", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                if not exists:
                    writer.writerow(("opening", "reaction", "reference_reaction", "relative_error", "crack_length",
                                     "reference_crack_length", "event"))
                writer.writerow(row)

    def record(self, opening, reaction, crack_length, event, rank):
        self.rank = rank
        reference = self.rows[opening]
        old = reference["reaction"]
        error = abs(reaction - old) / abs(old) if old and reaction is not None else None
        if event == "accepted" and error is not None and error > .005:
            event = "load_differs"
        self._write(opening, reaction, old, error, crack_length, reference["crack_length"], event)
        return event

    def retry(self, load, opening, event):
        skipped = any(load < value < opening for value in self.rows)
        if event == "load_differs":
            if self.dense or not skipped:
                self.abandoned = True
                reference = self.rows.get(load, {})
                self._write(load, None, reference.get("reaction"), None, None, reference.get("crack_length"), "replay_ended")
            self.dense = True
            return True
        if not skipped:
            return False
        self.retry_before = opening
        return True


def solve_steps(motion, damage, *, update_load, record, stop, target, base_increment, maximum_increment,
                initial_step=0, initial_load=0, next_increment=None, peak_passed=None, reference_openings=(),
                fixed_increment=None, structural=None, measure=None, journal=None, extrapolation=None, inexact=False,
                replay=None, on_reject=None, on_jump=None):
    """Load increments with alternate minimisation, until `stop` is true or `target` is reached.

    Each increment starts from the last accepted state and is accepted by Eq. (32); a rejected increment restores
    both fields and is repeated with a smaller step. `record(step)` writes an accepted state.

    Without `structural` the increment doubles after at most 10 alternations and is halved after a failure; close
    to the elastic estimate of the largest load it is at most half the base increment. With `structural` the
    increments follow `StructuralSteps`, `measure()` returns load and crack length, the crack fields are
    extrapolated between alternations, and `journal` records every alternation. `inexact` uses one Newton step
    per alternation while the crack fields still change by more than 1e-2. `reference_openings` prescribes all
    openings.
    """
    minimum = base_increment / 64
    increment = base_increment if next_increment is None else next_increment
    step, load = initial_step, initial_load
    comm = motion.comm
    limit = 5000 if structural is not None else 1000
    plate = getattr(motion, "plate", None)
    failed_states = getattr(motion, "failed_states", None)
    if reference_openings:
        target = reference_openings[-1]
    if not 0 < base_increment <= maximum_increment:
        raise ValueError("The base increment must be positive and at most the maximum")
    while load < target:
        # --- opening of this increment
        replay_opening = replay.next(load) if replay is not None else None
        saved = journal.pending(step, load) if journal is not None else None
        if saved is not None:
            trial = saved["trial"]
            if (not load < trial <= target or (reference_openings and trial != reference_openings[step])
                    or (replay_opening is not None and trial != replay_opening)):
                raise ValueError("The saved alternation belongs to another opening")
        elif reference_openings:
            trial = reference_openings[step]
        elif replay_opening is not None:
            trial = replay_opening
        elif structural is not None:
            trial = structural.target(load, increment, target)
            if trial <= load:
                return Outcome("stopped_unconverged", step, load, "All larger openings have been rejected")
        else:
            if peak_passed is not None and not peak_passed() and load + increment >= np.sqrt(0.9) * 200 * base_increment:
                increment = min(increment, base_increment / 2)
            trial = min(target, load + increment)
            if target - trial <= 8 * np.spacing(target):
                trial = target
        free = structural is not None and not reference_openings and replay_opening is None

        # --- start of the increment
        control = motion.snapshot_control()
        update_load(trial)
        old_motion = motion.motion.x.array.copy()
        old_damage = None
        if damage is not None:
            damage.set_previous()
            old_damage = damage.fields.damage.x.array.copy()
        # A large step on the loading branch is rejected early, so extrapolation along the crack growth is kept for
        # the increments that are carried to convergence.
        use_growth = extrapolation is not None and (not free or not structural.beyond_resolution(trial - load))
        if saved is not None:
            use_growth = saved.get("growth", False)
        mixer = None
        if structural is not None and damage is not None:
            mixer = extrapolation(damage) if use_growth else AndersonMixing(damage)
        if plate is not None:
            plate.flatten()
        residual_start = saved["residual_start"] if saved is not None else motion.residual_norm()
        change = 0.
        newton_iterations = damage_iterations = 0
        j = 0
        reason = f"Alternate minimisation exceeded {limit} alternations"
        converged = finished = damage_failed = early_rejected = jumped = False
        if saved is not None:
            journal.restore(saved, motion, damage, mixer, old_motion, old_damage)
            j, change = saved["j"], saved["change"]
            newton_iterations, damage_iterations = saved["newton_iterations"], saved["damage_iterations"]
            finished, converged, reason = saved["finished"], saved["converged"], saved["reason"]
            early_rejected, jumped = saved["early_rejected"], saved["jumped"]

        def save(finished):
            journal.save({"step": step, "load": load, "trial": trial, "j": j, "change": float(change),
                          "newton_iterations": newton_iterations, "damage_iterations": damage_iterations,
                          "residual_start": float(residual_start), "finished": finished, "converged": converged,
                          "early_rejected": early_rejected, "jumped": jumped, "reason": reason},
                         motion, damage, mixer, old_motion, old_damage)

        # --- alternations
        for j in range(j + 1, (j if finished else limit) + 1):
            if journal is not None:
                journal.begin()
            solve_error = None
            if failed_states is not None:
                failed_states.before()
            shortened = inexact and change > 1e-2
            try:
                ok, newton = motion.solve(inexact=True) if shortened else motion.solve()
            except PETSc.Error as error:
                ok, newton = False, 0
                solve_error = f"PETSc error {error.ierr} in the displacement solve"
            if not ok and failed_states is not None and damage is not None:
                failed_states.save(step + 1, trial, j, solve_error or motion.failure_reason, damage)
            if not ok and plate is not None and solve_error is None:
                ok, extra = plate.repeat(step + 1, trial, j, motion.failure_reason)
                newton += extra
            newton_iterations += newton
            if not ok:
                if mixer is not None and mixer.recover(motion):
                    if journal is not None:
                        journal.record(step + 1, trial, j, change, newton, None, None, mixer, damage, failure="recovered")
                        if j % 50 == 0:
                            save(False)
                    continue
                failure = (solve_error or getattr(motion, "failure_reason", "")
                           or f"Newton's method stopped with PETSc reason {motion.snes.getConvergedReason()}")
                if solve_error is None and journal is not None and getattr(motion, "newton_fallback", False):
                    ok, extra = journal.fallback(step + 1, trial, j, failure, motion, damage)
                    newton += extra
                    newton_iterations += extra
                if not ok:
                    reason = failure
                    if journal is not None:
                        journal.record(step + 1, trial, j, None, newton, None, None, mixer, damage, failure=reason)
                    break
            change = 0.
            consistent = True
            kept = None
            count = 0
            if damage is not None:
                field = damage.fields.damage
                previous = field.x.array.copy()
                try:
                    ok, count = damage.solve()
                    failure = None if ok else f"The crack-field solve stopped with PETSc reason {damage.tao.getConvergedReason()}"
                except PETSc.Error as error:
                    ok, count, failure = False, 0, f"PETSc error {error.ierr} in the crack-field solve"
                damage_iterations += count
                if not ok:
                    reason = failure
                    damage_failed = True
                    if journal is not None:
                        journal.record(step + 1, trial, j, None, newton, count, None, mixer, damage, failure=reason)
                    break
                local = np.max(np.abs(field.x.array - previous), initial=0)
                change = comm.allreduce(local, op=MPI.MAX)
                tested_mix = mixer is not None and mixer.fallback is not None
                consistent = mixer is None or mixer.observe(previous[:mixer.owned], motion)
                kept = consistent if tested_mix else None
            # Eq. (32)
            if (consistent and not shortened and change <= 1e-4 and motion.residual_norm() <= 1e-8 * residual_start
                    and (damage is None or damage.certified())):
                converged = finished = True
            elif free and structural.early_rejection(trial - load, j):
                reason = f"No convergence of a large increment within {structural.early_limit} alternations"
                early_rejected = finished = True
            elif consistent and damage is None and newton == 0:
                # Without crack fields, further solves from this unchanged state take zero steps.
                reason = "The elastic residual stays above the relative limit"
                finished = True
            if journal is not None:
                reaction = journal.record(step + 1, trial, j, change, newton, count, kept, mixer, damage)
                if structural is not None and structural.jumped(reaction):
                    reason = "The load fell by more than 1 % within a coarse increment"
                    converged, finished, jumped = False, True, True
                if (not finished and free and structural.settling_check(trial - load, j)
                        and (j >= structural.SETTLING_LIMIT or not journal.settling(step + 1, trial, j))):
                    reason = f"The potential of a coarse increment does not settle after {j} alternations"
                    early_rejected = finished = True
            if not finished and consistent and mixer is not None:
                mixer.mix(motion)
            if journal is not None and j % 50 == 0:
                save(finished)
            if finished:
                break

        replay_event = None
        if replay_opening is not None:
            force, crack = measure() if converged else (None, None)
            replay_event = replay.record(trial, force, crack, "accepted" if converged else "solve_failed", comm.rank)
            if replay_event == "load_differs":
                converged = False
                reason = "The load differs from the first attempt by more than 0.5 %"

        # --- rejected increment: back to the last accepted state
        if not converged:
            if comm.rank == 0:
                print(f"Load step {trial:.12g} rejected. {reason}.", flush=True)
            motion.motion.x.array[:] = old_motion
            if damage is not None:
                damage.fields.damage.x.array[:] = old_damage
            motion.restore_control(control)
            update_load(load)
            if journal is not None:
                journal.clear()
            if replay_event is not None:
                if replay.retry(load, trial, replay_event):
                    if replay.abandoned and comm.rank == 0:
                        print(f"The replay of the first attempt ends at opening {load:.12g}.", flush=True)
                    continue
                return Outcome("stopped_unconverged", step, load, f"The replayed opening {trial:.12g} failed. {reason}")
            if reference_openings:
                return Outcome("stopped_unconverged", step, load, f"The prescribed increment {step + 1} failed. {reason}")
            if structural is not None:
                if jumped:
                    structural.fine()
                    if on_jump is not None:
                        on_jump(trial)
                    structural.reject(trial, trial - load)
                    increment = structural.resolution
                else:
                    increment = structural.reject(trial, trial - load, failed=not early_rejected)
                if on_reject is not None:
                    on_reject(structural.rejected_openings)
                if damage_failed or increment is None:
                    return Outcome("stopped_unconverged", step, load, reason)
                continue
            if damage_failed or trial - load <= minimum or increment <= minimum:
                return Outcome("stopped_unconverged", step, load, reason)
            increment = max(minimum, (trial - load) / 2)
            continue

        # --- accepted increment
        actual = trial - load
        next_size = actual
        if reference_openings and step + 1 < len(reference_openings):
            next_size = reference_openings[step + 1] - trial
        elif structural is not None:
            delta = 0.
            if damage is not None:
                local = np.max(np.abs(damage.fields.damage.x.array - old_damage), initial=0.)
                delta = comm.allreduce(local, op=MPI.MAX)
            force, crack = measure()
            next_size = structural.accept(trial, force, crack, actual, j, delta)
        elif not reference_openings and j <= 10:
            next_size = min(maximum_increment, 2 * actual)
        if fixed_increment is not None and (fixed := fixed_increment()) is not None:
            next_size = fixed
        step, load, increment = step + 1, trial, next_size
        current = Step(step, load, actual, increment, j, newton_iterations, damage_iterations)
        record(current)
        if journal is not None:
            journal.clear()
        if stop(current):
            return Outcome("completed", step, load, "End condition of the study reached")
    return Outcome("completed", step, load, "Target load reached")
