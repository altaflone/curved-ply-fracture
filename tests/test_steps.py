"""Choice of the increments and the loop of alternate minimisation (Sections 4.4 and 4.5)."""

import csv
from math import exp, isclose
from types import SimpleNamespace

from mpi4py import MPI
import numpy as np
import pytest

from plyshell.journal import AlternationJournal
from plyshell.output import read_rows
from plyshell.steps import Replay, StructuralSteps, solve_steps

LOADING = [(.01, 100., 0.), (.02, 101., 0.)]


# --- StructuralSteps ---------------------------------------------------------------------------------------------


def test_a_fall_of_the_load_ends_the_loading_branch():
    steps = StructuralSteps(.001, [(.01, 100, 0), (.02, 200, 0)])
    assert steps.resolution == pytest.approx(.001)
    assert not steps.early_rejection(.001, 500)
    assert steps.accept(.021, 160, 2, .001, 450, 1) == pytest.approx(.001)
    assert steps.peak == 200 and not steps.loading
    steps.accept(.025, 210, 3, .004, 8, .1)
    assert steps.loading and steps.peak == 210


def test_a_rejected_opening_is_not_repeated():
    steps = StructuralSteps(.001, [(.01, 100, 0), (.02, 200, 0)])
    opening = steps.target(.02, .01)
    assert not steps.early_rejection(.01, 29) and steps.early_rejection(.01, 30)
    assert steps.reject(opening, .01) == pytest.approx(.005)
    assert steps.target(.02, .01) == pytest.approx(.025)
    assert steps.target(.029, .01) != opening


def test_rejected_openings_behind_the_accepted_state_do_not_limit_the_increment():
    steps = StructuralSteps(.001, [(.02, 200, 0), (.031, 310, 0)], rejected_openings=(.03, .04, .05))
    assert steps.target(.031, .03) == pytest.approx(.0355)
    steps.accept(.04, 400, 0, .009, 3, 0)
    assert steps.target(.04, .03) == pytest.approx(.045)
    steps.accept(.051, 510, 0, .011, 3, 0)
    assert steps.target(.051, .03) == pytest.approx(.081)


def test_crack_growth_of_one_millimetre_keeps_the_increment():
    steps = StructuralSteps(.001, [(.01, 200, 0), (.02, 180, 1)])
    increment = .01
    for index in range(3, 9):
        increment = steps.accept(index * .01, 200 - index * 10, index - 1, increment, 900, 1)
        assert increment == pytest.approx(.01)
    assert steps.accept(10, 110, 7.1, .4, 1000, 1) == pytest.approx(.5)
    assert steps.accept(10.5, 105, 10.1, .1, 1000, 1) == pytest.approx(.05)


def test_regrow_doubles_increments_below_the_resolution():
    steps = StructuralSteps(.0001, [(.99, 99, 0), (1., 100, 1.)], regrow=True)
    assert steps.accept(1.001, 100.1, 2., .001, 600, 1.) == pytest.approx(.002)
    assert steps.accept(1.005, 100.5, 3., .004, 600, 1.) == pytest.approx(.005025)


def test_a_failed_solve_halves_down_to_the_base_increment():
    steps = StructuralSteps(.001, [(.01, 199.9, 0), (.02, 200, 0)])
    resolution = steps.resolution
    assert resolution > .016 and steps.reject(.02 + resolution, resolution) is None
    increment, sizes = resolution, []
    while (retry := steps.reject(.02 + increment, increment, failed=True)) is not None:
        sizes.append(retry)
        increment = retry
    assert sizes[-1] == pytest.approx(.001)
    assert all(isclose(b, max(.001, a / 2)) for a, b in zip([resolution, *sizes], sizes))


def test_coarse_steps_and_the_jump_guard():
    fine, coarse = StructuralSteps(.0001, LOADING), StructuralSteps(.0001, LOADING)
    coarse.coarse()
    assert coarse.resolution == pytest.approx(4 * fine.resolution)
    large, small = 2 * coarse.resolution, .5 * coarse.resolution
    assert fine.early_rejection(large, 30)
    assert coarse.settling_check(large, 400) and coarse.settling_check(large, 500)
    assert not coarse.settling_check(large, 399) and not coarse.settling_check(large, 450)
    assert not coarse.settling_check(small, 400) and not coarse.early_rejection(large, 400)
    assert coarse.jumped(99.98) and not coarse.jumped(100.) and not fine.jumped(50.)
    coarse.fine()
    assert coarse.resolution == pytest.approx(fine.resolution)
    assert not coarse.jumped(50.) and not coarse.settling_check(large, 400) and coarse.early_rejection(large, 30)


def test_an_increment_of_the_resolution_is_never_rejected_early():
    """The increment is a difference of openings, whose rounding may exceed the resolution."""
    beyond = 0
    for k in range(200):
        steps = StructuralSteps(1e-4, [(.12993490, 7089.15, 0.), (.13411898432934157, 7196.19 + .1 * k, 0.)])
        steps.coarse()
        opening = steps.latest[0]
        increment = steps.target(opening, steps.resolution) - opening
        beyond += increment > steps.resolution
        assert not steps.beyond_resolution(increment)
    assert beyond > 20
    assert steps.beyond_resolution(1.001 * steps.resolution)


def test_a_crack_advance_of_three_millimetres():
    """An advance above 1 mm holds above 0.35 of the largest load only."""
    points = [(.01, 200., 0.), (.02, 180., 1.)]
    assert StructuralSteps(.0001, points, advance=3.).accept(.03, 150., 2., .01, 50, 1) == pytest.approx(.02)
    assert StructuralSteps(.0001, points, advance=3.).accept(.03, 60., 2., .01, 50, 1) == pytest.approx(.01)
    assert StructuralSteps(.0001, points).accept(.03, 150., 2., .01, 50, 1) == pytest.approx(.01)
    assert StructuralSteps(.0001, points, advance=.5).accept(.03, 150., 2., .01, 50, 1) == pytest.approx(.005)


# --- replay of the openings after a restart ----------------------------------------------------------------------


def rows(selected, count):
    return [{"opening": float(i), "reaction": 100., "crack_length": .2, "selected": i in selected} for i in range(1, count + 1)]


def test_a_failed_replay_uses_the_skipped_openings(tmp_path):
    data, log = rows((1, 4), 4), tmp_path / "replay.csv"
    replay = Replay(data, log)
    assert replay.next(1.) == 4.
    assert replay.record(4., None, None, "solve_failed", 0) == "solve_failed"
    assert replay.retry(1., 4., "solve_failed")
    assert replay.next(1.) == 2. and Replay(data, log).next(2.) == 3. and replay.next(4.) is None


def test_a_second_difference_of_the_load_ends_the_replay(tmp_path):
    data, log = rows((1, 4, 7), 7), tmp_path / "replay.csv"
    replay = Replay(data, log)
    assert replay.record(4., 100.4, .3, "accepted", 0) == "accepted"
    assert replay.record(4., 103., .3, "accepted", 0) == "load_differs"
    assert replay.retry(1., 4., "load_differs") and not replay.abandoned and replay.next(1.) == 2.
    assert Replay(data, log).next(4.) == 5.
    assert replay.record(2., 103., .3, "accepted", 0) == "load_differs"
    assert replay.retry(1., 2., "load_differs") and replay.abandoned
    assert replay.next(1.) is None and Replay(data, log).next(1.) is None
    assert read_rows(log)[-1]["event"] == "replay_ended"


# --- the loop, with simple stand-ins for the two solves ------------------------------------------------------------


class Motion:
    comm = MPI.COMM_SELF
    predict = True

    def __init__(self):
        self.motion = SimpleNamespace(x=SimpleNamespace(array=np.zeros(3)))
        self.residual = 1.

    def snapshot_control(self):
        return None

    def restore_control(self, control):
        pass

    def residual_norm(self):
        return self.residual

    def solve(self, inexact=False):
        self.residual = 0.
        return True, 1


class Damage:
    """The crack fields change in every alternation until number `end`."""

    comm = MPI.COMM_SELF

    def __init__(self, end=0):
        self.end, self.count = end, 0
        self.fields = SimpleNamespace(damage=SimpleNamespace(x=SimpleNamespace(array=np.zeros(3), scatter_forward=lambda: None)))
        self.lower = SimpleNamespace(array_r=np.zeros(3))
        self.upper = SimpleNamespace(array_r=np.ones(3))

    def set_previous(self):
        self.count = 0

    def solve(self):
        self.count += 1
        if self.count < self.end:
            self.fields.damage.x.array[:] += 1e-3
        return True, 1

    def certified(self):
        return True


class Trace(AlternationJournal):
    """The log with a prescribed load and potential."""

    def __init__(self, root, load, potential=lambda j: 0.):
        super().__init__(SimpleNamespace(root=root, comm=MPI.COMM_SELF), None)
        self.load, self.potential, self.last, self.trials = load, potential, {}, []

    def record(self, step, trial, j, *args, failure=None, **kwargs):
        self.last[trial] = j
        self.trials.append(trial)
        new = not self.log.is_file()
        with self.log.open("a", newline="") as stream:
            writer = csv.writer(stream)
            if new:
                writer.writerow(("increment", "opening", "alternation", "total_potential"))
            writer.writerow((step, trial, j, self.potential(j)))
        return self.load(trial)

    def pending(self, step, load):
        return None

    def save(self, *args):
        pass

    def clear(self):
        pass


def test_the_jump_guard_returns_to_fine_increments(tmp_path):
    steps = StructuralSteps(.001, LOADING)
    steps.coarse()
    coarse = steps.resolution

    def load(opening):  # rises until 0.03, where the trial state jumps
        return 101. + 100. * (opening - .02) if opening < .03 else 90.

    journal = Trace(tmp_path, load)
    accepted, jumps = [], []
    outcome = solve_steps(
        Motion(), Damage(), update_load=lambda value: None, record=lambda step: accepted.append(step.load),
        stop=lambda step: len(accepted) >= 3, target=float("inf"), base_increment=.001, maximum_increment=1.,
        initial_step=2, initial_load=.02, next_increment=coarse, structural=steps,
        measure=lambda: (load(accepted[-1] if accepted else .02), 0.), journal=journal, on_jump=jumps.append)
    assert outcome.status == "completed"
    assert journal.trials[0] >= .03 and jumps == [journal.trials[0]]
    assert not steps.is_coarse and accepted[0] < .03 and accepted[0] - .02 < coarse


@pytest.mark.parametrize("potential, converges_at, expected", [
    (lambda j: 100 * exp(-j / 150), 650, (650, True)),      # settles and converges
    (lambda j: -j, 650, (400, False)),                      # constant fall
    (lambda j: -j**2, 650, (400, False)),                   # growing fall
    (lambda j: 0., 650, (400, False)),                      # no fall
    (lambda j: 100 * exp(-j / 150) - max(0, j - 520), 850, (600, False)),  # settles, then falls faster again
    (lambda j: 100 * exp(-j / 900), 5000, (1000, False)),   # settles too slowly
])
def test_a_coarse_increment_continues_while_the_potential_settles(tmp_path, potential, converges_at, expected):
    steps = StructuralSteps(.001, LOADING)
    steps.coarse()
    journal, damage, accepted = Trace(tmp_path, lambda opening: 101., potential), Damage(converges_at), []
    increment = 2 * steps.resolution

    def rejected(openings):
        damage.end = 1  # the shorter increment converges at once

    solve_steps(Motion(), damage, update_load=lambda value: None, record=lambda step: accepted.append(step.load),
                stop=lambda step: True, target=float("inf"), base_increment=.001, maximum_increment=1.,
                initial_step=2, initial_load=.02, next_increment=increment, structural=steps,
                measure=lambda: (101.5, 0.), journal=journal, on_reject=rejected)
    trial = .02 + increment
    assert (journal.last[trial], accepted[0] == trial) == expected


def test_a_fixed_increment_after_the_peak():
    accepted = []
    solve_steps(Motion(), None, update_load=lambda value: None, record=lambda step: accepted.append(step.load),
                stop=lambda step: len(accepted) >= 5, target=float("inf"), base_increment=1e-4, maximum_increment=1.,
                fixed_increment=lambda: 1e-3 if len(accepted) >= 2 else None)
    sizes = np.diff([0., *accepted])
    # The next size is chosen before the present state is recorded.
    assert sizes[2] != pytest.approx(1e-3) and sizes[3:] == pytest.approx([1e-3, 1e-3])
