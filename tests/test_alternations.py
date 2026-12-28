"""Anderson mixing, extrapolation along the crack growth, and the restart inside an increment (Section 4.4)."""

import csv
from time import perf_counter
from types import SimpleNamespace

from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import pytest
import ufl

from plyshell.damage import AndersonMixing, GrowthExtrapolation
from plyshell.journal import AlternationJournal
from plyshell.steps import StructuralSteps, solve_steps


class ArrayField:
    def __init__(self):
        self.array = np.zeros(2)

    def scatter_forward(self):
        pass


class Motion:
    """Stand-in for the displacement solve: converged after 80 calls."""

    comm = MPI.COMM_SELF

    def __init__(self):
        self.motion = SimpleNamespace(x=ArrayField())
        self.predict = True
        self.target = self.factor = 0.
        self.calls_left = None

    def update(self, target):
        self.target = target

    def snapshot_control(self):
        return self.target, self.factor

    def restore_control(self, state):
        self.target, self.factor = state
        self.predict = True

    def solve(self, inexact=False):
        if self.calls_left is not None:
            if not self.calls_left:
                raise KeyboardInterrupt
            self.calls_left -= 1
        self.predict = False
        self.motion.x.array[:] += 1
        self.factor += 1
        return True, 1

    def residual_norm(self):
        return float(self.factor < 80)


class Damage:
    comm = MPI.COMM_SELF

    def __init__(self, motion):
        self.motion = motion
        self.fields = SimpleNamespace(damage=SimpleNamespace(x=ArrayField()))
        self.lower = SimpleNamespace(array_r=np.zeros(2))
        self.upper = SimpleNamespace(array_r=np.ones(2))

    def set_previous(self):
        self.lower.array_r[:] = self.fields.damage.x.array

    def solve(self):
        assert not np.any(self.lower.array_r)
        self.fields.damage.x.array[:] = min(self.motion.factor, 79) / 100
        return True, 1

    def certified(self):
        return True


class Journal(AlternationJournal):
    def record(self, step, trial, j, *args, **kwargs):
        with self.log.open("a") as stream:
            stream.write(f"{j}\n")


def journal_in(path):
    journal = AlternationJournal(SimpleNamespace(comm=MPI.COMM_SELF, root=path), lambda: 0.)
    journal.log.write_text("one line\n")
    return journal


def test_anderson_mixes_the_last_changes():
    motion, damage = Motion(), Damage(Motion())
    mixer = AndersonMixing(damage)
    field = damage.fields.damage.x.array
    field[:] = [.1, .1]
    before = mixer.input()
    field[:] = [.2, .3]
    np.testing.assert_array_equal(before, [.1, .1])  # a copy
    for start, end in (([.1, .1], [.2, .3]), ([.2, .3], [.3, .4]), ([.3, .4], [.35, .45])):
        field[:] = end
        assert mixer.observe(np.array(start), motion)
    plain = field.copy()
    mixer.mix(motion)
    assert mixer.fallback is not None and not np.allclose(field, plain)
    # A larger residual in the next alternation discards the mixture.
    field[:] = [.9, .1]
    assert not mixer.observe(plain, motion)
    np.testing.assert_array_equal(field, plain)


def test_extrapolation_doubles_along_a_steady_direction():
    motion, damage = Motion(), Damage(Motion())
    mixer = GrowthExtrapolation(damage)
    field = damage.fields.damage.x.array
    for expected in (0., 1., 2., 4.):
        before = field.copy()
        field[:] = before + [.002, .001]
        assert mixer.observe(before, motion)
        assert mixer.factor == expected
        plain = field.copy()
        mixer.mix(motion)
        np.testing.assert_allclose(field, plain + expected * np.array([.002, .001]))


def test_the_state_of_the_extrapolation_is_restored(tmp_path):
    motion, damage = Motion(), Damage(Motion())
    mixer = GrowthExtrapolation(damage)
    mixer.previous, mixer.factor, mixer.near = np.array([.03, .04]), np.float64(2.), np.bool_(True)
    mixer.resumed, mixer.resumptions = True, 3
    mixer.saved = np.array([.08, .11]), np.array([1., 2.]), (.2, .3)
    motion.motion.x.array[:] = [9., 9.]
    damage.fields.damage.x.array[:] = [.4, .6]
    journal, old = journal_in(tmp_path), np.zeros(2)
    journal.save({"step": 0, "load": 0.}, motion, damage, mixer, old, old)
    restored = GrowthExtrapolation(damage)
    journal.restore(journal.pending(0, 0.), motion, damage, restored, old, old)
    np.testing.assert_array_equal(restored.previous, mixer.previous)
    assert (restored.factor, restored.near, restored.resumed, restored.resumptions) == (2., True, True, 3)
    # After a failed displacement solve the last plain state returns, once.
    assert restored.recover(motion)
    np.testing.assert_array_equal(damage.fields.damage.x.array, [.08, .11])
    np.testing.assert_array_equal(motion.motion.x.array, [1., 2.])
    assert motion.snapshot_control() == (.2, .3)
    assert not restored.recover(motion)


def test_the_log_holds_potential_and_crack_energies(tmp_path):
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    dx = ufl.Measure("dx", domain=domain)
    crack = tuple(fem.form(fem.Constant(domain, float(i)) * dx) for i in range(1, 7))
    damage = SimpleNamespace(objective=fem.form(fem.Constant(domain, 28.) * dx))
    writer = SimpleNamespace(comm=domain.comm, root=tmp_path, crack=crack, fields=SimpleNamespace(layers=(1, 1, 1)))
    journal = AlternationJournal(writer, lambda: 12.)
    journal.started = perf_counter()
    assert journal.record(3, .2, 5, .001, 7, 8, False, SimpleNamespace(resumptions=0), damage) == 12.
    with journal.log.open(newline="") as stream:
        row, = csv.DictReader(stream)
    assert (row["increment"], row["mixture_kept"]) == ("3", "False")
    for name, expected in (("reaction", 12), ("total_potential", 28), ("crack_energy_f", 3), ("crack_energy_n", 7),
                           ("crack_energy_s", 11)):
        assert float(row[name]) == pytest.approx(expected)


def crossing(folder, calls=None):
    folder.mkdir(exist_ok=True)
    motion = Motion()
    motion.calls_left = calls
    damage = Damage(motion)
    journal = Journal(SimpleNamespace(comm=MPI.COMM_SELF, root=folder), lambda: motion.factor)
    accepted = []
    outcome = solve_steps(motion, damage, update_load=motion.update, record=accepted.append, stop=lambda step: True,
                          target=1., base_increment=1., maximum_increment=1., structural=StructuralSteps(1.),
                          measure=lambda: (motion.factor, 0.), journal=journal)
    return outcome, accepted, damage.fields.damage.x.array, journal


def test_an_interrupted_increment_continues_with_the_next_alternation(tmp_path):
    reference = crossing(tmp_path / "reference")
    with pytest.raises(KeyboardInterrupt):
        crossing(tmp_path / "interrupted", calls=61)
    assert len(list((tmp_path / "interrupted").glob("alternation_checkpoint_*"))) == 1
    continued = crossing(tmp_path / "interrupted")
    assert continued[0] == reference[0] and continued[1] == reference[1]
    np.testing.assert_array_equal(continued[2], reference[2])
    assert continued[3].log.read_text() == reference[3].log.read_text()
    assert not continued[3].index.exists()
