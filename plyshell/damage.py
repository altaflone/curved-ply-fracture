"""Crack fields at fixed displacements, and the extrapolation between alternations (Section 4.4)."""

from collections import deque

from dolfinx import fem
from dolfinx.fem import petsc as fp
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
import ufl

from .loads import reverse_add
from .motion import assemble_scalar, forward, zero_vector


class DamageProblem:
    """Bound-constrained Newton method with trust region (TRON) for all levels of the three fields together.

    The lower bound is the last accepted state, so that cracks do not heal; the upper bound is 1, and 0 at
    `undamaged_nodes`.
    """

    def __init__(self, fields, forms, *, undamaged_nodes=None):
        self.fields = fields
        phase = fields.damage
        self.comm = phase.function_space.mesh.comm
        self.objective = fem.form(forms.potential)
        self.gradient = fem.form(forms.damage_gradient)
        self.crack_gradient = fem.form(ufl.derivative(sum(forms.crack_by_level), phase))
        self.hessian = fem.form(forms.damage_hessian)
        self.matrix = fp.create_matrix(self.hessian)
        self.x = phase.x.petsc_vec.duplicate()
        self.lower = self.x.duplicate()
        self.upper = self.x.duplicate()
        self.upper.set(1)
        if undamaged_nodes is not None:
            block_size = phase.function_space.dofmap.index_map_bs
            self.upper.array.reshape(-1, block_size)[undamaged_nodes] = 0.
        self.g = self.x.duplicate()
        self.tao = PETSc.TAO().create(self.comm)
        self.tao.setType("tron")
        self.tao.setTolerances(gatol=1e-10, grtol=1e-9)
        self.tao.setMaximumIterations(500)
        self.tao.setObjectiveGradient(self._objective_gradient, self.g)
        self.tao.setHessian(self._hessian, self.matrix)
        self.tao.setVariableBounds((self.lower, self.upper))
        self.tao.setSolution(self.x)
        ksp = self.tao.getKSP()
        ksp.setType("stcg")
        ksp.setOptionsPrefix("damage_")
        ksp.getPC().setType("bjacobi")

    def _sync(self, x):
        forward(x)
        fp.assign(x, self.fields.damage)

    def _objective_gradient(self, tao, x, gradient):
        self._sync(x)
        self._assemble_gradient(gradient, self.gradient)
        return assemble_scalar(self.objective, self.comm)

    @staticmethod
    def _assemble_gradient(vector, form):
        zero_vector(vector)
        fp.assemble_vector(vector, form)
        reverse_add(vector)

    def certified(self):
        """The third condition of Eq. (32) for the present displacements."""
        phase = self.fields.damage.x.petsc_vec.array_r
        lower = self.lower.array_r
        if not self.comm.allreduce(bool(np.any(phase != lower)), op=MPI.LOR):
            return True
        self._assemble_gradient(self.g, self.gradient)
        projected = np.clip(self.g.array_r, phase - self.upper.array_r, phase - lower)
        norm = np.sqrt(self.comm.allreduce(np.dot(projected, projected), op=MPI.SUM))
        self._assemble_gradient(self.g, self.crack_gradient)
        return norm <= 1e-6 * self.g.norm()

    def _hessian(self, tao, x, matrix, preconditioner):
        self._sync(x)
        matrix.zeroEntries()
        fp.assemble_matrix(matrix, self.hessian)
        matrix.assemble()

    def set_previous(self):
        self.fields.damage.x.petsc_vec.copy(self.lower)

    def solve(self):
        self.fields.damage.x.petsc_vec.copy(self.x)
        # The local block solver is an incomplete LU factorisation; PETSc reads this option when TRON sets it up.
        ksp = self.tao.getKSP()
        options = PETSc.Options(ksp.getOptionsPrefix())
        previous = options.getString("sub_pc_type") if options.hasName("sub_pc_type") else None
        options["sub_pc_type"] = "ilu"
        try:
            self.tao.solve(self.x)
        finally:
            if previous is None:
                del options["sub_pc_type"]
            else:
                options["sub_pc_type"] = previous
        self._sync(self.x)
        return self.tao.getConvergedReason() > 0, self.tao.getIterationNumber()

    def close(self):
        self.tao.destroy()
        self.matrix.destroy()
        for vector in (self.x, self.lower, self.upper, self.g):
            vector.destroy()


class AndersonMixing:
    """Anderson mixing over the last five changes of the crack fields.

    A mixture that increases the residual of the next alternation is discarded, together with the displacements
    computed from it.
    """

    resumptions = 0

    def __init__(self, damage):
        self.comm = damage.comm
        self.phase = damage.fields.damage
        self.lower = damage.lower.array_r
        self.upper = damage.upper.array_r
        self.owned = len(self.lower)
        self.history = deque(maxlen=6)
        self.fallback = None

    def input(self):
        return self.phase.x.array[:self.owned].copy()

    def install(self, values):
        self.phase.x.array[:self.owned] = values
        self.phase.x.scatter_forward()

    def observe(self, before, motion):
        """Take the result of an alternation that started from `before`. False: the last mixture was discarded."""
        after = self.input()
        residual = after - before
        norm = np.sqrt(self.comm.allreduce(np.dot(residual, residual), op=MPI.SUM))
        if self.fallback is not None and norm > self.fallback[0]:
            _, plain, displacement, control = self.fallback
            self.install(plain)
            motion.motion.x.array[:] = displacement
            motion.motion.x.scatter_forward()
            motion.restore_control(control)
            self.history.clear()
            self.fallback = None
            return False
        self.history.append((after, residual))
        self.fallback = None
        return True

    def mix(self, motion):
        if len(self.history) < 2:
            return
        outputs, residuals = zip(*self.history)
        columns = np.column_stack([right - left for left, right in zip(residuals, residuals[1:])])
        gram = np.column_stack((columns.T @ columns, columns.T @ residuals[-1]))
        total = np.empty_like(gram)
        self.comm.Allreduce(gram, total, op=MPI.SUM)
        coeff, _, rank, _ = np.linalg.lstsq(total[:, :-1], total[:, -1], rcond=None)
        if not rank:
            return
        plain = outputs[-1]
        mixed = np.clip(plain - np.column_stack([right - left for left, right in zip(outputs, outputs[1:])]) @ coeff,
                        self.lower, self.upper)
        if self.comm.allreduce(bool(np.any(mixed != plain)), op=MPI.LOR):
            residual_norm = np.sqrt(self.comm.allreduce(np.dot(residuals[-1], residuals[-1]), op=MPI.SUM))
            self.fallback = residual_norm, plain, motion.motion.x.array.copy(), motion.snapshot_control()
            self.install(mixed)

    def recover(self, motion):
        """A failed displacement solve after a mixture rejects the increment."""
        return False


class GrowthExtrapolation:
    """Extrapolation along the direction of the last change while a crack advances steadily.

    The factor doubles while successive changes point the same way (cosine of at least 0.9). Below a largest
    nodal change of `HANDOVER`, Anderson mixing finishes the increment.

    With `guarded`, extrapolation resumes when a mixture points against the present change of the crack fields or
    is discarded, and the last extrapolation is undone after a failed displacement solve. In a slow stage of crack
    growth the changes stop shrinking, and mixing alone would step back towards the slow point.
    """

    CAP = 0.1        # largest nodal change added by one extrapolation
    HANDOVER = 1e-3

    def __init__(self, damage, guarded=True):
        self.anderson = AndersonMixing(damage)
        self.guarded = guarded
        self.comm = damage.comm
        self.owned = self.anderson.owned
        self.previous = None
        self.factor = 0.0
        self.near = False
        self.resumed = False  # extrapolation continues below HANDOVER
        self.resumptions = 0
        self.saved = None     # last plain state while an extrapolated one is tried

    @property
    def fallback(self):
        return self.anderson.fallback

    def _dot(self, *pairs):
        return self.comm.allreduce(np.array([a @ b for a, b in pairs]), op=MPI.SUM)

    def _restart(self, near):
        self.anderson.history.clear()
        self.anderson.fallback = None
        self.previous, self.factor, self.near = None, 0.0, near

    def _resume(self):
        self.resumed = True
        self.resumptions += 1
        self._restart(False)

    def observe(self, before, motion):
        self.saved = None
        self.step = self.anderson.input() - before
        self.peak = self.comm.allreduce(np.max(np.abs(self.step), initial=0), op=MPI.MAX)
        small = self.peak <= self.HANDOVER
        near = small and not self.resumed
        if near != self.near:
            self._restart(near)
        if near:
            kept = self.anderson.observe(before, motion)
            if not kept and self.guarded:
                self._resume()
            return kept
        first = self.previous is None
        cosine = -1.0
        if not first:
            total = self._dot((self.step, self.previous), (self.step, self.step), (self.previous, self.previous))
            cosine = total[0] / max(np.sqrt(total[1] * total[2]), 1e-300)
        self.previous = self.step
        if first:
            self.factor = 0.0
        elif cosine >= 0.9:
            self.factor = min(max(1.0, 2 * self.factor), self.CAP / max(self.peak, 1e-300))
        elif cosine > 0.5:
            self.factor /= 2
        else:
            self.factor = 0.0
            if self.resumed and small:
                self.resumed = False
        return True

    def mix(self, motion):
        if self.near:
            plain = self.anderson.input() if self.guarded else None
            self.anderson.mix(motion)
            if not self.guarded or self.anderson.fallback is None:
                return
            if self._dot((self.anderson.input() - plain, self.step))[0] < 0:
                self.anderson.install(plain)
                self._resume()
        elif self.factor > 0:
            plain = self.anderson.input()
            if self.guarded:
                self.saved = plain, motion.motion.x.array.copy(), motion.snapshot_control()
            mixed = plain + self.factor * self.step
            self.anderson.install(np.clip(mixed, self.anderson.lower, self.anderson.upper))

    def recover(self, motion):
        """Undo the last extrapolation or mixture after a failed displacement solve."""
        if not self.guarded:
            return False
        saved = self.saved
        if saved is None and self.anderson.fallback is not None:
            saved = self.anderson.fallback[1:]
        if saved is None:
            return False
        plain, displacement, control = saved
        self.anderson.install(plain)
        motion.motion.x.array[:] = displacement
        motion.motion.x.scatter_forward()
        motion.restore_control(control)
        self.saved = None
        self._restart(self.near)
        return True
