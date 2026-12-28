"""Equilibrium at fixed crack fields: Newton's method, load control by an opening (Section 4.3)."""

from math import isfinite

from dolfinx import fem
from dolfinx.fem import petsc as fp
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc

from .loads import reverse_add


def assemble_scalar(form, comm):
    return comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)


def zero_vector(vector):
    with vector.localForm() as local:
        local.set(0)


def forward(vector):
    vector.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)


class MotionProblem:
    """Newton's method for a prescribed load or displacement.

    The residual tolerance is 1e-10 relative to the initial residual and at least 1e-9 (N or N mm). With
    `relative_to_forces` it is 1e-10 of the larger of the initial residual and the internal forces, and a solve
    whose line search stops at round-off, within 100 times the tolerance, is accepted.
    """

    def __init__(self, fields, forms, bcs=(), point_loads=(), *, relative_to_forces=False):
        self.motion = fields.motion
        self.bcs = tuple(bcs)
        self.point_loads = tuple(point_loads)
        self.comm = self.motion.function_space.mesh.comm
        self.residual_form = fem.form(forms.motion_residual)
        self.jacobian_form = fem.form(forms.motion_jacobian)
        self.x = self.motion.x.petsc_vec.duplicate()
        self.b = self.x.duplicate()
        self.relative_to_forces = relative_to_forces
        self.roundoff_limited_solves = 0
        self.roundoff_limited_stops = 0
        self.internal = self.x.duplicate() if relative_to_forces else None
        self.internal_form = fem.form(forms.internal_residual) if relative_to_forces else None
        self.A = fp.create_matrix(self.jacobian_form)
        self.snes = PETSc.SNES().create(self.comm)
        self.snes.setType("newtonls")
        self.snes.getLineSearch().setType("bt")
        self.snes.setTolerances(rtol=1e-10, atol=0 if relative_to_forces else 1e-9, stol=0, max_it=50)
        if relative_to_forces:
            self.snes.setConvergenceTest(self._convergence)
        self.snes.setFunction(self._residual, self.b)
        self.snes.setJacobian(self._jacobian, self.A)
        ksp = self.snes.getKSP()
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")

    def _sync(self, x):
        forward(x)
        fp.assign(x, self.motion)

    def _residual(self, snes, x, b):
        self._sync(x)
        self.assemble_residual(b, x=x, constrained=True)

    def assemble_residual(self, vector, *, x=None, constrained=False):
        """The discrete Eq. (26); without `constrained` its entries at prescribed dofs are the reactions."""
        zero_vector(vector)
        fp.assemble_vector(vector, self.residual_form)
        if constrained and self.bcs:
            with x.localForm() as state:
                prescribed = state.array_r.copy()
                for bc in self.bcs:
                    bc.set(prescribed)
                needs_lifting = not np.array_equal(prescribed, state.array_r)
            if needs_lifting:
                fp.apply_lifting(vector, [self.jacobian_form], bcs=[self.bcs], x0=[x], alpha=-1)
        reverse_add(vector)
        for load in self.point_loads:
            load.add_to_residual(vector)
        if constrained:
            fp.set_bc(vector, self.bcs, x0=x, alpha=-1)

    def _jacobian(self, snes, x, matrix, preconditioner):
        self._sync(x)
        matrix.zeroEntries()
        fp.assemble_matrix(matrix, self.jacobian_form, bcs=self.bcs)
        matrix.assemble()

    def residual_norm(self):
        self.motion.x.scatter_forward()
        self.assemble_residual(self.b, x=self.motion.x.petsc_vec, constrained=True)
        return self.b.norm()

    def snapshot_control(self):
        return None

    def restore_control(self, state):
        pass

    def displacement_tolerance(self, initial):
        if not self.relative_to_forces:
            return max(1e-9, 1e-10 * initial)
        zero_vector(self.internal)
        fp.assemble_vector(self.internal, self.internal_form)
        reverse_add(self.internal)
        return 1e-10 * max(initial, self.internal.norm())

    def _convergence(self, snes, iteration, norms):
        residual = norms[2]
        if iteration == 0:
            self.initial_residual = residual
        if residual <= self.displacement_tolerance(self.initial_residual):
            return PETSc.SNES.ConvergedReason.CONVERGED_FNORM_RELATIVE
        return PETSc.SNES.ConvergedReason.ITERATING

    def accept_roundoff(self, residual, tolerance, *, opening_satisfied=True):
        """Decide on a solve whose line search cannot lower the residual further."""
        if not self.relative_to_forces or residual > 1e3 * tolerance:
            return False
        self.roundoff_limited_solves += 1
        accepted = residual <= 1e2 * tolerance and opening_satisfied
        self.roundoff_limited_stops += int(not accepted)
        if self.comm.rank == 0:
            verdict = "accepted" if accepted else "rejected"
            print(f"Displacement solve limited by round-off, {verdict}. Residual {residual:.8g}, tolerance {tolerance:.8g}.",
                  flush=True)
        return accepted

    def roundoff_statistics(self, previous=None):
        if not self.relative_to_forces:
            return {}
        previous = previous or {}
        return {key: int(previous.get(key, 0)) + getattr(self, key)
                for key in ("roundoff_limited_solves", "roundoff_limited_stops")}

    def solve(self):
        self.motion.x.petsc_vec.copy(self.x)
        self.snes.solve(None, self.x)
        self._sync(self.x)
        reason = self.snes.getConvergedReason()
        if self.relative_to_forces and reason == PETSc.SNES.ConvergedReason.DIVERGED_LINE_SEARCH:
            self.assemble_residual(self.b, x=self.x, constrained=True)
            accepted = self.accept_roundoff(self.b.norm(), self.displacement_tolerance(self.initial_residual))
            return accepted, self.snes.getIterationNumber()
        return reason > 0, self.snes.getIterationNumber()

    def linear_step(self, unconstrained_residual=None):
        """The linear solution: one Newton step with the tangent of the undeformed state."""
        self.motion.x.petsc_vec.copy(self.x)
        self._residual(self.snes, self.x, self.b)
        self._jacobian(self.snes, self.x, self.A, self.A)
        self.b.scale(-1)
        correction = self.x.duplicate()
        ksp = self.snes.getKSP()
        ksp.setOperators(self.A)
        ksp.solve(self.b, correction)
        try:
            if ksp.getConvergedReason() <= 0:
                raise RuntimeError(f"The linear solve failed with PETSc reason {ksp.getConvergedReason()}")
            if unconstrained_residual is not None:
                tangent = fp.assemble_matrix(self.jacobian_form)
                increment_residual = correction.duplicate()
                try:
                    tangent.assemble()
                    tangent.mult(correction, increment_residual)
                    self.assemble_residual(unconstrained_residual)
                    unconstrained_residual.axpy(1, increment_residual)
                finally:
                    increment_residual.destroy()
                    tangent.destroy()
            self.x.axpy(1, correction)
            self._sync(self.x)
        finally:
            correction.destroy()

    def close(self):
        self.snes.destroy()
        self.A.destroy()
        self.x.destroy()
        self.b.destroy()
        if self.internal is not None:
            self.internal.destroy()


class OpeningProblem(MotionProblem):
    """Newton's method of Eqs. (30) and (31): the opening is prescribed, the load factor is unknown.

    `opening` is the vector of the linear function c(q). `set_factor` applies a load factor to the model.
    The load enters through prescribed displacements (`loaded_bcs`) or through the form `force`.
    With `reuse_tangent` the factorised tangent of an earlier step preconditions GMRES and is renewed when GMRES
    needs more than 30 iterations. Otherwise each tangent is factorised.
    """

    def __init__(self, fields, forms, bcs, opening, set_factor, loaded_bcs=(), force=None, *,
                 relative_to_forces=True, reuse_tangent=False):
        super().__init__(fields, forms, bcs, relative_to_forces=relative_to_forces)
        self.opening = opening
        self.set_factor = set_factor
        self.loaded_bcs = tuple(loaded_bcs)
        self.force = fem.form(force) if force is not None else None
        self.target = 0.0
        self.factor = 0.0
        self.predict = True
        self.failure_reason = ""
        self.newton_fallback = False
        self.opening_initial = 0.
        self.plate = None         # held_plate.HeldPlate
        self.failed_states = None  # failed_states.FailedStates
        self.reference = self.x.duplicate()
        self.reference_opening = 0.0
        self.krylov = None
        self.preconditioner = None
        if relative_to_forces:
            self._reuse_ordering(self.snes.getKSP().getPC(), "motion_")
        if reuse_tangent:
            self.krylov = PETSc.KSP().create(self.comm)
            self.krylov.setType("gmres")
            self.krylov.setGMRESRestart(50)
            self.krylov.setPCSide(PETSc.PC.Side.RIGHT)
            self.krylov.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
            self.krylov.setTolerances(rtol=1e-12, atol=0, max_it=31)
            pc = self.krylov.getPC()
            pc.setType("lu")
            pc.setFactorSolverType("mumps")
            self._reuse_ordering(pc, "motion_reused_")

    @staticmethod
    def _reuse_ordering(pc, prefix):
        pc.setOptionsPrefix(prefix)
        options = PETSc.Options(prefix)
        options["pc_factor_reuse_ordering"] = True
        try:
            pc.setFromOptions()
        finally:
            del options["pc_factor_reuse_ordering"]

    def _refresh_preconditioner(self):
        if self.preconditioner is None:
            self.preconditioner = self.A.duplicate(copy=True)
        else:
            self.A.copy(self.preconditioner, structure=PETSc.Mat.Structure.SAME_NONZERO_PATTERN)
        pc = self.krylov.getPC()
        pc.setReusePreconditioner(False)
        self.krylov.setOperators(self.A, self.preconditioner)
        self.krylov.setUp()
        pc.setReusePreconditioner(True)

    def _linear_solve(self, ksp, rhs, solution):
        if self.krylov is None:
            ksp.solve(rhs, solution)
            return ksp.getConvergedReason() > 0
        for refresh in (False, True):
            try:
                if refresh or self.preconditioner is None:
                    self._refresh_preconditioner()
                ksp.solve(rhs, solution)
                if ksp.getConvergedReason() > 0 and ksp.getIterationNumber() <= 30:
                    return True
            except PETSc.Error:
                if refresh:
                    return False
        return False

    def snapshot_control(self):
        return self.target, self.factor

    def restore_control(self, state):
        self.target, factor = state
        self.apply_factor(factor)
        self.predict = True

    def apply_factor(self, value):
        self.factor = float(value)
        self.set_factor(value)

    def calibrate(self, factor=1.0):
        """Elastic state at unit load factor, used for the onset and for the predictor.

        With `factor` it is the state at that load factor, divided by it.
        """
        self.apply_factor(factor)
        ok, count = super().solve()
        if not ok:
            raise RuntimeError(f"The elastic reference solution failed: {self.snes.getConvergedReason()}")
        if factor != 1.0:
            self.motion.x.array[:] /= factor
            self.apply_factor(1.0)
        self.motion.x.petsc_vec.copy(self.reference)
        self.reference_opening = self.opening.dot(self.reference)
        if self.reference_opening <= 0:
            raise ValueError(f"The opening at unit load must be positive, got {self.reference_opening:.12g}")
        return count

    def reset(self):
        self.motion.x.array.fill(0)
        self.motion.x.scatter_forward()
        self.apply_factor(0.0)

    def set_opening(self, target):
        self.apply_factor(self.factor + (target - self.target) / self.reference_opening)
        self.target = target
        self.predict = True

    def _factor_rhs(self, rhs):
        """-dR/d(lambda) of Eq. (31)."""
        zero_vector(rhs)
        if self.force is not None:
            fp.assemble_vector(rhs, self.force)
            reverse_add(rhs)
            fp.set_bc(rhs, self.bcs)
        else:
            self.set_factor(1.0)
            try:
                fp.apply_lifting(rhs, [self.jacobian_form], bcs=[self.loaded_bcs], alpha=1.0)
                reverse_add(rhs)
                fp.set_bc(rhs, self.bcs)
            finally:
                self.set_factor(self.factor)

    def _direction(self, missing, rhs, a, b):
        """The step of Eq. (31): its displacement part in `a`; returns the change of the load factor, or None."""
        ksp = self.krylov if self.krylov is not None else self.snes.getKSP()
        self._jacobian(self.snes, self.x, self.A, self.A)
        if self.krylov is None:
            ksp.setOperators(self.A)
        elif self.preconditioner is not None:
            ksp.setOperators(self.A, self.preconditioner)
        self.b.copy(rhs)
        rhs.scale(-1)
        if not self._linear_solve(ksp, rhs, a):
            self.failure_reason = "The linear solve for the residual failed"
            return None
        self._factor_rhs(rhs)
        if not self._linear_solve(ksp, rhs, b):
            self.failure_reason = "The linear solve for the load direction failed"
            return None
        derivative = self.opening.dot(b)
        if derivative == 0:
            self.failure_reason = "The opening does not depend on the load factor"
            return None
        delta = (missing - self.opening.dot(a)) / derivative
        a.axpy(delta, b)
        return delta

    def solve(self, *, inexact=False):
        """Solve Eq. (30) from the present state. `inexact` stops after one step with a lower residual."""
        plate = self.plate
        if plate is not None:
            plate.begin()
        self.motion.x.petsc_vec.copy(self.x)
        if self.predict:
            missing = self.target - self.opening.dot(self.x)
            self.x.axpy(missing / self.reference_opening, self.reference)
            self.predict = False
        self._residual(self.snes, self.x, self.b)
        initial = self.opening_initial = self.b.norm()
        rhs, a, b, candidate = (self.x.duplicate() for _ in range(4))
        try:
            for iteration in range(51):
                residual = self.b.norm()
                missing = self.target - self.opening.dot(self.x)
                opening_satisfied = abs(missing) <= 1e-10 * abs(self.target)
                tolerance = self.displacement_tolerance(initial)
                if residual <= tolerance and opening_satisfied:
                    return True, iteration
                if iteration == 50:
                    self.failure_reason = "Newton's method exceeded 50 steps"
                    return False, iteration
                delta_factor = self._direction(missing, rhs, a, b)
                if delta_factor is None:
                    return False, iteration
                if plate is not None:
                    plate.observe(iteration, residual, a)
                factor = self.factor
                for retry in range(9):
                    scale = 2.0**-retry
                    self.x.copy(candidate)
                    candidate.axpy(scale, a)
                    self.apply_factor(factor + scale * delta_factor)
                    self._residual(self.snes, candidate, self.b)
                    if self.b.norm() <= max(residual, tolerance):
                        candidate.copy(self.x)
                        if plate is not None:
                            plate.observe(iteration, residual, a, scale)
                        if inexact:
                            return True, iteration + 1
                        break
                else:
                    self.apply_factor(factor)
                    self._sync(self.x)
                    accepted = self.accept_roundoff(residual, tolerance, opening_satisfied=opening_satisfied)
                    if not accepted:
                        self.failure_reason = "The line search of Newton's method failed after eight halvings"
                        if self.relative_to_forces and residual <= 1e3 * tolerance:
                            self.failure_reason += " (limited by round-off)"
                    return accepted, iteration + 1
        finally:
            for vector in (rhs, a, b, candidate):
                vector.destroy()

    def fallback_solve(self, *, steps=8, rounds=3, limit=100, growth=1e4):
        """Newton's method that may let the residual grow for up to `steps` full steps, after `solve` has failed.

        It starts from the state of the failed solve. Tolerance, opening condition and round-off rule are those of
        `solve`. Without convergence the state with the lowest residual is restored. Returns a dictionary.
        """
        self.motion.x.petsc_vec.copy(self.x)
        rhs, a, b, candidate, kept = (self.x.duplicate() for _ in range(5))
        self._residual(self.snes, self.x, self.b)
        residual = best = self.b.norm()
        self.x.copy(kept)
        kept_factor = self.factor
        trail, used, taken, relaxed, largest = [], 0, 0, False, 1.
        converged, reason, iteration = False, f"{limit} iterations used", 0
        try:
            for iteration in range(limit + 1):
                missing = self.target - self.opening.dot(self.x)
                satisfied = abs(missing) <= 1e-10 * abs(self.target)
                trail.append(residual)
                largest = max(largest, residual / best) if best > 0 else largest
                if not isfinite(residual):
                    reason = "the residual is not finite"
                    break
                tolerance = self.displacement_tolerance(self.opening_initial)
                if residual <= tolerance and satisfied:
                    converged, reason = True, "converged"
                    break
                if residual > growth * best:
                    reason = f"the residual grew more than {growth:g} times"
                    break
                if relaxed and residual < best:
                    relaxed = False
                if relaxed and taken == steps:
                    reason = f"{steps} full steps did not lower the residual"
                    break
                if not relaxed:
                    best, kept_factor = residual, self.factor
                    self.x.copy(kept)
                if iteration == limit:
                    break
                delta = self._direction(missing, rhs, a, b)
                if delta is None:
                    reason = "the linear solve failed"
                    break
                if self.plate is not None:
                    self.plate.clean(a)
                factor = self.factor
                if not relaxed:
                    for retry in range(9):
                        scale = 2.0**-retry
                        self.x.copy(candidate)
                        candidate.axpy(scale, a)
                        self.apply_factor(factor + scale * delta)
                        self._residual(self.snes, candidate, self.b)
                        value = self.b.norm()
                        if value <= max(residual, tolerance):
                            candidate.copy(self.x)
                            residual = value
                            break
                    else:
                        self.apply_factor(factor)
                        self._sync(self.x)
                        if self.accept_roundoff(residual, tolerance, opening_satisfied=satisfied):
                            converged, reason = True, "converged (limited by round-off)"
                            break
                        if used == rounds:
                            reason = f"{rounds} rounds used"
                            break
                        relaxed, taken, used = True, 0, used + 1
                if relaxed:
                    self.x.axpy(1., a)
                    self.apply_factor(factor + delta)
                    self._residual(self.snes, self.x, self.b)
                    residual = self.b.norm()
                    taken += 1
            if not converged:
                kept.copy(self.x)
                self.apply_factor(kept_factor)
            self._sync(self.x)
        finally:
            for vector in (rhs, a, b, candidate, kept):
                vector.destroy()
        return {"converged": converged, "reason": reason, "iterations": iteration, "rounds": used,
                "initial_residual": trail[0], "final_residual": trail[-1], "largest_growth": largest, "residuals": trail}

    def close(self):
        self.reference.destroy()
        self.opening.destroy()
        if self.krylov is not None:
            self.krylov.destroy()
        if self.preconditioner is not None:
            self.preconditioner.destroy()
        super().close()
