"""One-dimensional bar with one crack field: cohesive law of each mechanism (Section 6.2).

The bar is solved by a program of its own, without DOLFINx, in units of the length l, the strength and the critical
strain. It is 20 l long, and one element in the middle has 0.99 of the strength.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded

from ..constitutive import RESIDUAL_STIFFNESS
from ..material import hta_6376, im7_8552
from ..output import append_row, read_rows, run_parameters, write_json
from .cohesive import compare_with_linear_law


@dataclass(frozen=True)
class Bar:
    a1: float
    length: float = 20.0
    ell: float = 1.0
    elements: int = 400

    def __post_init__(self):
        points, weights = np.polynomial.legendre.leggauss(3)
        basis = np.column_stack(((1 - points) / 2, (1 + points) / 2))
        coefficient = np.full((self.elements, 1), self.a1)
        coefficient[self.elements // 2] /= 0.99**2
        coordinates = np.linspace(0, self.length, self.elements + 1)
        half_gauge = np.pi * self.ell / 2
        gauge = np.maximum(0, np.minimum(coordinates[1:], self.length / 2 + half_gauge)
                           - np.maximum(coordinates[:-1], self.length / 2 - half_gauge))
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "weights", weights / 2)
        object.__setattr__(self, "coefficients", coefficient)
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "gauge_lengths", gauge)

    @property
    def crack_coefficient(self):
        return self.a1 / 2

    @property
    def he(self):
        return self.length / self.elements

    def quadrature_values(self, phi):
        return np.column_stack((phi[:-1], phi[1:])) @ self.basis.T

    def denominator(self, intact):
        return self.coefficients + (2 - self.coefficients) * intact**2

    def stiffness(self, phi):
        intact = 1 - self.quadrature_values(phi)
        omega = 2 * intact**2 / self.denominator(intact)
        weights = RESIDUAL_STIFFNESS + (1 - RESIDUAL_STIFFNESS) * omega
        return weights @ self.weights

    def crack(self, phi):
        intact = 1 - self.quadrature_values(phi)
        gradient = np.diff(phi) / self.he
        return self.crack_coefficient * self.he * (
            np.sum((1 - intact**2) @ self.weights) + self.ell**2 * np.dot(gradient, gradient)
        )

    def derivatives(self, phi, strain):
        intact = 1 - self.quadrature_values(phi)
        d = self.denominator(intact)
        a = self.coefficients
        retained = 1 - RESIDUAL_STIFFNESS
        first = -4 * retained * a * intact / d**2
        second = 4 * retained * a * (d - 4 * (2 - a) * intact**2) / d**3
        elastic = strain[:, None]**2
        surface = self.crack_coefficient
        density_gradient = elastic * first + 2 * surface * intact
        density_hessian = elastic * second - 2 * surface
        gradient_values = self.he * ((density_gradient * self.weights) @ self.basis)
        gradient_stiffness = 2 * surface * self.ell**2 / self.he
        flux = gradient_stiffness * np.diff(phi)
        gradient_values[:, 0] -= flux
        gradient_values[:, 1] += flux
        gradient = np.r_[gradient_values[:, 0], 0.] + np.r_[0., gradient_values[:, 1]]
        weighted = self.he * density_hessian * self.weights
        diagonal_left = weighted @ self.basis[:, 0]**2 + gradient_stiffness
        diagonal_right = weighted @ self.basis[:, 1]**2 + gradient_stiffness
        diagonal = np.r_[diagonal_left, 0.] + np.r_[0., diagonal_right]
        off_diagonal = weighted @ (self.basis[:, 0] * self.basis[:, 1]) - gradient_stiffness
        return gradient, diagonal, off_diagonal

    def energy_difference(self, candidate, previous, strain):
        """Compute the change directly so the projected line search resolves small steps."""
        old = 1 - self.quadrature_values(previous)
        delta = self.quadrature_values(candidate - previous)
        new = old - delta
        difference_of_squares = -delta * (new + old)
        delta_weight = (1 - RESIDUAL_STIFFNESS) * 2 * self.coefficients * difference_of_squares / (
            self.denominator(new) * self.denominator(old)
        )
        material = strain[:, None]**2 * delta_weight
        surface = -self.crack_coefficient * difference_of_squares
        gradient = np.dot(np.diff(candidate - previous), np.diff(candidate) + np.diff(previous))
        return (self.he * np.sum((material + surface) @ self.weights)
                + self.crack_coefficient * self.ell**2 * gradient / self.he)

    def response(self, phi, opening):
        stiffness = self.stiffness(phi)
        traction = opening / np.sum(self.gauge_lengths / stiffness)
        return traction, traction / stiffness


def minimise_damage(bar, phi, lower, strain, *, shifted=False):
    """Projected Newton method for the bounds lower <= phi <= 1.

    With `shifted`, an indefinite Hessian is made positive definite by a multiple of the unit matrix; without, the
    gradient replaces the Newton direction. The shift is needed on fine meshes.
    """
    limit = 2000 if shifted else 200
    for iteration in range(limit + 1):
        gradient, diagonal, off_diagonal = bar.derivatives(phi, strain)
        projected = np.clip(phi - gradient, lower, 1) - phi
        if np.linalg.norm(projected, ord=np.inf) <= 1e-12:
            return phi, iteration, None
        if iteration == limit:
            break
        fixed = ((phi <= lower) & (gradient > 0)) | ((phi >= 1) & (gradient < 0)) | (lower == 1)
        free = np.flatnonzero(~fixed)
        band = np.zeros((2, len(free)))
        band[0] = diagonal[free]
        adjacent = np.diff(free) == 1
        band[1, :-1][adjacent] = off_diagonal[free[:-1][adjacent]]
        direction = np.zeros_like(phi)
        try:
            factor = cholesky_banded(band, lower=True)
        except np.linalg.LinAlgError:
            factor = None
            if shifted:
                shift = 1e-8 * np.max(np.abs(band[0]), initial=0.)
                unshifted = band[0].copy()
                while np.isfinite(shift) and shift > 0:
                    band[0] = unshifted + shift
                    try:
                        factor = cholesky_banded(band, lower=True)
                        break
                    except np.linalg.LinAlgError:
                        shift *= 10
                if factor is None:
                    return phi, iteration + 1, "No shift makes the Hessian positive definite"
        if factor is not None:
            direction[free] = cho_solve_banded((factor, True), -gradient[free])
        else:
            direction[free] = -gradient[free]
        for halving in range(51):
            candidate = np.clip(phi + 2.0**-halving * direction, lower, 1)
            descent = np.dot(gradient, candidate - phi)
            if descent < 0 and bar.energy_difference(candidate, phi, strain) <= 1e-4 * descent:
                phi = candidate
                break
        else:
            return phi, iteration + 1, "The line search failed after 50 halvings"
    return phi, limit, f"Newton's method exceeded {limit} steps"


def solve(bar, base, record, *, shifted=False):
    """Increments of the gauge opening until the stress has fallen to 0.1 of the strength."""
    phi = np.zeros(bar.elements + 1)
    opening, step, increment, peak, opening_at_peak = 0.0, 0, base, 0.0, 0.0
    passed_peak = False
    onset_limit = np.sqrt(0.9) * 0.99 * 200 * base
    while True:
        if not passed_peak and opening + increment >= onset_limit:
            increment = min(increment, base / 2)
        trial = opening + increment
        previous = phi.copy()
        old_traction, _ = bar.response(previous, opening)
        trial_traction, _ = bar.response(previous, trial)
        residual_start = abs(trial_traction - old_traction)
        iterations = 0
        converged = damage_failed = False
        reason = "Alternate minimisation exceeded 1000 alternations"
        for j in range(1, 1001):
            traction, strain = bar.response(phi, trial)
            answer, count, failure = minimise_damage(bar, phi, previous, strain, shifted=shifted)
            iterations += count
            if failure:
                reason, damage_failed = failure, True
                break
            change = np.max(np.abs(answer - phi))
            phi = answer
            bar_stress = bar.stiffness(phi) * strain
            residual = np.linalg.norm(np.r_[np.diff(bar_stress), bar_stress[-1] - traction])
            if change <= 1e-4 and residual <= 1e-8 * residual_start:
                if np.any(phi != previous):  # third condition of Eq. (32)
                    gradient = bar.derivatives(phi, strain)[0]
                    projected = np.clip(gradient, phi - 1, phi - previous)
                    crack = bar.derivatives(phi, np.zeros_like(strain))[0]
                    if np.linalg.norm(projected) > 1e-6 * np.linalg.norm(crack):
                        continue
                converged = True
                break
        if not converged:
            phi = previous
            if damage_failed or increment <= base / 64:
                return "stopped_unconverged", step, opening, reason
            increment = max(base / 64, increment / 2)
            continue
        accepted_increment = increment
        if j <= 10:
            increment = min(16 * base, 2 * increment)
        opening, step = trial, step + 1
        traction, strain = bar.response(phi, opening)
        end = bar.he * np.sum(strain)
        if traction > peak:
            peak, opening_at_peak = traction, opening
        elif traction < peak:
            passed_peak = True
        record({
            "number": step, "opening": opening, "end_displacement": end, "traction": traction,
            "separation": end - bar.length * traction,
            "elastic_energy": traction * end, "crack_energy": bar.crack(phi),
            "alternations": j, "damage_iterations": iterations, "increment": accepted_increment,
        })
        if opening > opening_at_peak and traction <= 0.1:
            return "completed", step, opening, "The stress fell to 0.1 of the strength"


def run(case, output, comm, mesh=None):
    """`mechanism`: f, n, L or T. `elements_per_length`: elements per regularisation length."""
    if comm.size != 1:
        raise ValueError("The bar runs on one process")
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    ply = {"IM7/8552": im7_8552, "HTA/6376": hta_6376}[case["material"]]()
    fracture, elastic = ply.fracture(), ply.elasticity()
    index = "fnLT".index(case["mechanism"])
    modulus = (ply.E1, ply.E2, elastic.G12, elastic.G23)[index]
    ell, toughness, threshold = case["length_scale"], fracture.toughnesses[min(index, 2)], fracture.thresholds[index]
    strength = np.sqrt(2 * modulus * threshold)
    coefficient = 2 * toughness / (np.pi * ell * threshold)
    displacement_scale, energy_scale = ell * strength / modulus, ell * threshold
    bar = Bar(coefficient, elements=20 * case["elements_per_length"])
    write_json(output / "params.json", run_parameters(comm, {
        **case, "elements": bar.elements, "modulus": modulus, "strength": strength, "threshold": threshold,
        "toughness": toughness, "a": coefficient}))
    history = output / "history.csv"
    history.unlink(missing_ok=True)
    scales = {**dict.fromkeys(("opening", "end_displacement", "separation", "increment"), displacement_scale),
              **dict.fromkeys(("elastic_energy", "crack_energy"), energy_scale), "traction": strength}
    status, step, load, reason = solve(
        bar, np.pi / 200, lambda row: append_row(history, {key: value * scales.get(key, 1) for key, value in row.items()}),
        shifted=case.get("shifted_hessian", False))
    write_json(output / "cohesive_law.json", compare_with_linear_law(read_rows(history), float(strength), toughness))
    write_json(output / "status.json", {"status": status, "step": step, "load": load * displacement_scale, "reason": reason,
                                        "wall_time_seconds": perf_counter() - start})
