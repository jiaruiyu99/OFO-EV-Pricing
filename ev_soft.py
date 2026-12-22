"""Smooth EV response for Eq. (11d)."""

import cvxpy as cp
import numpy as np
from ev import EV


class SoftChargingProblem:
    """Solve the smooth EV objective in Eq. (11d) with Clarabel."""

    def __init__(self, sessions, windows):
        start, stop = windows
        slots = np.arange(96)[:, None]
        self.active = (slots >= start) & (slots < stop)
        self.upper = self.active * sessions.charging_power.to_numpy()
        self.smoothing_epsilon = 0.1
        self.rho_eq = self.rho_ineq = 1000.0
        self.solver = cp.CLARABEL
        self.price = cp.Parameter((96, 1))
        self.energy = cp.Parameter(len(sessions), nonneg=True)
        self.p_EV = cp.Variable(self.active.shape)

        def softplus(expression: cp.Expression) -> cp.Expression:
            """Numerically stable CVXPY representation of s_epsilon(expression)."""
            return self.smoothing_epsilon * cp.logistic(
                expression / self.smoothing_epsilon
            )

        # The energy target d_i in Eq. (11d) is the requested kWh divided by the slot
        # length.
        dt = 0.25
        residual = (
            cp.sum(cp.multiply(self.active, self.p_EV), axis=0) - self.energy / dt
        )
        constraint_penalty = self.rho_eq * cp.sum_squares(residual)
        constraint_penalty += self.rho_ineq * cp.sum_squares(softplus(-self.p_EV))
        constraint_penalty += self.rho_ineq * cp.sum_squares(
            softplus(self.p_EV - self.upper)
        )
        coefficients = sessions.kappa.to_numpy().reshape(1, -1)
        weighted_price_cost = dt * cp.sum(
            cp.multiply(cp.multiply(self.price, self.p_EV), coefficients)
        )
        cost_func = (
            weighted_price_cost + 0.01 * cp.sum_squares(self.p_EV) + constraint_penalty
        )
        self.problem = cp.Problem(cp.Minimize(cost_func))

    def solve(self, tariff, request):
        self.price.value = tariff[:, None]
        self.energy.value = request
        options = dict(
            solver=self.solver,
            verbose=False,
            warm_start=True,
            tol_gap_abs=1e-7,
            tol_gap_rel=1e-7,
            tol_feas=1e-7,
        )
        problem = self.problem
        problem.solve(**options)
        if problem.status != cp.OPTIMAL or self.p_EV.value is None:
            raise RuntimeError(f"Soft EV optimization failed: {problem.status}")
        x = self.p_EV.value
        energy_error = np.max(np.abs(0.25 * (self.active * x).sum(axis=0) - request))
        power_error = max(0.0, np.max(-x), np.max(x - self.upper))
        return x, energy_error, power_error


class EVSoft(EV):
    charging_problem = SoftChargingProblem
