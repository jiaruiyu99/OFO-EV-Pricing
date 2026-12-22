"""OFO-FS with grouped CVXPYLayers differentiation of daily EV charging."""

import gc
from time import perf_counter
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd
import torch
from cvxpylayers.torch import CvxpyLayer
from ev import EV

from ofo import OFO


class EVConvexFullSens(EV):
    """Solve the charging problem and provide its aggregate price-load Jacobian."""

    def __init__(
        self,
        *,
        fullsens_num_groups=100,
        fullsens_solver_args=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if fullsens_num_groups < 1:
            raise ValueError("fullsens_num_groups must be at least one.")
        self.fullsens_num_groups = fullsens_num_groups
        self.fullsens_solver_args = dict(fullsens_solver_args or {})
        self.num_steps = 96
        self.resolution = 15
        self.dt = self.resolution / 60

    @staticmethod
    def _stable_ev_groups(list_of_evs: list[Any], num_groups: int) -> list[list[Any]]:
        """Create fixed, reproducible groups based only on EV identity."""
        ordered_evs = sorted(list_of_evs, key=lambda ev: (type(ev).__name__, repr(ev)))
        active_group_count = min(num_groups, len(ordered_evs))
        return [
            ordered_evs[index::active_group_count]
            for index in range(active_group_count)
        ]

    def jacobian(self):
        """
        Use the same windows, realized requests and tariff as the physical response.
        """
        if self.current is None:
            raise RuntimeError("Compute the charging response before differentiation.")
        groups = self._stable_ev_groups(
            self.sessions.ev_id.tolist(), self.fullsens_num_groups
        )
        aggregate_jacobian = np.zeros((self.num_steps, self.num_steps), dtype=float)
        self.fullsens_group_ev_ids = [group.copy() for group in groups]
        self.fullsens_group_jacobian_norms = []
        self.fullsens_group_solve_seconds = []
        price_values = self.current.price.value
        requests = pd.Series(self.current.energy.value, index=self.sessions.index)
        for group_evs in groups:
            started_at = perf_counter()
            group_jacobian = self._differentiate_ev_group(
                group_evs, price_values, requests
            )
            elapsed = perf_counter() - started_at
            aggregate_jacobian += group_jacobian
            self.fullsens_group_jacobian_norms.append(
                float(np.linalg.norm(group_jacobian))
            )
            self.fullsens_group_solve_seconds.append(elapsed)
            del group_jacobian
            gc.collect()
        if not np.isfinite(aggregate_jacobian).all():
            raise RuntimeError("FullSens Jacobian contains non-finite values.")
        return aggregate_jacobian

    def _differentiate_ev_group(self, group_evs, price_values, requests):
        """Build and differentiate a separable group of charging problems."""
        num_group_evs = len(group_evs)
        p_ev = cp.Variable((self.num_steps, num_group_evs))
        price = cp.Parameter((self.num_steps, 1))
        constraints: list[cp.Constraint] = [p_ev >= 0]
        power_penalty: cp.Expression = cp.Constant(0.0)

        for ev_index, ev in enumerate(group_evs):
            # Use the same interval bounds and availability as the EV response.
            index = self.sessions.index.get_loc(ev)
            assert self.current is not None
            constraints.append(p_ev[:, ev_index] <= self.current.upper[:, index])
            power_penalty += cp.sum_squares(p_ev[:, ev_index])
            session_power = (
                cp.sum(cp.multiply(self.current.active[:, index], p_ev[:, ev_index]))
                * self.dt
            )
            constraints.append(session_power == requests.loc[ev])

        coefficients = self.sessions.loc[group_evs, "kappa"].to_numpy(float)
        weighted_price_cost = (
            cp.sum(cp.multiply(cp.multiply(price, p_ev), coefficients.reshape(1, -1)))
            * self.dt
        )
        problem = cp.Problem(
            cp.Minimize(weighted_price_cost + 0.01 * power_penalty), constraints
        )
        if not problem.is_dpp():
            raise RuntimeError("The FullSens EV group problem is not DPP.")

        layer = CvxpyLayer(problem, parameters=[price], variables=[p_ev])
        price_tensor = torch.tensor(
            price_values.copy(), dtype=torch.double, requires_grad=True
        )
        group_load = layer(price_tensor, solver_args=self.fullsens_solver_args)[0].sum(
            dim=1
        )

        jacobian_rows = []
        for output_index in range(self.num_steps):
            gradient = torch.autograd.grad(
                group_load[output_index],
                price_tensor,
                retain_graph=output_index < self.num_steps - 1,
                create_graph=False,
            )[0]
            jacobian_rows.append(gradient.squeeze(-1))

        return torch.stack(jacobian_rows).detach().cpu().numpy()


class OFOFullSens(OFO):
    """Use the received Jacobian directly in the price projection."""

    def set_full_sensitivity(self, sensitivity_matrix):
        if sensitivity_matrix.shape != self.H.shape:
            raise ValueError("Unexpected aggregate Jacobian dimensions.")
        self.H = sensitivity_matrix.copy()
        self.h = self.H.flatten(order="F").reshape(-1, 1)
