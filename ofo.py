"""Tariff initialization, online sensitivity learning and projected price updates."""

from time import perf_counter

import casadi as ca
import numpy as np


def perturb_initial_tariffs(prices, lower, upper, seed: int) -> np.ndarray:
    """Perturb both starting tariffs and enforce the price bounds."""
    prices = np.asarray(prices, dtype=float)
    noise = np.random.RandomState(seed).normal(0.0, 0.02, size=prices.shape)
    return np.clip(prices + noise, lower, upper)


def random_H_initialization(
    dim_input: int,
    dim_output: int,
    random_scale: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Draw all entries from N(0, random_scale**2), without imposing signs.

    Unlike structured initialization, diagonal entries are random too. A local
    generator keeps this draw independent of other simulation randomness.
    """
    if dim_input <= 0 or dim_output <= 0:
        raise ValueError("The sensitivity dimensions must be positive.")
    if not np.isfinite(random_scale) or random_scale < 0:
        raise ValueError("Random initialization scale must be finite and non-negative.")
    return np.random.default_rng(seed).normal(
        loc=0.0, scale=random_scale, size=(dim_output, dim_input)
    )


def structured_H_initialization(
    dim_input: int,
    dim_output: int,
    diagonal_scale: float = 100.0,
    random_scale: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Create a reproducible, model-free initial load-price sensitivity.

    The negative diagonal encodes only the generic sign assumption that raising a
    price tends to reduce the load at the same time. Small zero-mean off-diagonal
    perturbations avoid imposing an EV availability or load-shifting model.
    """
    if dim_input <= 0 or dim_output <= 0:
        raise ValueError("The sensitivity dimensions must be positive.")
    if diagonal_scale < 0 or random_scale < 0:
        raise ValueError("Sensitivity initialization scales must be non-negative.")

    rng = np.random.default_rng(seed)
    H_initialization = rng.normal(
        loc=0.0,
        scale=random_scale,
        size=(dim_output, dim_input),
    )
    diagonal_indices = np.arange(min(dim_input, dim_output))
    H_initialization[diagonal_indices, diagonal_indices] = -diagonal_scale
    return H_initialization


class OFO:
    """Track the aggregate Jacobian and solve one linearized projection per update."""

    def __init__(
        self,
        p_ref,
        H_initialization,
        mask,
        step_size,
        l_max,
        noise_measurement,
        measurement_noise_floor,
        noise_process,
        sigma_h,
        cost_weight,
        anneal_offset,
        anneal_exponent,
        seed,
        method,
    ):
        self.ref = p_ref
        self.H = H_initialization.copy()
        self.mask = mask
        self.method = method
        self.step_size = step_size
        self.anneal_offset = anneal_offset
        self.anneal_exponent = anneal_exponent
        self.noise_measurement = noise_measurement
        self.measurement_noise_floor = measurement_noise_floor
        self.noise_process = noise_process
        self.cost_weight = cost_weight
        self.dim_input = self.dim_output = n = len(p_ref)
        self.rng = np.random.default_rng(seed)
        # Stack the columns of H so each price interval occupies one block.
        self.h = self.H.flatten("F").reshape(-1, 1)
        # Only online learning uses the full covariance of vec(H).
        self.sigma_h = (
            None if method in ("frozen", "full") else np.eye(self.h.size) * sigma_h
        )
        self.p_min, self.p_max, self.l_max = [
            np.full(n, x) for x in (0.001, 1.0, l_max)
        ]
        self.build_solver()

    def get_measurement_noise_covariance(
        self, dp: np.ndarray, dimension: int
    ) -> np.ndarray:
        """Return the load measurement covariance including the noise floor."""
        variance = (
            self.measurement_noise_floor**2
            + (self.noise_measurement * np.linalg.norm(dp)) ** 2
        )
        return np.eye(dimension) * variance

    def online_sensitivity_learning(
        self,
        p_current: np.ndarray,
        p_previous: np.ndarray,
        feedback: np.ndarray,
        l_previous: np.ndarray,
    ) -> None:
        """Update the vectorized sensitivity estimate using two price-load pairs."""
        dp = (p_current - p_previous).reshape(-1, 1)
        if not np.any(dp):
            # Identical applied prices provide no new sensitivity information.
            return
        dl = (feedback - l_previous).reshape(-1, 1)
        m = dl.shape[0]

        # The measurement model is dl = dP @ vec(H) + measurement noise.
        dP = np.kron(dp.T, np.eye(m))
        self.K = self.sigma_h.dot(dP.T).dot(  # type: ignore
            np.linalg.inv(
                dP.dot(self.sigma_h).dot(dP.T)
                + self.get_measurement_noise_covariance(dp=dp, dimension=m)
            )
        )
        self.h = self.h + self.K.dot(dl - dP.dot(self.h))
        self.sigma_h = (
            self.sigma_h
            - self.K.dot(dP).dot(self.sigma_h)
            + np.eye(self.sigma_h.shape[0])
            * (self.noise_process * np.linalg.norm(dp)) ** 2
        )

        # Restore load rows and price columns for the linearized projection.
        self.H = self.h.reshape(self.H.shape, order="F")

    def load_penalty(self):
        return 0

    def set_projection_constraints(self):
        """Constrain both prices and predicted loads."""
        self.con = ca.vertcat(
            self.p + self.alpha_sym * self.w,
            self.l + self.alpha_sym * self.H_Jac.reshape(self.H.shape) @ self.w,
        )
        self.ubg = self.p_max.tolist() + self.l_max.tolist()
        self.lbg = self.p_min.tolist() + [0.0] * self.dim_input

    def build_solver(self):
        # Differentiate the smoothed peak and same-load expenditure term.
        # Output prices
        self.p = ca.MX.sym("p", self.dim_output)  # type: ignore
        # Input loads, the feedback
        self.l = ca.MX.sym("l", self.dim_input)  # type: ignore
        # Sensitivity matrix
        self.H_Jac = ca.MX.sym("H_Jac", self.dim_output * self.dim_input)  # type: ignore
        # Step size
        self.alpha_sym = ca.MX.sym("alpha", 1)  # type: ignore

        self.param = ca.vertcat(self.p, self.l, self.alpha_sym, self.H_Jac)
        phi = (
            10 * ca.logsumexp(self.l / 10)
            + self.cost_weight * ca.dot(self.p - self.ref, self.l) ** 2
        )
        phi += self.load_penalty()
        gradient = ca.gradient(phi, ca.vertcat(self.p, self.l))
        self.w = ca.MX.sym("w", self.dim_output)  # type: ignore
        H = ca.horzcat(np.eye(self.dim_output), self.H_Jac.reshape(self.H.shape).T)

        v = self.w + H @ gradient
        objective = ca.dot(v, v)
        self.set_projection_constraints()
        QP_problem = {"x": self.w, "f": objective, "g": self.con, "p": self.param}
        # Set options for solver
        self.options = {
            "ipopt.print_level": 0,
            "ipopt.mu_init": 0.01,
            "ipopt.tol": 1e-8,
            "ipopt.warm_start_init_point": "yes",
            "ipopt.warm_start_bound_push": 1e-9,
            "ipopt.warm_start_bound_frac": 1e-9,
            "ipopt.warm_start_slack_bound_frac": 1e-9,
            "ipopt.warm_start_slack_bound_push": 1e-9,
            "ipopt.warm_start_mult_bound_push": 1e-9,
            "ipopt.mu_strategy": "adaptive",
            "print_time": False,
            "verbose": False,
            "expand": False,
            "ipopt.max_cpu_time": 10,
        }
        self.solver = ca.nlpsol("QP_solver", "ipopt", QP_problem, self.options)

    def update(self, k, prices, loads):
        p, l = prices[-1], loads[-1]  # noqa: E741
        start = perf_counter()
        if self.method not in ("full", "frozen"):
            self.online_sensitivity_learning(
                p_current=p,
                p_previous=prices[-2],
                feedback=l,
                l_previous=loads[-2],
            )
        elapsed = (
            perf_counter() - start if self.method not in ("full", "frozen") else 0.0
        )
        alpha = self.step_size
        if self.method != "constant":
            shift = self.anneal_offset + 1
            alpha *= (shift / (shift + k)) ** self.anneal_exponent
        self.alpha = self.mask * alpha
        param = ca.vertcat(p, l, alpha, self.H.flatten("F"))
        start = perf_counter()
        sol = self.solver(
            x0=np.where(self.mask, 0.99 * p, 0.0), p=param, lbg=self.lbg, ubg=self.ubg
        )
        duration = perf_counter() - start
        stats = self.solver.stats()
        # A finite termination candidate can still guide the price update.
        w = np.asarray(sol["x"]).ravel()
        if not np.isfinite(w).all():
            raise ArithmeticError(stats["return_status"])
        noise = self.rng.normal(0, 0.01, len(p))
        new = np.clip(p + self.mask * (alpha * w + noise), self.p_min, self.p_max)
        return new, (
            stats["return_status"] in ("Solve_Succeeded", "Solved_To_Acceptable_Level"),
            stats["return_status"],
            elapsed,
            duration,
            l + self.H @ (new - p),
            l + alpha * (self.H @ w),
        )
