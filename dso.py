"""Distribution system operator coordinating the daily price-design loop."""

from time import perf_counter

import numpy as np
import pandas as pd


class DSO:
    """Set tariffs, collect aggregate measurements and record performance."""

    def __init__(
        self, simulator, controller, reference, background, fixed_tariff, args
    ):
        self.simulator = simulator
        self.controller = controller
        self.args = args
        self.dates = args.dates
        self.ref = reference
        self.base = background
        self.mask = simulator.mask
        self.fixed_tariff = fixed_tariff

    def initialize_simulation(self):
        """
        Choose the benchmark or initialize the controller and two starting tariffs.
        """
        a = self.args
        self.loads, self.errors, self.updates = [], [], []
        self.simulation_costs, self.weight_lists = [], []
        self.iteration_timing, self.controller_timing = [], []
        self.sensitivity_matrix_norm = []
        self.fullsens_group_solve_seconds = []
        if self.fixed_tariff is not None:
            self.prices = [self.fixed_tariff] * len(self.dates)
            return
        self.prices = [np.asarray(a.p_past_initial), np.asarray(a.p_initial)]

    def run_simulation(self):
        """Use two measured days to set the tariff for the next delivery day."""
        for i, date in enumerate(self.dates):
            start = perf_counter()
            weights = np.zeros(96)
            phase = "fixed"
            if self.controller is not None:
                if i < 2:
                    phase = ("initialization_previous", "initialization_current")[i]
                    weights.fill(self.controller.step_size)
                else:
                    phase = "online"
                    previous = self.controller.H
                    if self.args.method == "full":
                        self.controller.set_full_sensitivity(self.simulator.jacobian())
                        self.fullsens_group_solve_seconds.append(
                            self.simulator.fullsens_group_solve_seconds.copy()
                        )
                    started = perf_counter()
                    price, info = self.controller.update(i - 2, self.prices, self.loads)
                    elapsed = perf_counter() - started
                    self.prices.append(price)
                    self.updates.append(info)
                    weights = self.controller.alpha.copy()
                    _, status, osl, lop, _, _ = info
                    self.controller_timing.append(
                        dict(
                            iteration=i - 1,
                            sensitivity_learning_seconds=osl,
                            lop_solver_seconds=lop,
                            solver_status=status,
                            controller_postprocess_seconds=max(
                                0.0, elapsed - osl - lop
                            ),
                            total_controller_seconds=elapsed,
                        )
                    )
                    if self.args.method not in ("full", "frozen"):
                        norm = np.linalg.norm(previous)
                        change = np.linalg.norm(self.controller.H - previous)
                        self.sensitivity_matrix_norm.append(
                            change / norm if norm else np.nan
                        )

            ev_start = perf_counter()
            load, energy_error, power_error = self.simulator.respond(i, self.prices[i])
            ev_seconds = perf_counter() - ev_start
            self.simulation_costs.append(self.simulator.total_cost)
            self.loads.append(load + self.base)
            self.weight_lists.append(weights)
            self.errors.append((energy_error, power_error))
            if self.controller is not None and not self.args.pattern:
                timing = self.controller_timing[-1] if phase == "online" else {}
                self.iteration_timing.append(
                    dict(
                        iteration=i,
                        phase=phase,
                        simulation_time=date,
                        controller_seconds=timing.get("total_controller_seconds", 0.0),
                        sensitivity_learning_seconds=timing.get(
                            "sensitivity_learning_seconds", 0.0
                        ),
                        lop_solver_seconds=timing.get("lop_solver_seconds", 0.0),
                        controller_postprocess_seconds=timing.get(
                            "controller_postprocess_seconds", 0.0
                        ),
                        ev_simulation_seconds=ev_seconds,
                        total_iteration_seconds=perf_counter() - start,
                    )
                )

    def save_results(self, output_path, prefix):
        """Store daily EV bills, quarter-hourly measurements and controller logs."""
        output_path.mkdir(parents=True, exist_ok=True)
        filename = f"{prefix}price_designer_results_{self.dates[0]:%Y%m%d_%H%M}.pkl"
        slots = pd.date_range(self.dates[0], periods=96 * len(self.dates), freq="15min")
        results = {
            "costs": np.array(self.simulation_costs),
            "cost_time": self.dates,
            "loads": np.array(self.loads).flatten(),
            "loads_time": slots,
            "prices": np.array(self.prices).flatten(),
            "price_time": slots,
            "weights": np.array(self.weight_lists),
            "weights_time": slots,
        }
        if self.controller is not None:
            if not self.args.pattern:
                results["iteration_timing"] = self.iteration_timing
                results["controller_timing"] = self.controller_timing
            if self.args.method == "full":
                results["fullsens_group_solve_seconds"] = (
                    self.fullsens_group_solve_seconds
                )
            else:
                results["sensitivity_matrix_norm"] = self.sensitivity_matrix_norm
                results["sensitivity_matrix"] = self.controller.H

        reports = {}
        if (
            self.updates
            and not self.args.pattern
            and not getattr(self.args, "soft", False)
        ):
            reports["capacity.csv"] = self.capacity_report()
        if getattr(self.args, "soft", False):
            report = pd.DataFrame(
                self.errors, columns=["max_energy_error_kwh", "max_power_error_kw"]
            )
            report.insert(0, "delivery_date", self.dates.date)
            reports["residuals.csv"] = report
        for suffix in reports:
            if (output_path / (prefix + suffix)).exists():
                raise FileExistsError("Choose an unused output prefix.")
        with (output_path / filename).open("xb") as file:
            pd.to_pickle(results, file)  # type: ignore
        for suffix, report in reports.items():
            report.to_csv(output_path / (prefix + suffix), index=False, mode="x")
        print("Saved", output_path / filename)

    def capacity_report(self):
        """Pair each prediction with the following delivery day's measured load."""
        rows = []
        for i, (ok, status, _, _, applied, candidate) in enumerate(self.updates, 2):
            row = dict(
                delivery_date=self.dates[i].date(),
                solver_status=status,
                used_unsuccessful_iterate=not ok,
                feedback_peak_kw=max(self.loads[i - 1]),
            )
            for label, values in (
                ("candidate_predicted", candidate),
                ("applied_predicted", applied),
                ("realized", self.loads[i]),
            ):
                excess = values - self.args.uniform_l_max
                row[f"{label}_peak_kw"] = values.max()
                row[f"{label}_max_excess_kw"] = max(0.0, excess.max())  # type: ignore
                row[f"{label}_above_limit_slots"] = np.count_nonzero(excess > 1e-6)  # type: ignore
                row[f"{label}_below_zero_slots"] = np.count_nonzero(values < -1e-6)  # type: ignore
            rows.append(row)
        return pd.DataFrame(rows)
