"""Day-ahead charging response on a 15-minute grid."""

import cvxpy as cp
import numpy as np
import pandas as pd


class _ChargingProblem:
    """Construct the charging problem for the current daily sessions."""

    def __init__(self, sessions, windows):
        self.num_steps, self.resolution = 96, 15
        num_evs = len(sessions)
        start, stop = windows
        slots = np.arange(96)[:, None]
        self.active = (slots >= start) & (slots < stop)
        self.upper = self.active * sessions.charging_power.to_numpy()
        self.energy = cp.Parameter(num_evs, nonneg=True)
        price_response_coefficients = sessions.kappa.to_numpy()
        # Define the optimization variable
        p_EV = cp.Variable((self.num_steps, num_evs))
        price = cp.Parameter((self.num_steps, 1))

        self.x, self.price = p_EV, price
        constraints = [p_EV >= 0]
        power_penalty = 0
        for index, row in enumerate(sessions.itertuples()):
            constraints.append(p_EV[:, index] <= row.charging_power)
            power_penalty += cp.sum_squares(p_EV[:, index])
            # Only energy delivered during the realized window meets the request.
            # Positive tariffs and the quadratic cost minimize all other slots at zero.
            sum_power = cp.sum(p_EV[start[index] : stop[index], index]) * (
                self.resolution / 60
            )
            constraints.append(sum_power == self.energy[index])  # type: ignore
        weighted_price_cost = cp.sum(
            cp.multiply(
                cp.multiply(price, p_EV),
                price_response_coefficients.reshape(1, -1),
            )
        ) * (self.resolution / 60)
        cost_func = weighted_price_cost + 0.01 * power_penalty

        self.problem = cp.Problem(cp.Minimize(cost_func), constraints)  # type: ignore

    def solve(self, tariff, request):
        self.price.value = tariff[:, None]
        self.energy.value = request
        self.problem.solve(solver=cp.GUROBI, verbose=False, warm_start=True)
        if self.problem.status != cp.OPTIMAL:
            raise RuntimeError(self.problem.status)
        x = self.x.value
        energy_error = np.max(abs(0.25 * (self.active * x).sum(axis=0) - request))
        assert x is not None
        power_error = max(0.0, np.max(-x), np.max(x - self.upper))
        return x, energy_error, power_error


class EV:
    """Read dated charging sessions and solve the response for each day."""

    charging_problem = _ChargingProblem

    def __init__(
        self,
        data_path,
        ev_session_filename,
        price_response_coefficients_path,
        nonflex_load_path,
        dates,
        delayed_charging=False,
    ):
        self.dates = dates
        self.resolution = 15
        self.dt = self.resolution / 60
        self.ev_session_path = data_path / ev_session_filename
        self.ev_charging_sessions_df = pd.read_pickle(self.ev_session_path)
        self.price_response_coefficients = pd.read_pickle(
            data_path / price_response_coefficients_path
        )["coefficients"]
        self.nonflex_load = pd.read_pickle(data_path / nonflex_load_path)[
            "Nonfelx_load"
        ].to_numpy(float)[:-1]
        if (
            self.nonflex_load.shape != (96,)
            or not np.isfinite(self.nonflex_load).all()
            or np.any(self.nonflex_load < 0)
        ):
            raise ValueError("Expected 96 nonnegative loads and one midnight endpoint.")
        self.delayed_charging = delayed_charging
        self.prepare_sessions()
        self.current = None
        self.problem_parameters = None

    def prepare_sessions(self):
        """Prepare daily charging windows and read the recorded energy requests."""
        df = self.ev_charging_sessions_df
        start = pd.to_datetime(df["start_date_time"]).dt.tz_localize(None)
        stop = start + pd.to_timedelta(df["total_time"], unit="h")
        df["start_date_time"] = start.dt.round("15min")
        df["stop_date_time"] = stop.dt.round("15min")
        df["day"] = df["start_date_time"].dt.normalize()
        df = df.loc[df["day"].isin(self.dates)].copy()
        if df["day"].nunique() != len(self.dates):
            raise ValueError("Missing daily EV records for the requested period.")
        if df.ev_id.isna().any() or df.duplicated(["day", "ev_id"]).any():
            raise ValueError("Provide one session per EV identifier per day.")
        df["kappa"] = df.ev_id.map(self.price_response_coefficients)
        values = df[["total_energy", "charging_power", "kappa"]].to_numpy(float)
        if (
            not np.isfinite(values).all()
            or np.any(values < 0)
            or np.any(values[:, 1] == 0)
            or df.stop_date_time.isna().any()
        ):
            raise ValueError(
                "Check energy, power, timestamps and EV coefficient coverage."
            )

        slot = pd.Timedelta(minutes=self.resolution)
        df["total_time"] = df.stop_date_time - df.start_date_time
        delay = int(self.delayed_charging)
        df["start_slot"] = ((df.start_date_time - df.day) / slot).astype(int) + delay
        df["stop_slot"] = ((df.stop_date_time - df.day) / slot).astype(int) + delay
        if (df.stop_slot > 96).any() or (df.start_slot >= df.stop_slot).any():
            raise ValueError("Realized charging windows must fit within one day.")
        self.ev_charging_sessions_df = df
        self.daily_sessions = df.groupby("day", sort=False)
        # The daytime case excludes midnight to 06:00. Delayed sessions
        # can also occupy the final quarter hour.
        self.mask = np.ones(96, dtype=bool)
        self.mask[:24] = False
        self.mask[95] = self.delayed_charging
        if (df.start_slot < 24).any() or (
            not self.delayed_charging and (df.stop_slot > 95).any()
        ):
            raise ValueError(
                "Charging windows overlap the inactive daytime tariff slots."
            )

    def respond(self, day, tariff):
        """Use the session windows and energy requests recorded for this day."""
        current_df = self.daily_sessions.get_group(self.dates[day])
        self.sessions = current_df.set_index("ev_id", drop=False)
        parameters = current_df[
            ["start_slot", "stop_slot", "charging_power", "kappa"]
        ].to_numpy()
        if not np.array_equal(parameters, self.problem_parameters):  # type: ignore
            windows = current_df[["start_slot", "stop_slot"]].to_numpy(int).T
            self.current = self.charging_problem(current_df, windows)
            self.problem_parameters = parameters
        assert self.current is not None
        power, energy_error, power_error = self.current.solve(
            tariff, current_df.total_energy.to_numpy(float)
        )
        load = power.sum(axis=1)
        self.total_cost = self.dt * (tariff @ load)
        return load, energy_error, power_error
