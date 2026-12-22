"""Run the EV charging price-design case study."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import tyro
from ev import EV

from dso import DSO
from ofo import OFO, perturb_initial_tariffs


@dataclass
class PriceDesignArgs:
    ##############  Simulation parameters ##############
    data_path: Path
    """Folder containing the session and profile files."""
    ev_session_filename: str
    """Daily EV charging sessions."""
    real_tariff: Path = Path("initial_tariffs.pkl")
    """Trusted tariff pickle relative to data_path or an absolute path."""
    nonflex_load_path: Path = Path("nonflex_load.pkl")
    price_response_coefficients_path: Path = Path("price_response_coefficients.pkl")
    sim_start: str = "2020-02-01"
    """First simulation day, inclusive."""
    sim_end: str = "2020-05-31"
    """Last simulation day, inclusive."""
    # The nominal case uses historical initialization and the recorded windows.
    method = "ofo"
    pattern = False
    static = False

    ##############  OFO parameters ##############
    uniform_l_max: float = 750.0
    """Feeder capacity in kW."""
    step_size: float = 0.0005
    """Initial step size for the price update."""
    cost_weight: float = 0.0002
    """Weight on the squared cost deviation."""
    anneal_offset: float = 20.0
    """Time offset in the shifted-polynomial schedule."""
    anneal_exponent: float = 0.6
    """Exponent of the diminishing step size."""
    ##############  Sensitivity learning parameters ##############
    history: Literal[60, 120] = 120
    """Select the precomputed historical matrix for this many days."""
    model_name: str = ""
    """Optional filename of a trusted pickle containing the historical matrix B1."""
    sigma_h: float | None = None
    """Initial covariance multiplier. Defaults to 1000."""
    noise_measurement: float = 10.0
    """Measurement noise coefficient."""
    measurement_noise_floor: float = 20.0
    """Minimum measurement standard deviation in kW."""
    noise_process: float = 100.0
    """Process noise coefficient."""
    osl_probe_seed: int = 0
    """Seed for the excitation applied at every update."""
    change_start_point_seed: Literal[0, 2, 42] | None = None
    """Leave unset for the nominal initial tariffs."""

    ##############  Output parameters ##############
    output_path: Path = Path("../runs")
    """Directory for the simulation results."""
    output_prefix: str = "ofo"
    """Prefix for the timestamped results and diagnostic files."""

    def __post_init__(self):
        if self.sigma_h is None:
            self.sigma_h = 1000.0
        for key in (
            "uniform_l_max",
            "step_size",
            "measurement_noise_floor",
            "sigma_h",
            "noise_process",
            "noise_measurement",
            "cost_weight",
            "anneal_offset",
            "anneal_exponent",
        ):
            value = getattr(self, key)
            if (
                not np.isfinite(value)
                or value < 0
                or (
                    value == 0
                    and key
                    in (
                        "uniform_l_max",
                        "step_size",
                        "measurement_noise_floor",
                        "sigma_h",
                    )
                )
            ):
                raise ValueError(f"Invalid value for {key}")
        if self.pattern and self.static:
            raise ValueError("Choose a stationary or changing availability schedule.")
        if (
            not self.output_prefix
            or Path(self.output_prefix).name != self.output_prefix
        ):
            raise ValueError(
                "Use output_path for the directory and output_prefix for the filename."
            )
        self.dates = pd.date_range(self.sim_start, self.sim_end, freq="D")
        if len(self.dates) < 2:
            raise ValueError("Price initialization requires at least two days.")
        self.output_prefix = self.output_prefix.rstrip("_") + "_"
        filename = (
            f"{self.output_prefix}price_designer_"
            + f"results_{self.dates[0]:%Y%m%d_%H%M}.pkl"
        )
        if (self.output_path / filename).exists():
            raise FileExistsError("Choose an unused output prefix.")
        self.p_past_initial, self.p_initial = load_initial_tariffs(
            self.data_path / self.real_tariff
        )
        self.p_ref = np.array(self.p_past_initial)
        if self.change_start_point_seed is not None and self.method not in (
            "reference",
            "mpec",
        ):
            self.p_initial, self.p_past_initial = perturb_initial_tariffs(
                [self.p_initial, self.p_past_initial],
                0.001,
                1.0,
                self.change_start_point_seed,
            ).tolist()
        self.initialize_sensitivity()

    def initialize_sensitivity(self):
        if not self.model_name:
            suffix = "_60days" if self.history == 60 else ""
            self.model_name = f"model_params_hist_reallarge_nonflex1{suffix}.pkl"
        model_path = Path(self.data_path, self.model_name)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Missing historical model {model_path}."
                + " Run script_online_sensitivity_learning_with_hist_data.py"
                + " first or supply --model-name."
            )
        read_data = pd.read_pickle(model_path)
        self.H_initialization = np.asarray(read_data["B1"], dtype=float)
        if (
            self.H_initialization.shape != (96, 96)
            or not np.isfinite(self.H_initialization).all()
        ):
            raise ValueError("B1 must be a finite 96 by 96 load-price matrix.")
        if (
            "matrix_convention" in read_data
            and read_data["matrix_convention"] != "delta_load = B1 @ delta_price"
        ):
            raise ValueError("Expected B1 with load rows and price columns.")
        if "history_days" in read_data and read_data["history_days"] != self.history:
            raise ValueError("Model length does not match --history.")


def load_initial_tariffs(real_tariff: Path):
    """Convert the two daily price vectors from centimes to CHF per kWh."""
    real_tariff_data = pd.read_pickle(real_tariff)
    p_past_initial = (real_tariff_data["day1"] / 100).tolist()
    p_initial = (real_tariff_data["day2"] / 100).tolist()
    prices = np.asarray([p_past_initial, p_initial], dtype=float)
    if (
        prices.shape != (2, 96)
        or not np.isfinite(prices).all()
        or np.any((prices < 0.001) | (prices > 1))
    ):
        raise ValueError("Expected 96 valid prices per day in centimes/kWh.")
    return p_past_initial, p_initial


def columns(frame, keys):
    data = frame[keys.split()].to_numpy(float)
    if not len(data) or not np.isfinite(data).all():
        raise ValueError("Expected finite numeric values in " + keys)
    return data.T


def main() -> None:
    price_design_args = tyro.cli(PriceDesignArgs)

    ev = EV(
        data_path=price_design_args.data_path,
        ev_session_filename=price_design_args.ev_session_filename,
        price_response_coefficients_path=price_design_args.price_response_coefficients_path,
        nonflex_load_path=price_design_args.nonflex_load_path,
        dates=price_design_args.dates,
        delayed_charging=price_design_args.pattern,
    )
    controller = OFO(
        p_ref=price_design_args.p_ref,
        H_initialization=price_design_args.H_initialization,
        mask=ev.mask,
        step_size=price_design_args.step_size,
        l_max=price_design_args.uniform_l_max,
        noise_measurement=price_design_args.noise_measurement,
        measurement_noise_floor=price_design_args.measurement_noise_floor,
        noise_process=price_design_args.noise_process,
        sigma_h=price_design_args.sigma_h,
        cost_weight=price_design_args.cost_weight,
        anneal_offset=price_design_args.anneal_offset,
        anneal_exponent=price_design_args.anneal_exponent,
        seed=price_design_args.osl_probe_seed,
        method=price_design_args.method,
    )

    price_designer = DSO(
        simulator=ev,
        controller=controller,
        reference=price_design_args.p_ref,
        background=ev.nonflex_load,
        fixed_tariff=None,
        args=price_design_args,
    )
    price_designer.initialize_simulation()
    price_designer.run_simulation()
    price_designer.save_results(
        output_path=price_design_args.output_path,
        prefix=price_design_args.output_prefix,
    )


if __name__ == "__main__":
    main()
