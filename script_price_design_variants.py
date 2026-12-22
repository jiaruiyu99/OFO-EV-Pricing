"""Run the fixed tariffs, OFO variants and charging-pattern experiment."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import tyro
from ev import EV
from script_price_design import PriceDesignArgs, columns

from dso import DSO
from ofo import OFO, random_H_initialization, structured_H_initialization


@dataclass
class PriceDesignVariantArgs(PriceDesignArgs):
    method: Literal[
        "ofo", "constant", "frozen", "structured", "random", "reference", "mpec"
    ] = "ofo"
    """Pricing method to evaluate."""
    pattern: bool = False
    """Apply a one-slot delay to the dated pattern-change sessions."""
    static: bool = False
    """Read the static session dataset."""
    output_prefix: str = "variant"
    profile_filename: str = "profiles.csv"
    """External fixed MPEC tariff."""
    H_diagonal_scale: float = 100.0
    """Magnitude of the negative diagonal for structured initialization."""
    H_random_scale: float = 0.5
    """Standard deviation of the random sensitivity entries."""
    H_initialization_seed: int = 0
    """Seed for random and structured sensitivity initialization."""

    def __post_init__(self):
        if self.sigma_h is None and self.method == "random":
            self.sigma_h = 10000.0
        if self.ev_session_filename == PriceDesignArgs.ev_session_filename:
            if self.pattern:
                self.ev_session_filename = (
                    "ev_charging_sessions_in_cs_scenario_Basis_patternchange.pkl"
                )
            elif self.static:
                self.ev_session_filename = (
                    "ev_charging_sessions_in_cs_scenario_Basis_reallarge.pkl"
                )
        if (
            self.pattern
            and self.price_response_coefficients_path
            == PriceDesignArgs.price_response_coefficients_path
        ):
            self.price_response_coefficients_path = (
                self.price_response_coefficients_path.with_name(
                    "price_response_coefficients_patternchange.pkl"
                )
            )
        super().__post_init__()

    def fixed_price(self):
        if self.method == "reference":
            return self.p_ref
        if self.method == "mpec":
            profiles = pd.read_csv(self.data_path / self.profile_filename)
            tariff = columns(profiles, "mpec_chf_kwh")[0]
            if len(tariff) != 96 or np.any((tariff < 0.001) | (tariff > 1)):
                raise ValueError("Fixed tariff outside price bounds.")
            return tariff
        return None

    def initialize_sensitivity(self):
        if self.method in ("reference", "mpec"):
            return
        if self.method == "random":
            self.H_initialization = random_H_initialization(
                96, 96, self.H_random_scale, self.H_initialization_seed
            )
        elif self.method == "structured":
            self.H_initialization = structured_H_initialization(
                96,
                96,
                self.H_diagonal_scale,
                self.H_random_scale,
                self.H_initialization_seed,
            )
        else:
            super().initialize_sensitivity()


def main() -> None:
    price_design_args = tyro.cli(PriceDesignVariantArgs)

    ev = EV(
        data_path=price_design_args.data_path,
        ev_session_filename=price_design_args.ev_session_filename,
        price_response_coefficients_path=price_design_args.price_response_coefficients_path,
        nonflex_load_path=price_design_args.nonflex_load_path,
        dates=price_design_args.dates,
        delayed_charging=price_design_args.pattern,
    )
    fixed_tariff = price_design_args.fixed_price()
    controller = None
    if fixed_tariff is None:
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
        fixed_tariff=fixed_tariff,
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
