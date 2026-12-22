"""Estimate the historical sensitivity matrices from nominal charging responses."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from ev import EV
from script_price_design import load_initial_tariffs


@dataclass
class OSLArgs:
    ##############  Simulation parameters ##############
    data_path: Path
    """Directory containing the inputs and the generated models."""
    ev_session_filename: str
    """Nominal daily charging windows and static energy requests."""
    real_tariff: Path = Path("initial_tariffs.pkl")
    """Trusted tariff pickle relative to data_path or an absolute path."""
    nonflex_load_path: Path = Path("nonflex_load.pkl")
    price_response_coefficients_path: Path = Path("price_response_coefficients.pkl")
    seed: int = 0
    """Seed for cumulative Gaussian price perturbations."""


def estimate_sensitivity_from_differences(
    prices: np.ndarray,
    aggregated_loads: np.ndarray,
) -> np.ndarray:
    """Estimate ``delta_load = H @ delta_price`` from consecutive days."""
    prices = np.asarray(prices, dtype=float)
    aggregated_loads = np.asarray(aggregated_loads, dtype=float)
    if prices.ndim != 2 or aggregated_loads.ndim != 2:
        raise ValueError("Prices and aggregated loads must be two-dimensional arrays.")
    if prices.shape != aggregated_loads.shape:
        raise ValueError(
            "Prices and aggregated loads must have the same shape; got "
            f"{prices.shape} and {aggregated_loads.shape}."
        )
    if len(prices) < 2:
        raise ValueError("At least two daily price-load observations are required.")

    delta_prices = np.diff(prices, axis=0)
    delta_loads = np.diff(aggregated_loads, axis=0)

    # np.linalg.lstsq returns B satisfying delta_prices @ B ~= delta_loads.
    # The controller uses column vectors, delta_load = H @ delta_price, so H=B.T.
    coefficient_matrix, _, rank, singular_values = np.linalg.lstsq(
        delta_prices, delta_loads, rcond=None
    )
    return coefficient_matrix.T


def main() -> None:
    oslargs = tyro.cli(OSLArgs)
    paths = {
        120: oslargs.data_path / "model_params_hist_reallarge_nonflex1.pkl",
        60: oslargs.data_path / "model_params_hist_reallarge_nonflex1_60days.pkl",
    }
    p_ref, _ = load_initial_tariffs(oslargs.data_path / oslargs.real_tariff)
    dates = pd.date_range("2020-02-01", periods=120)
    ev = EV(
        data_path=oslargs.data_path,
        ev_session_filename=oslargs.ev_session_filename,
        price_response_coefficients_path=oslargs.price_response_coefficients_path,
        nonflex_load_path=oslargs.nonflex_load_path,
        dates=dates,
    )
    nonflex_load = ev.nonflex_load

    price_list = [p_ref]
    aggregated_load_list = []
    seed = oslargs.seed
    np.random.seed(seed)
    for day in range(len(dates)):
        load, _, _ = ev.respond(day, np.array(price_list[-1]))
        aggregated_load_list.append(load + nonflex_load)
        noise = np.random.normal(0, 0.0001, len(price_list[-1]))
        new_price = (np.array(price_list[-1]) + noise).tolist()
        price_list.append(new_price)

    prices = np.array(price_list[:-1])
    aggregated_load = np.array(aggregated_load_list)
    for days, path in paths.items():
        H_agg = estimate_sensitivity_from_differences(
            prices[:days], aggregated_load[:days]
        )
        model_params = {
            "B1": H_agg,
            "history_days": days,
            "matrix_convention": "delta_load = B1 @ delta_price",
        }
        with path.open("xb") as file:
            pd.to_pickle(model_params, file)  # type: ignore
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
