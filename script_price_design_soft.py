"""Run the smoothed and penalized OFO experiment."""

from dataclasses import dataclass

import tyro
from ev_soft import EVSoft
from ofo_soft import OFOSoft
from script_price_design import PriceDesignArgs

from dso import DSO


@dataclass
class PriceDesignSoftArgs(PriceDesignArgs):
    soft = True
    output_prefix: str = "soft"


def main() -> None:
    price_design_args = tyro.cli(PriceDesignSoftArgs)

    ev = EVSoft(
        data_path=price_design_args.data_path,
        ev_session_filename=price_design_args.ev_session_filename,
        price_response_coefficients_path=price_design_args.price_response_coefficients_path,
        nonflex_load_path=price_design_args.nonflex_load_path,
        dates=price_design_args.dates,
        delayed_charging=price_design_args.pattern,
    )
    controller = OFOSoft(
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
