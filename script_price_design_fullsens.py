"""Run the OFO-FS benchmark with EV-level sensitivity information."""

from dataclasses import dataclass

import numpy as np
import tyro
from fullsens import EVConvexFullSens, OFOFullSens
from script_price_design import PriceDesignArgs

from dso import DSO


@dataclass
class PriceDesignFullSensArgs(PriceDesignArgs):
    method = "full"
    output_prefix: str = "fullsens"

    ############## Full-sensitivity calculation parameters ##############
    fullsens_num_groups: int = 100
    """Number of independent EV groups used to calculate and sum the Jacobian."""
    fullsens_solver_eps: float = 1e-6
    """Accuracy used by the differentiable conic solver."""
    fullsens_solver_max_iters: int = 100000
    """Iteration limit used by the differentiable conic solver."""

    def initialize_sensitivity(self):
        # The first measured Jacobian is supplied before the first price update.
        self.H_initialization = np.zeros((96, 96))


def main() -> None:
    price_design_args = tyro.cli(PriceDesignFullSensArgs)

    ev = EVConvexFullSens(
        data_path=price_design_args.data_path,
        ev_session_filename=price_design_args.ev_session_filename,
        price_response_coefficients_path=price_design_args.price_response_coefficients_path,
        nonflex_load_path=price_design_args.nonflex_load_path,
        dates=price_design_args.dates,
        delayed_charging=price_design_args.pattern,
        fullsens_num_groups=price_design_args.fullsens_num_groups,
        fullsens_solver_args={
            "eps": price_design_args.fullsens_solver_eps,
            "max_iters": price_design_args.fullsens_solver_max_iters,
        },
    )
    controller = OFOFullSens(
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
