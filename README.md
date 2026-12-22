# Online Dynamic Pricing for Electric Vehicle Peak-Load Management Using Aggregate Measurements

This repository accompanies the manuscript of the same title by Jiarui Yu, Zhiyu He, Wenbin Wang, Colin N. Jones, Florian Dörfler and Hanmin Cai.

## Dataset availability

Section 4.1 describes a synthetic workplace charging scenario with 336 EV sessions per day and 96 quarter-hour intervals. The authors specified the arrival schedule and used a tool developed by the Swiss Federal Laboratories for Materials Science and Technology (Empa) to generate departure times, nominal energy requirements and maximum charging powers. The tool is subject to a non-disclosure agreement (NDA), so its internal generation settings cannot be shared.

The EV session datasets, generator, fitted models and simulation results are not distributed with this repository. To run the experiments, supply your own compatible inputs as described below. 

## Code overview

This project simulates daily tariff updates using online feedback optimization (OFO). The controller receives aggregate load measurements. The EV simulator uses individual session information to generate the response to each tariff.

- `script_online_sensitivity_learning_with_hist_data.py` estimates the historical sensitivities offline.
- `script_price_design.py` runs the main OFO experiment with the precomputed historical matrix.
- `script_price_design_fullsens.py` runs the grouped CVXPYLayers benchmark defined in `fullsens.py`.
- `script_price_design_soft.py` runs the soft EV model in `ev_soft.py` and the price controller in `ofo_soft.py`.
- `script_price_design_variants.py` runs the fixed tariffs, sensitivity and step-size variants, and pattern-change experiments.
- `ev.py` defines `EV`, which prepares the daily requests and charging windows, solves the charging problems and returns aggregate charging power.
- `ofo.py` defines `OFO`, which learns the aggregate sensitivity, solves the linearized output projection and computes the next tariff.
- `dso.py` defines `DSO`, which initializes tariffs and sensitivities, runs the daily feedback loop and saves aggregate results. Only the full-sensitivity benchmark requests the EV response Jacobian.
- `script_plot.py` reads saved runs and produces figures and summary statistics.

## Environment

Use Python 3.10 or 3.11 in a virtual environment. Install the core packages with

```sh
python -m pip install numpy==2.2.4 pandas==2.2.3 matplotlib==3.10.1 casadi==3.7.0 cvxpy==1.6.4 clarabel==0.10.0 gurobipy==12.0.2 tyro==0.9.18
```

Gurobi solves the hard-constrained EV charging QPs and requires an appropriate license. CasADi provides IPOPT for price projection. Only OFO-FS requires the following additional packages.

```sh
python -m pip install torch==2.7.0 cvxpylayers==0.1.9
```

OFO-FS differentiates EV group responses using CVXPYLayers and its differentiable conic solver. It sums the group Jacobians before each price update and records EV-side differentiation time separately from the DSO projection time.

The soft experiment uses the squared energy residual and squared softplus penalties of Eq. (11) with epsilon 0.1 and weights 1000. CVXPY expresses the softplus function using `cp.logistic`, and Clarabel solves the resulting exponential-cone problem. The DSO uses an aggregate-load penalty of 10 and projects onto the price bounds.

## Preparing the inputs

Keep all input files outside the project in `../inputs` or specify `--data-path`. Load only trusted pickles. No session data, tariffs, fitted models or simulation outputs are distributed.

### Daily charging sessions

Store a pandas DataFrame with one row per dated charging session. Use one identifier per session within a day. Include every simulation day and use a consistent local time zone on a 96-slot daily grid.

| Column | Meaning |
|---|---|
| ev_id | Anonymous identifier matching the coefficient dictionary |
| start_date_time | Scheduled arrival timestamp including the calendar date |
| total_time | Connection duration in hours |
| total_energy | Requested energy for this session in kWh |
| charging_power | Maximum charging power in kW |

The simulator calculates departure from arrival and duration and rounds both timestamps to 15-minute boundaries. It uses the recorded `total_energy` directly. Prepare daytime sessions between 06:00 and 23:45. Each realized session must fit within one day. Aggregate feedback, bills and feasibility residuals use the optimized charging powers directly.

| Experiment | Default session pickle |
|---|---|
| Nominal, soft and OFO-FS | `ev_charging_sessions_in_cs_scenario_Basis_continuelargedisturb.pkl` |
| Historical fit and static evaluation | `ev_charging_sessions_in_cs_scenario_Basis_reallarge.pkl` |
| Pattern change | `ev_charging_sessions_in_cs_scenario_Basis_patternchange.pkl` |

Prepare daily energy variations before simulation. For the paper's nominal experiment, use the initial requests on day one and independent Gaussian deviations with standard deviation 5 kWh and seed 42 on subsequent days. Reuse the same records across methods. Supply dated records with the averaged requests for the static case.

For the pattern-change dataset, revise the scheduled windows of 22 morning and 24 evening sessions from April 1 onward. Adjust the durations of the 39 affected sessions. The simulator reads the schedule for each date and applies a one-slot delay to both boundaries throughout the pattern experiment.

### Coefficients and background demand

- `price_response_coefficients.pkl` and `price_response_coefficients_patternchange.pkl` contain a dictionary with a `coefficients` mapping from EV identifiers to response coefficients. The paper uses 0.5, 1 and 1.5 in proportions 25%, 50% and 25% within two-hour arrival groups.
- `nonflex_load.pkl` contains a DataFrame with the column `Nonfelx_load` in kW. Supply 96 quarter-hourly values followed by a midnight endpoint. Only the first 96 values enter each day's load.
- For the MPEC benchmark only, supply `profiles.csv` with 96 chronological values in the column `mpec_chf_kwh`.

Override the file paths with `--ev-session-filename`, `--price-response-coefficients-path` and `--nonflex-load-path`.

### initial_tariffs.pkl

Groupe E publishes tariff prices on its [Vario page](https://www.groupe-e.ch/fr/electricite/vario). Prepare the two-column input file locally using the format below.

Supply a trusted pandas DataFrame pickle with 96 chronological rows and two numeric columns, `day1` and `day2`, in Swiss centimes per kWh. The scripts divide both columns by 100. The first column supplies the reference tariff and the starting point for the historical experiment. The second supplies the next initial tariff. Use `--real-tariff` for an absolute path or a path relative to the input directory. Only load pickles from sources you trust.

## Preparing the historical sensitivity

For OFO, constant-step OFO and frozen sensitivity, supply a precomputed model or run the offline fit once from this directory.

```sh
python script_online_sensitivity_learning_with_hist_data.py --data-path ../inputs
```

The script generates 120 nominal days and fits both models using the same first 60 observations. It writes the following files in the input folder and leaves existing files untouched.

| File | Selection |
|---|---|
| `model_params_hist_reallarge_nonflex1.pkl` | Default, 120 days |
| `model_params_hist_reallarge_nonflex1_60days.pkl` | `--history 60` |

Use `--model-name` for another trusted local pickle in the input directory. Only load pickles from sources you trust. The file must contain a dictionary with `B1`, a finite 96 by 96 matrix in kW per (CHF/kWh). Rows are load intervals and columns are price intervals. The convention is `delta_load = B1 @ delta_price`. The online script reads this matrix directly. Structured, random, full-sensitivity and fixed-tariff runs require no model file.

## Running experiments

Edit the defaults in `PriceDesignArgs` in `script_price_design.py` or override them with Tyro. Run commands from this directory. Choose an unused output prefix for each run. The default configuration reads `../inputs` and writes `../runs/ofo_price_designer_results_20200201_0000.pkl`.

```sh
python script_price_design.py --help
python script_price_design.py --data-path ../inputs --output-path ../runs --output-prefix capacity500 --uniform-l-max 500 --step-size 0.0005
```

