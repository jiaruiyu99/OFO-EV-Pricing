"""Compare aggregate results from one or more pricing runs."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tyro


def daily(runs, ref, mpec):
    loads, prices = [
        np.stack([r[key][-1] for r in runs]) for key in ("loads", "prices")
    ]
    ref_load, ref_price = ref["loads"][-1], ref["prices"][-1]
    mpec_load, mpec_price = mpec["loads"][-1], mpec["prices"][-1]
    costs = [
        ref_load @ ref_price / 4,
        (loads * prices).sum(axis=1).mean() / 4,
        mpec_load @ mpec_price / 4,
    ]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 8), layout="constrained")
    t = np.arange(96)
    for ax, values, ref, mpec, ylabel in [
        (axes[0], loads, ref_load, mpec_load, "Load (kW)"),
        (axes[1], prices, ref_price, mpec_price, "Price (CHF/kWh)"),
    ]:
        avg, sd = values.mean(axis=0), values.std(axis=0)
        (line_ofo,) = ax.plot(t, avg, color="tab:blue", linewidth=2)
        band = ax.fill_between(t, avg - sd, avg + sd, color="tab:blue", alpha=0.5)
        (line_ref,) = ax.plot(t, ref, color="orange", linewidth=2)
        (line_mpec,) = ax.plot(t, mpec, color="tab:green", linewidth=1.5)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.25)
        ax.set_xlim(0, 95)
    axes[1].set_xticks(
        t[::4], [f"{h:02d}:00" for h in range(24)], rotation=45, ha="right"
    )
    axes[1].set_xlabel("Time of Day")
    fig.legend(
        [line_ref, line_ofo, line_mpec, band],
        [
            f"Reference , Cost: {costs[0]:.2f} CHF",
            f"OFO (Mean), Cost: {costs[1]:.2f} CHF",
            f"MPEC , Cost: {costs[2]:.2f} CHF",
            "OFO Std ",
        ],
        loc="outside lower center",
        ncol=2,
    )

    return fig


def comparison(hard, soft):
    peak_dates = pd.DatetimeIndex(hard["dates"])
    hard_daily_peak, soft_daily_peak = hard["peak"], soft["peak"]
    peak_difference = soft_daily_peak - hard_daily_peak
    diff = soft["loads"] - hard["loads"]
    print("Maximum daily peak difference (kW)", abs(peak_difference).max())
    print("Profile RMSE (kW)", np.sqrt(np.mean(diff**2)))
    print(
        "Relative discrepancy (%)",
        100 * np.linalg.norm(diff) / np.linalg.norm(hard["loads"]),
    )
    if "errors" in soft:
        print("Max energy and power errors (Wh, W)", 1000 * soft["errors"].max(axis=0))
    fig, (ax_peak, ax_difference) = plt.subplots(
        2,
        1,
        figsize=(10, 5),
        sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1]},
        constrained_layout=True,
    )
    ax_peak.plot(
        peak_dates,
        hard_daily_peak,
        color="C0",
        linewidth=1.8,
        label="Implemented OFO",
    )
    ax_peak.plot(
        peak_dates,
        soft_daily_peak,
        color="C1",
        linestyle="--",
        linewidth=1.3,
        markersize=3,
        label="Smoothed OFO",
    )
    ax_peak.set_ylabel("Peak load (kW)", fontsize=20)
    ax_peak.legend(
        loc="upper right", frameon=True, prop={"family": "serif", "size": 20}
    )
    ax_peak.grid(True, linestyle="--", alpha=0.3)

    ax_difference.plot(peak_dates, peak_difference, color="tab:purple", linewidth=1.5)
    ax_difference.set_ylabel("Difference (kW)", fontsize=20)
    ax_difference.set_xlabel("Date", fontsize=20)
    ax_difference.grid(True, linestyle="--", alpha=0.3)
    ax_difference.xaxis.set_major_locator(mdates.MonthLocator())
    ax_difference.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_difference.set_ylim(
        peak_difference.min() * 1.15, max(peak_difference.max() * 1.15, 0.005)
    )
    ax_difference.set_xlim(
        peak_dates[0] - pd.Timedelta(hours=12), peak_dates[-1] + pd.Timedelta(hours=12)
    )

    largest_gap_day = int(np.argmax(np.abs(peak_difference)))
    ax_difference.annotate(
        f"Max |difference| = {np.abs(peak_difference[largest_gap_day]):.3f} kW",
        xy=(0.98, 0.8),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=20,
    )
    for ax in (ax_peak, ax_difference):
        ax.tick_params(axis="both", labelsize=20)
    fig.align_ylabels([ax_peak, ax_difference])

    return fig


def capacity_summary(name, r):
    """Match each update with the following delivery day, excluding initialization."""
    n = len(r.get("predicted", []))
    if n == 0:
        return None
    if n != len(r["peak"]) - 2 or len(r["predicted"]) != n:
        raise ValueError("Expected one prediction per online update.")
    peak = r["peak"][2:]
    limit = float(r["limit"])
    return dict(
        run=name,
        limit_kw=limit,
        updates=n,
        failures=int(n - r["success"].sum()),
        predicted_days=int(r["predicted"].sum()),
        realized_days=int((peak > limit + 1e-6).sum()),
        max_excess_kw=max(0.0, peak.max() - limit),
        peak_kw=peak.mean(),
        rms_chf=np.sqrt(np.mean(r["deviation"][2:] ** 2)),
        mean_objective=r["objective"][2:].mean(),
    )


def summary(name, r):
    interval = slice(-14, None)
    if r["pattern"]:
        interval = (r["dates"] >= np.datetime64("2020-04-01")) & (
            r["dates"] <= np.datetime64("2020-05-31")
        )
        if not interval.any():
            raise ValueError("Pattern summaries require dates in April or May 2020.")
    obj = r["objective"][interval]
    recovery = np.flatnonzero(pd.Series(obj).rolling(7).mean() < 600)
    return dict(
        run=name,
        peak_kw=r["peak"][interval].mean(),
        rms_chf=np.sqrt(np.mean(r["deviation"][interval] ** 2)),
        mean_objective=obj.mean(),
        cumulative_objective=obj.sum(),
        recovery_day=recovery[0] + 1 if r["pattern"] and len(recovery) else None,
        failures=int((~r["success"]).sum()) if "success" in r else None,
        realized_days=(r["peak"] > r["limit"] + 1e-6).sum(),
        predicted_days=int(r["predicted"].sum()) if "predicted" in r else None,
    )


def load_run(path, reference, args):
    """Read the daily series and evaluate costs on the same aggregate load."""
    data = pd.read_pickle(path)
    dates = pd.DatetimeIndex(data["cost_time"]).tz_localize(None)
    prices = np.asarray(data["prices"]).reshape(len(dates), 96)
    loads = np.asarray(data["loads"]).reshape(len(dates), 96)
    gap = ((prices - reference) * loads).sum(axis=1)
    peak = loads.max(axis=1)
    run = dict(
        dates=dates.to_numpy(),
        prices=prices,
        loads=loads,
        peak=peak,
        deviation=0.25 * gap,
        objective=peak + args.cost_weight * gap**2,
        pattern=args.pattern,
        limit=args.uniform_l_max,
    )
    timing = data.get("controller_timing", [])
    if timing and all("solver_status" in row for row in timing):
        run["success"] = np.array(  # type: ignore
            [
                row["solver_status"]
                in ("Solve_Succeeded", "Solved_To_Acceptable_Level")
                for row in timing
            ]
        )

    prefix = path.name.split("price_designer_results_")[0]
    for suffix in ("capacity.csv", "residuals.csv"):
        report = path.with_name(prefix + suffix)
        if not report.is_file():
            continue
        table = pd.read_csv(report)
        expected = dates[2:] if suffix == "capacity.csv" else dates
        if not pd.DatetimeIndex(table["delivery_date"]).equals(expected):
            raise ValueError(f"Delivery dates do not match in {report}")
        if suffix == "capacity.csv":
            if not np.allclose(table["realized_peak_kw"], peak[2:]) or not np.allclose(
                table["realized_max_excess_kw"],
                np.maximum(0, peak[2:] - args.uniform_l_max),
            ):
                raise ValueError(
                    f"Check the capacity limit and run prefix for {report}"
                )
            run["success"] = ~table["used_unsuccessful_iterate"].to_numpy(bool)
            run["predicted"] = (  # type: ignore
                table["applied_predicted_above_limit_slots"].to_numpy() > 0
            )
        else:
            run["errors"] = table[
                ["max_energy_error_kwh", "max_power_error_kw"]
            ].to_numpy()
    return run


def plot(args):
    groups = {}
    rows = []
    capacity_rows = []
    out = args.output_path
    pattern = args.pattern
    methods = args.methods or ["ofo"] * len(args.runs)
    if not args.runs or len(methods) != len(args.runs):
        raise ValueError("Supply one method label per result file.")
    if "reference" in methods:
        fixed = pd.read_pickle(args.runs[methods.index("reference")])
        reference = np.asarray(fixed["prices"]).reshape(-1, 96)[0]
    else:
        reference = pd.read_pickle(args.real_tariff)["day1"].to_numpy(float) / 100
    if reference.shape != (96,) or not np.isfinite(reference).all():
        raise ValueError("Expected 96 finite reference prices.")
    for path, key in zip(args.runs, methods):
        r = load_run(path, reference, args)
        if key == "reference" and not np.allclose(r["prices"], reference):
            raise ValueError("Reference runs must use the same fixed tariff.")
        if groups and not np.array_equal(dates, r["dates"]):
            raise ValueError("Compare runs with matching dates.")
        dates = r["dates"]
        groups.setdefault(key, []).append(r)
        rows.append(summary(path.stem, r))
        capacity = capacity_summary(path.stem, r)
        if capacity is not None:
            capacity_rows.append(capacity)
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)

    if capacity_rows:
        pd.DataFrame(capacity_rows).to_csv(out / "capacity.csv", index=False)

    def save(fig, name):
        fig.savefig(out / (name + ".pdf"))
        plt.close(fig)

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 9), layout="constrained")
    for ax, key, label in zip(
        axes,
        ["peak", "objective", "deviation"],
        ["Peak (kW)", "Objective", "Cost deviation (CHF/day)"],
    ):
        for name, runs in groups.items():
            series = np.stack([r[key] for r in runs])
            avg, sd = series.mean(axis=0), series.std(axis=0)
            (line,) = ax.plot(dates, avg, label=name.upper())
            ax.fill_between(
                dates, avg - sd, avg + sd, color=line.get_color(), alpha=0.18
            )
        if pattern:
            ax.axvline(pd.Timestamp("2020-04-01"), color="black", ls="--")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=3, fontsize=10)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    save(fig, "trajectories")
    if "ofo" in groups:
        baseline = groups["ofo"][0]
        if args.model_name is not None:
            initial_H = pd.read_pickle(args.model_name)["B1"]
            fig, ax = plt.subplots(layout="constrained")
            im = ax.imshow(initial_H, cmap="viridis")
            ax.set(xlabel="Price interval", ylabel="Load interval")
            fig.colorbar(im, label="kW per (CHF/kWh)")
            save(fig, "sensitivity")
        if "soft" in groups:
            save(comparison(baseline, groups["soft"][0]), "penalty")
        if {"reference", "mpec"} <= groups.keys():
            save(
                daily(groups["ofo"], groups["reference"][0], groups["mpec"][0]),
                "daily_profiles",
            )


@dataclass
class PlotArgs:
    ##############  Plot parameters ##############
    runs: list[Path]
    """Trusted result pickles in plotting order."""
    methods: list[str] | None = None
    """One label per file. Defaults to ofo for every file."""
    real_tariff: Path = Path("../inputs/initial_tariffs.pkl")
    """Reference prices when no reference run is supplied."""
    model_name: Path | None = None
    """Historical model pickle for the initial sensitivity heatmap."""
    pattern: bool = False
    """Summarize the April-May transition."""
    uniform_l_max: float = 750.0
    """Capacity limit for the runs in kW."""
    cost_weight: float = 0.0002
    """Weight of the squared cost term in the evaluation objective."""
    output_path: Path = Path("../plots")
    """Directory for figures and summaries."""


def main() -> None:
    args = tyro.cli(PlotArgs)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 15,
        }
    )
    plot(args)


if __name__ == "__main__":
    main()
