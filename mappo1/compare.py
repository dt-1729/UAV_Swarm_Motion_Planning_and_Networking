"""Compare heuristic and policy rollouts from identical initial swarm states.

Example:
    python3 compare.py --model training_results/pair_policy_mlp/run/checkpoints/episode_000025.pt
    python3 compare.py --model /path/to/first.pt /path/to/second.pt

The default experiment uses ten paired seeds for each of ten problem sizes.
Sensor area scales linearly relative to 50 sensors in a 1000 m square. Physical
communication ranges and altitude limits remain fixed, and the head is stationary.
Completion time is capped at the time limit for every incomplete run, including
early truncations. Energy is the power model integrated over actual movement
until the rollout stops or reaches the time limit, including the head and hover.
Power uses each step's average displacement velocity; a partial final step is
prorated. The environment does not currently deplete UAV batteries.
"""

import argparse
import copy
import csv
from datetime import datetime
import hashlib
from itertools import combinations
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .main import build_environment, parse_args as parse_main_args
    from .pair_policy_mlp import load_pair_policy
    from .simulate_heuristic import simulate_heuristic
    from .simulate_mlp_policy import simulate_mlp_policy
else:
    from main import build_environment, parse_args as parse_main_args
    from pair_policy_mlp import load_pair_policy
    from simulate_heuristic import simulate_heuristic
    from simulate_mlp_policy import simulate_mlp_policy


# SCENARIOS = (
#     (15, 4), (24, 6), (34, 8), (43, 9), (53, 11),
#     (62, 13), (72, 15), (81, 16), (91, 18), (100, 20),
# )
SCENARIOS = (
    (15, 4), (34, 8), (53, 11), (72, 15), (100, 20), 
)
RESULT_FIELDS = (
    "n_sensors", "n_uavs", "n_chains", "seed", "area_m2", "side_m", "initial_layout_sha256",
    "method", "completed", "termination", "visited_fraction", "sensors_collected",
    "simulated_time_s", "capped_completion_time_s", "energy_kj",
)


def scenario_arg(value):
    """Parse a sensor-count:UAV-count scenario."""
    parts = value.split(":")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise argparse.ArgumentTypeError("scenario must be SENSORS:UAVS")
    n_sensors, n_uavs = map(int, parts)
    if n_sensors < 1 or n_uavs < 2:
        raise argparse.ArgumentTypeError("scenario requires at least one sensor and two UAVs")
    return n_sensors, n_uavs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model", type=Path, nargs="+", action="append", required=True,
        help="trained policies or checkpoints; repeat or provide multiple paths",
    )
    parser.add_argument("--trials", type=int, default=10, help="paired seeds per problem size (default: 10)")
    parser.add_argument("--seed", type=int, default=0, help="first paired seed (default: 0)")
    parser.add_argument("--max-time", type=float, default=500.0, help="time limit in seconds (default: 500)")
    parser.add_argument(
        "--scenario", type=scenario_arg, action="append", metavar="SENSORS:UAVS",
        help="override default sizes; repeat for multiple scenarios",
    )
    parser.add_argument("--output-dir", type=Path, help="new directory for results and plots")
    args = parser.parse_args(argv)
    args.model = [path for group in args.model for path in group]
    if args.trials < 1 or args.seed < 0 or args.max_time <= 0 or not np.isfinite(args.max_time):
        parser.error("trials must be positive, seed nonnegative, and max-time finite and positive")
    if args.seed + args.trials > 2**32:
        parser.error("paired seeds must fit in the NumPy RandomState seed range")
    if args.scenario and len(set(args.scenario)) != len(args.scenario):
        parser.error("scenarios must be distinct")
    return args


def initial_layout_hash(env):
    digest = hashlib.sha256()
    for array in (env.sensor_locs, env.uav_locs, env.uav_parent, env.uav_connectivity):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def rollout_metrics(env, trajectory, time_limit):
    """Measure collection, capped completion time, and energy through the rollout."""
    times = np.asarray(trajectory["times"], dtype=float)
    locations = np.asarray(trajectory["uav_locs"], dtype=float)
    intervals = np.diff(times)
    speeds = np.linalg.norm(np.diff(locations, axis=0), axis=-1) / intervals[:, None]
    measured_intervals = np.clip(np.minimum(times[1:], time_limit) - times[:-1], 0, None)
    energy_kj = float(np.sum(env.compute_power(speed=speeds) * measured_intervals[:, None]) / 1000.0)
    last_frame = np.searchsorted(times, time_limit + 1e-9, side="right") - 1
    completed_frames = np.flatnonzero(np.all(trajectory["visited_mask"][:last_frame + 1], axis=1))
    completed = completed_frames.size > 0
    if completed:
        termination = "completed"
    elif trajectory["truncated"] and times[-1] <= time_limit + 1e-9:
        termination = "truncated"
    elif times[-1] >= time_limit - 1e-9:
        termination = "time_limit"
    else:
        termination = "terminated"
    return {
        "completed": completed,
        "termination": termination,
        "visited_fraction": float(trajectory["visited_fraction"][last_frame]),
        "sensors_collected": int(np.count_nonzero(trajectory["visited_mask"][last_frame])),
        "simulated_time_s": float(times[-1]),
        "capped_completion_time_s": min(float(times[completed_frames[0]]), time_limit) if completed else time_limit,
        "energy_kj": energy_kj,
    }


def make_environment(n_sensors, n_uavs, seed, max_time):
    env_args = parse_main_args([])
    env_args.n_sensors = n_sensors
    env_args.n_uavs = n_uavs
    env_args.seed = seed
    env_args.max_time = max_time
    env_args.head_motion = "s"
    side = 1000.0 * np.sqrt(n_sensors / 50.0)
    env = build_environment(env_args, box_size=side)
    # Vary horizontal area without changing the original 400 m altitude ceiling.
    env.space_max[2] = 400.0
    env.space_span = env.space_max - env.space_min
    env.max_dist = float(np.max(env.space_span))
    env.log_steps = False
    env.reset_env(n_sensors)
    return env, side


def summarize(results, scenarios, trials, methods):
    """Compute per-method and paired-difference percentile bootstrap intervals."""
    rng = np.random.default_rng(0)
    summary = []
    differences = []
    for n_sensors, n_uavs in scenarios:
        rows = [r for r in results if (r["n_sensors"], r["n_uavs"]) == (n_sensors, n_uavs)]
        by_method = {
            method: sorted((r for r in rows if r["method"] == method), key=lambda r: r["seed"])
            for method in methods
        }
        indices = rng.integers(0, trials, size=(2000, trials))

        def stats(values):
            values = np.asarray(values, dtype=float)
            mean = float(values.mean())
            if trials == 1:
                return mean, None, None
            lower, upper = np.percentile(values[indices].mean(axis=1), (2.5, 97.5))
            return mean, float(lower), float(upper)

        for method in methods:
            method_rows = by_method[method]
            time = stats([r["capped_completion_time_s"] for r in method_rows])
            energy = stats([r["energy_kj"] for r in method_rows])
            collected = stats([r["sensors_collected"] for r in method_rows])
            completed = sum(r["completed"] for r in method_rows)
            summary.append({
                "n_sensors": n_sensors, "n_uavs": n_uavs, "area_m2": method_rows[0]["area_m2"],
                "method": method, "trials": trials, "completed": completed,
                "completion_rate": completed / trials,
                "mean_visited_fraction": float(np.mean([r["visited_fraction"] for r in method_rows])),
                "mean_capped_time_s": time[0], "time_ci_low_s": time[1], "time_ci_high_s": time[2],
                "mean_energy_kj": energy[0], "energy_ci_low_kj": energy[1], "energy_ci_high_kj": energy[2],
                "mean_sensors_collected": collected[0],
                "sensors_collected_ci_low": collected[1], "sensors_collected_ci_high": collected[2],
            })
        for reference, method in combinations(methods, 2):
            difference = {
                "n_sensors": n_sensors, "n_uavs": n_uavs, "trials": trials,
                "reference_method": reference, "method": method,
            }
            for field, label in (
                ("capped_completion_time_s", "time_s"), ("energy_kj", "energy_kj"),
                ("sensors_collected", "sensors_collected"),
            ):
                values = [
                    candidate[field] - baseline[field]
                    for baseline, candidate in zip(by_method[reference], by_method[method])
                ]
                mean, low, high = stats(values)
                difference.update({f"mean_{label}": mean, f"ci_low_{label}": low, f"ci_high_{label}": high})
            differences.append(difference)
    return summary, differences


def write_rows(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_results(summary, scenarios, trials, methods, output_dir):
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(4, 1, figsize=(7.1, 9.2), sharex=True, constrained_layout=True)
    x = np.arange(len(scenarios))
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
    markers = ("o", "s", "^", "D", "v", "P", "X")
    for index, method in enumerate(methods):
        data = [row for row in summary if row["method"] == method]
        color, marker = colors[index % len(colors)], markers[index % len(markers)]
        linestyle = "-" if index == 0 else "--"
        for ax, mean_key, low_key, high_key in (
            (axes[0], "mean_capped_time_s", "time_ci_low_s", "time_ci_high_s"),
            (axes[1], "mean_energy_kj", "energy_ci_low_kj", "energy_ci_high_kj"),
            (axes[2], "mean_sensors_collected", "sensors_collected_ci_low", "sensors_collected_ci_high"),
        ):
            means = np.array([row[mean_key] for row in data])
            ax.plot(x, means, marker=marker, markerfacecolor="white", markersize=4,
                    color=color, linestyle=linestyle, linewidth=1.5, label=method)
            if trials > 1:
                ax.fill_between(x, [row[low_key] for row in data], [row[high_key] for row in data],
                                color=color, alpha=0.16, linewidth=0)
        axes[3].plot(x, [100 * row["completion_rate"] for row in data], marker=marker,
                     markerfacecolor="white", markersize=4, color=color,
                     linestyle=linestyle, linewidth=1.5, label=method)
    axes[0].set_ylabel("Capped completion time (s)")
    axes[1].set_ylabel("Energy until stop (kJ)")
    axes[2].set_ylabel("Sensors collected")
    axes[3].set_ylabel("Completed runs (%)")
    axes[3].set_ylim(-3, 103)
    axes[3].set_xlabel("Problem size (sensors / UAVs)")
    axes[3].set_xticks(x, [f"{s} / {u}" for s, u in scenarios])
    axes[0].legend(frameon=False, loc="best")
    for ax, label in zip(axes, ("a", "b", "c", "d")):
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(0.01, 0.96, f"({label})", transform=ax.transAxes, va="top", fontweight="bold")
    fig.suptitle(f"{trials} paired seed{'s' if trials != 1 else ''} per size"
                 + ("; shaded: 95% bootstrap intervals" if trials > 1 else ""))
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output_dir / f"comparison.{extension}", dpi=300)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    scenarios = tuple(args.scenario) if args.scenario else SCENARIOS
    policy_names = ["Policy"] if len(args.model) == 1 else [
        f"Policy {index}" for index in range(1, len(args.model) + 1)
    ]
    policies = {name: load_pair_policy(path) for name, path in zip(policy_names, args.model)}
    methods = ("Heuristic", *policy_names)
    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = Path("comparison_results") / f"comparison_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "models": [
            {"method": name, "path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in zip(policy_names, args.model)
        ],
        "trials": args.trials, "first_seed": args.seed,
        "max_time_s": args.max_time, "scenarios": scenarios,
        "reference_sensors": 50, "reference_area_m2": 1_000_000,
        "sensor_layout": "stratified", "head_motion": "stationary",
        "time_metric": "completion time capped at max_time; incomplete runs use max_time",
        "sensors_collected_metric": "number of unique sensors visited at the observed stop or time limit",
        "energy_metric": (
            "sum of modelled power at average step velocities, including head and hover, "
            "until rollout stop or time limit; battery energy is not depleted"
        ),
        "uncertainty": "95% percentile bootstrap over paired seeds (2000 resamples; at least two trials)",
    }
    if len(args.model) == 1:
        config["model"] = config["models"][0]["path"]
        config["model_sha256"] = config["models"][0]["sha256"]
    with (output_dir / "config.json").open("x") as file:
        json.dump(config, file, indent=2)
    results = []
    with (output_dir / "results.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        file.flush()
        for n_sensors, n_uavs in scenarios:
            for seed in range(args.seed, args.seed + args.trials):
                print(f"Scenario {n_sensors} sensors / {n_uavs} UAVs, seed {seed}", flush=True)
                initial_env, side = make_environment(n_sensors, n_uavs, seed, args.max_time)
                if "environment" not in config:
                    config["environment"] = {
                        "dt_s": float(initial_env.dt),
                        "u2u_range_m": float(initial_env.u2u_range),
                        "u2s_range_m": float(initial_env.u2s_range),
                        "u2u_safe_distance_m": float(initial_env.u2u_safe_dist),
                        "minimum_height_m": float(initial_env.min_uav_height),
                        "maximum_height_m": float(initial_env.space_max[2]),
                        "head_max_speed_m_s": float(initial_env.head_v_max),
                        "follower_max_speed_m_s": float(initial_env.follower_v_max),
                        "collision_filter": initial_env.use_collision_filter,
                        "height_filter": initial_env.use_height_filter,
                        "power_parameters": initial_env.power_params,
                    }
                    with (output_dir / "config.json").open("w") as config_file:
                        json.dump(config, config_file, indent=2)
                state_hash = initial_layout_hash(initial_env)
                for method in methods:
                    env = copy.deepcopy(initial_env)
                    if initial_layout_hash(env) != state_hash:
                        raise RuntimeError("paired environments do not have the same initial state")
                    if method == "Heuristic":
                        trajectory = simulate_heuristic(env, reset=False)
                    else:
                        trajectory = simulate_mlp_policy(env, policies[method], reset=False)
                    row = {
                        "n_sensors": n_sensors, "n_uavs": n_uavs, "n_chains": env.n_chains, "seed": seed,
                        "area_m2": float(side * side), "side_m": float(side),
                        "initial_layout_sha256": state_hash, "method": method,
                        **rollout_metrics(env, trajectory, args.max_time),
                    }
                    results.append(row)
                    writer.writerow(row)
                    file.flush()
                    print(f"  {method}: {row['termination']}, time={row['capped_completion_time_s']:.2f} s, "
                          f"energy={row['energy_kj']:.2f} kJ, "
                          f"sensors={row['sensors_collected']}/{n_sensors}", flush=True)
    summary, differences = summarize(results, scenarios, args.trials, methods)
    write_rows(output_dir / "summary.csv", summary)
    write_rows(output_dir / "paired_differences.csv", differences)
    plot_results(summary, scenarios, args.trials, methods, output_dir)
    print(f"Comparison results saved to {output_dir}")


if __name__ == "__main__":
    main()
