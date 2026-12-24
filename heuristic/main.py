import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__:
    from .swarm_env import UAVSwarmEnv3D
    from .simulate_heuristic import simulate_heuristic
    from .rollout_visualization import (
        animate_rollout_trajectory_3d,
        plot_rollout_metrics,
        save_rollout_trajectory,
        visualize_rollout_trajectory_3d,
    )
else:
    from swarm_env import UAVSwarmEnv3D
    from simulate_heuristic import simulate_heuristic
    from rollout_visualization import (
        animate_rollout_trajectory_3d,
        plot_rollout_metrics,
        save_rollout_trajectory,
        visualize_rollout_trajectory_3d,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run the UAV swarm heuristic simulation.")
    parser.add_argument("-nu", "--n-uavs", type=int, default=3)
    parser.add_argument("-ns", "--n-sensors", type=int, default=10)
    parser.add_argument("-nc", "--n-chains", type=int, default=2)
    parser.add_argument("-cd", "--chain-depth", type=int)
    parser.add_argument("-st", "--star", action="store_true")
    parser.add_argument("-sim", "--sensor-init-mode", choices=("s", "c"), default="s")
    parser.add_argument("-nsc", "--n-sensor-clusters", type=int, default=3)
    parser.add_argument("-hm", "--head-motion", choices=("s", "r", "c"), default="c")
    parser.add_argument("-hnc", "--head-n-clusters", type=int, default=5)
    parser.add_argument("-hrp", "--head-replan-period", type=float, default=0.0)
    parser.add_argument("-hms", "--head-min-speed", type=float)
    parser.add_argument("-hsr", "--head-slow-radius", type=float)
    parser.add_argument("-mt", "--max-time", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--collision-filter", action="store_true")
    parser.add_argument("--height-filter", action="store_true")
    parser.add_argument("--legacy-clustering", action="store_true")
    parser.add_argument("-hcf", "--heuristic-connectivity-freq", type=int, default=1)
    parser.add_argument("-scm", "--sensor-cluster-metric", choices=("e", "p"), default="e")
    parser.add_argument("-srm", "--sensor-reach-margin", type=float, default=0.9)
    parser.add_argument("-nrm", "--no-reach-mask", action="store_true")
    parser.add_argument("-af", "--anim-frame-stride", type=int, default=5)
    parser.add_argument("-ai", "--anim-interval-ms", type=int, default=100)
    parser.add_argument("--no-animation", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.n_uavs < 2 or args.n_sensors < 1:
        parser.error("at least two UAVs and one sensor are required")
    if args.max_time <= 0 or args.n_chains < 1 or args.n_sensor_clusters < 1:
        parser.error("max-time, n-chains, and n-sensor-clusters must be positive")
    if args.chain_depth is not None and args.chain_depth < 1:
        parser.error("chain-depth must be positive")
    if args.anim_frame_stride < 1 or args.anim_interval_ms < 1:
        parser.error("animation frame stride and interval must be positive")
    return args


def main():
    args = parse_args()
    n_uavs = args.n_uavs
    env = UAVSwarmEnv3D(
        n_uavs=n_uavs,
        n_sensors=args.n_sensors,
        n_obstacles=0,
        box_size=1000.0,
        min_uav_height=2.0,
        com_params={
            "u2u_range": 10.0, "u2u_safe_dist": 0.5, "u2s_range": 5.0,
            "u2b_range": 20.0, "u2s_visibility_range": 100.0,
        },
        simulation_params={"init_time": 0.0, "dt": 0.1, "max_time": args.max_time, "max_energy": 1.0e5},
        reward_params={
            "sensor_collect_coeff": 1000.0 * np.ones(n_uavs, dtype=np.float32),
            "potential_diff_coeff": 10.0 * np.ones(n_uavs, dtype=np.float32),
            "min_uav_height_penalty_coeff": 0.0,
            "collision_penalty_coeff": 0.0,
            "connectivity_penalty_coeff": 0.0,
            "time_penalty_coeff": 0.0,
            "cbf_control_penalty_coeff": 0.0,
        },
        power_params={
            "P0": 79.86, "P1": 88.63, "v_tip": 120.0, "v0": 4.03,
            "d0": 0.6, "rho": 1.225, "s": 0.05, "A": 0.503,
        },
        head_v_max=7.0,
        follower_v_max=7.0,
        seed=args.seed,
        sensor_sequence_strategy="tsp",
        sensor_init_mode={"s": "stratified", "c": "clustered"}[args.sensor_init_mode],
        n_sensor_clusters=args.n_sensor_clusters,
        n_chains=args.n_chains,
        chain_depth=1 if args.star else args.chain_depth,
        connectivity_update_freq=args.heuristic_connectivity_freq,
    )
    env.set_sensor_clustering(
        {"e": "euclid", "p": "polar"}[args.sensor_cluster_metric],
        reach_margin=args.sensor_reach_margin,
        polar_use_reach_mask=not args.no_reach_mask,
    )
    env.set_head_motion(
        {"s": "stationary", "r": "random", "c": "cluster_tsp"}[args.head_motion],
        n_head_clusters=args.head_n_clusters,
        head_replan_period=args.head_replan_period,
        head_min_speed=args.head_min_speed,
        head_slow_radius=args.head_slow_radius,
    )
    trajectory = simulate_heuristic(
        env,
        connectivity_update_freq=args.heuristic_connectivity_freq,
        collision_filter=args.collision_filter,
        height_filter=args.height_filter,
    )
    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("rollout_visualizations") / f"heur_ns_{args.n_sensors}_nu_{n_uavs}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_rollout_trajectory(trajectory, str(output_dir / "rollout_trajectory.json.gz"))
    visualize_rollout_trajectory_3d(
        trajectory, frame_idx=-1, show_spheres=False,
        save_path=str(output_dir / "rollout_trajectory_3d.png"), show=False,
    )
    plot_rollout_metrics(trajectory, save_path=str(output_dir / "rollout_metrics.png"), show=False)
    if not args.no_animation:
        animate_rollout_trajectory_3d(
            trajectory,
            frame_stride=args.anim_frame_stride,
            interval_ms=args.anim_interval_ms,
            save_path=str(output_dir / "rollout_trajectory_3d.mp4"),
            show=False,
        )
    print(f"Simulated {len(trajectory['reward_per_step'])} steps; results saved to {output_dir}")


if __name__ == "__main__":
    main()
