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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train or simulate a UAV swarm policy.")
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
    parser.add_argument(
        "--output-dir", type=Path,
        help="output directory; when resuming, creates a separate training directory",
    )
    parser.add_argument(
        "--mode", choices=("heuristic", "model", "train"),
        help="defaults to model when --model is supplied, otherwise heuristic",
    )
    parser.add_argument(
        "--model", type=Path,
        help="policy state_dict or training checkpoint for simulation or initializing training",
    )
    parser.add_argument(
        "--policy", choices=("pair_policy_mlp", "pair_policy_SA", "pair_policy_SNA", "pair_policy_SNA1"),
        help="policy architecture (default: pair_policy_mlp, or inferred from the checkpoint)",
    )
    parser.add_argument(
        "--episodes", type=int, default=100,
        help="number of training episodes to run (additional episodes when resuming)",
    )
    parser.add_argument(
        "--checkpoint-every", type=int, default=25,
        help="save a training checkpoint every N episodes; 0 disables periodic checkpoints",
    )
    parser.add_argument(
        "--resume", type=Path,
        help="resume with the same environment options, saving in the original run directory by default",
    )
    args = parser.parse_args(argv)
    if args.mode is None:
        args.mode = "model" if args.model is not None else "heuristic"
    if args.mode == "heuristic" and args.model is not None:
        parser.error("--model cannot be used with --mode heuristic")
    if args.resume is not None and args.mode != "train":
        parser.error("--resume requires --mode train")
    if args.resume is not None and args.model is not None:
        parser.error("--resume cannot be combined with --model")
    if args.episodes < 1 or args.checkpoint_every < 0:
        parser.error("episodes must be positive and checkpoint-every must be nonnegative")
    if args.n_uavs < 2 or args.n_sensors < 1:
        parser.error("at least two UAVs and one sensor are required")
    if args.max_time <= 0 or args.n_chains < 1 or args.n_sensor_clusters < 1:
        parser.error("max-time, n-chains, and n-sensor-clusters must be positive")
    if args.chain_depth is not None and args.chain_depth < 1:
        parser.error("chain-depth must be positive")
    if args.anim_frame_stride < 1 or args.anim_interval_ms < 1:
        parser.error("animation frame stride and interval must be positive")
    return args


def build_environment(args, box_size=1000.0):
    """Create the configured environment with fixed physical communication ranges."""
    n_uavs = args.n_uavs
    scale = 1000.0 / box_size
    env = UAVSwarmEnv3D(
        n_uavs=n_uavs,
        n_sensors=args.n_sensors,
        n_obstacles=0,
        box_size=box_size,
        min_uav_height=2.0 * scale,
        com_params={
            "u2u_range": 10.0 * scale, "u2u_safe_dist": 0.5 * scale,
            "u2s_range": 5.0 * scale, "u2b_range": 20.0 * scale,
            "u2s_visibility_range": 100.0 * scale,
        },
        simulation_params={"init_time": 0.0, "dt": 0.1, "max_time": args.max_time, "max_energy": 1.0e5},
        reward_params={
            "sensor_collect_coeff": 1000.0 * np.ones(n_uavs, dtype=np.float32),
            "time_penalty_coeff": 1.0,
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
    return env


def main():
    args = parse_args()
    n_uavs = args.n_uavs
    env = build_environment(args)
    if args.mode == "heuristic":
        trajectory = simulate_heuristic(
            env,
            connectivity_update_freq=args.heuristic_connectivity_freq,
            collision_filter=args.collision_filter,
            height_filter=args.height_filter,
        )
    else:
        import torch
        if __package__:
            from .pair_policy_mlp import create_pair_policy, load_pair_policy, policy_from_state_dict
        else:
            from pair_policy_mlp import create_pair_policy, load_pair_policy, policy_from_state_dict

        torch.manual_seed(args.seed)
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
        if checkpoint is not None:
            policy = policy_from_state_dict(checkpoint["policy"], args.policy)
        elif args.model is not None:
            policy = load_pair_policy(args.model, args.policy)
        else:
            policy = create_pair_policy(args.policy or "pair_policy_mlp")
        env.use_collision_filter = args.collision_filter
        env.use_height_filter = args.height_filter
        if args.mode == "train":
            if __package__:
                from .critic_mlp import CentralCriticMLP
                from .training_pipeline import MAPPOTrainer
            else:
                from critic_mlp import CentralCriticMLP
                from training_pipeline import MAPPOTrainer

            run_keys = (
                "n_uavs", "n_sensors", "n_chains", "chain_depth", "star",
                "sensor_init_mode", "n_sensor_clusters", "head_motion", "head_n_clusters",
                "head_replan_period", "head_min_speed", "head_slow_radius", "max_time", "seed",
                "collision_filter", "height_filter", "heuristic_connectivity_freq",
                "sensor_cluster_metric", "sensor_reach_margin", "no_reach_mask",
            )
            run_config = {key: getattr(args, key) for key in run_keys}
            critic_dim = checkpoint["critic"]["sensor_encoder.0.weight"].shape[0] if checkpoint else 128
            trainer = MAPPOTrainer(env, policy, CentralCriticMLP(hidden_dim=critic_dim), run_config=run_config)
            if checkpoint is not None:
                trainer.load_checkpoint(checkpoint)
            output_dir = args.output_dir
            resume_in_place = args.resume is not None and output_dir is None
            if resume_in_place:
                checkpoint_dir = args.resume.resolve().parent
                output_dir = checkpoint_dir.parent if checkpoint_dir.name == "checkpoints" else checkpoint_dir
            elif output_dir is None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                output_dir = Path("training_results") / policy.policy_name / f"train_ns_{args.n_sensors}_nu_{n_uavs}_{stamp}"
            if args.resume is not None and args.output_dir is not None:
                output_dir.mkdir(parents=True, exist_ok=False)
            elif not resume_in_place:
                if any((output_dir / name).exists() for name in ("policy.pt", "critic.pt", "checkpoint_final.pt", "checkpoints")):
                    raise FileExistsError(f"Training output already exists in {output_dir}; choose a new output directory")
                output_dir.mkdir(parents=True, exist_ok=True)
            final_episode = trainer.episodes_completed + args.episodes
            suffix = f"_{final_episode:06d}" if resume_in_place else ""
            final_checkpoint = output_dir / f"checkpoint_final{suffix}.pt"
            output_paths = [
                final_checkpoint,
                output_dir / f"policy{suffix}.pt",
                output_dir / f"critic{suffix}.pt",
                output_dir / f"training_metrics{suffix}.csv",
                output_dir / f"training_plot{suffix}.png",
            ]
            if args.checkpoint_every:
                first_checkpoint = (trainer.episodes_completed // args.checkpoint_every + 1) * args.checkpoint_every
                output_paths.extend(
                    output_dir / "checkpoints" / f"episode_{episode:06d}.pt"
                    for episode in range(first_checkpoint, final_episode + 1, args.checkpoint_every)
                )
            for path in output_paths:
                if path.exists():
                    raise FileExistsError(f"Training output already exists: {path}")
            print(f"Training for {args.episodes} episodes; checkpoints will be saved to {output_dir}")
            trainer.train(
                args.episodes, checkpoint_dir=output_dir / "checkpoints",
                checkpoint_every=args.checkpoint_every, output_dir=output_dir, suffix=suffix,
            )
            trainer.save_checkpoint(final_checkpoint)
            trainer.save(output_dir, suffix=suffix)
            print(f"Training checkpoints and plots saved to {output_dir}")
            return

        if __package__:
            from .simulate_mlp_policy import simulate_mlp_policy
        else:
            from simulate_mlp_policy import simulate_mlp_policy
        trajectory = simulate_mlp_policy(env, policy)
    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "heur" if args.mode == "heuristic" else (
            "mlp" if policy.policy_name == "pair_policy_mlp" else policy.policy_name
        )
        output_dir = Path("rollout_visualizations") / f"{prefix}_ns_{args.n_sensors}_nu_{n_uavs}_{stamp}"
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
