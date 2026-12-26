"""Simulate sensor and parent selection with either pair policy."""

import numpy as np
import torch

if __package__:
    from .adapter import states_to_policy_tensors
    from .simulate_heuristic import _new_trajectory, _record_trajectory_step, _finalize_trajectory
else:
    from adapter import states_to_policy_tensors
    from simulate_heuristic import _new_trajectory, _record_trajectory_step, _finalize_trajectory


def simulate_mlp_policy(env, policy, max_steps=None, reset=True):
    """Run a greedy policy rollout, protecting the selected parent tree.

    Followers select in UAV-ID order, so each choice uses the updated tree.
    A follower with no valid pair moves toward its current parent.
    """
    previous_filter = env.use_parent_tree_filter
    env.use_parent_tree_filter = True
    policy.eval()
    include_neighbor_proximity = getattr(policy, "requires_neighbor_proximity", False)
    include_neighbor_targets = getattr(policy, "requires_neighbor_targets", False)
    try:
        if reset:
            env.reset_env(env.n_sensors)
        if max_steps is None:
            max_steps = int(np.ceil((env.max_time - env.current_time) / env.dt))

        follower_ids = [i for i in range(env.n_uavs) if i != env.head_uav_idx]
        trajectory = _new_trajectory(env)
        trajectory["sensor_targets"] = []
        trajectory["parent_targets"] = []
        trajectory["sensor_collections"] = [[]]
        terminated = truncated = False

        with torch.no_grad():
            for _ in range(max_steps):
                env.update_uav_connectivity()
                sensor_targets = np.full(env.n_uavs, -1, dtype=int)
                parent_targets = np.full(env.n_uavs, -1, dtype=int)
                directions = []

                for uav_id in follower_ids:
                    state = env.update_states(
                        include_neighbor_proximity=include_neighbor_proximity,
                        include_neighbor_targets=include_neighbor_targets,
                    )["follower_state"][uav_id]
                    inputs = states_to_policy_tensors(
                        {"follower_state": {uav_id: state}},
                        include_neighbor_proximity=include_neighbor_proximity,
                        include_neighbor_targets=include_neighbor_targets,
                    )
                    probabilities, pair_mask = policy(*inputs)
                    if pair_mask.any():
                        pair_index = probabilities[0].argmax().item()
                        sensor_id, parent_id = divmod(pair_index, env.n_uavs)
                        env.uav_parent[uav_id] = parent_id
                        sensor_targets[uav_id] = sensor_id
                        parent_targets[uav_id] = parent_id
                        direction = env._direction_to_sensor(uav_id, sensor_id)
                    else:
                        direction = env._direction_to_parent(uav_id)
                    directions.append(direction)

                trajectory["sensor_targets"].append(sensor_targets)
                trajectory["parent_targets"].append(parent_targets)
                _, reward, terminated, truncated, info = env.step(
                    np.asarray(directions), sensor_targets=sensor_targets,
                )
                # print(
                #     f"reward: {reward:.6g}\t"
                #     f"sensor_collection_reward: {info['reward_sensor_collection']:.6g}\t"
                #     f"time_penalty: {info['reward_time_penalty']:.6g}\t"
                #     f"cumulative_reward: {env.cumulative_reward:.6g}"
                # )
                _record_trajectory_step(trajectory, env, reward)
                trajectory["sensor_collections"].append(info["collected_sensors"])
                if terminated or truncated:
                    break

        trajectory["sensor_targets"].append(np.full(env.n_uavs, -1, dtype=int))
        trajectory["parent_targets"].append(np.full(env.n_uavs, -1, dtype=int))
        trajectory["sensor_targets"] = np.asarray(trajectory["sensor_targets"])
        trajectory["parent_targets"] = np.asarray(trajectory["parent_targets"])
        return _finalize_trajectory(trajectory, terminated, truncated)
    finally:
        env.use_parent_tree_filter = previous_filter
