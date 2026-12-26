"""Convert swarm states into inputs for pair policies and the critic."""

import numpy as np
import torch


def states_to_policy_tensors(
    states, device=None, include_neighbor_proximity=False, include_neighbor_targets=False
):
    """Return policy inputs batched in ascending follower UAV-ID order.

    The returned tuple can be passed directly to a pair policy. UAV IDs for
    the batch rows are sorted(states["follower_state"]). Set
    include_neighbor_proximity or include_neighbor_targets for policies that need them.
    """
    followers = states["follower_state"]
    follower_ids = sorted(followers)

    def batch(key, dtype):
        values = np.stack([followers[uav_id][key] for uav_id in follower_ids])
        return torch.as_tensor(values, dtype=dtype, device=device)

    observation = {
        "sensor_pos": batch("sensor_pos", torch.float32),
        "sensor_visited": batch("sensor_visited", torch.bool),
        "self_pos": batch("self_pos", torch.float32),
        "self_vel": batch("self_vel", torch.float32),
        "neighbor_pos": batch("neighbor_pos", torch.float32),
        "neighbor_vel": batch("neighbor_vel", torch.float32),
        "neighbor_hop_ids": batch("neighbor_hop_ids", torch.int64),
    }
    if include_neighbor_proximity or include_neighbor_targets:
        observation["neighbor_mask"] = batch("neighbor_mask", torch.bool)
    if include_neighbor_proximity:
        observation["neighbor_step_scale"] = batch("neighbor_step_scale", torch.float32)
        observation["u2s_range"] = batch("u2s_range", torch.float32)
    if include_neighbor_targets:
        observation["neighbor_target_pos"] = batch("neighbor_target_pos", torch.float32)
        observation["neighbor_target_valid"] = batch("neighbor_target_valid", torch.bool)
    return (
        observation,
        batch("parent_eligible", torch.bool),
        batch("cone_axis", torch.float32),
        batch("cone_half_angle", torch.float32),
    )


def states_to_critic_tensors(env, device=None):
    """Return one batched centralized state, including the head UAV."""
    def tensor(value, dtype):
        return torch.as_tensor(value, dtype=dtype, device=device).unsqueeze(0)

    is_head = np.zeros((env.n_uavs, 1), dtype=bool)
    is_head[env.head_uav_idx] = True
    neighbor_hop_ids = np.full((env.n_uavs, env.n_uavs), -1, dtype=int)
    parent_eligible = np.zeros((env.n_uavs, env.n_uavs), dtype=bool)
    cone_axis = np.zeros((env.n_uavs, env.n_uavs, 3))
    cone_half_angle = np.zeros((env.n_uavs, env.n_uavs))
    for uav_id, state in env.update_states()["follower_state"].items():
        neighbor_hop_ids[uav_id] = state["neighbor_hop_ids"]
        parent_eligible[uav_id] = state["parent_eligible"]
        cone_axis[uav_id] = state["cone_axis"]
        cone_half_angle[uav_id] = state["cone_half_angle"]
    scale = np.abs(np.max(env.space_span))
    return {
        "uav_pos": tensor(env._normalize_positions(env.uav_locs), torch.float32),
        "uav_vel": tensor(env.uav_velocities / env.follower_v_max, torch.float32),
        "uav_sensor_coverage": tensor(
            (env.uav_sensor_coverage / env.n_sensors)[:, None], torch.float32
        ),
        "remaining_energy": tensor((env.remaining_energy / env.max_energy)[:, None], torch.float32),
        "is_head": tensor(is_head, torch.bool),
        "sensor_pos": tensor(env._normalize_positions(env.sensor_locs), torch.float32),
        "sensor_visited": tensor(env.visited, torch.bool),
        "uav_connectivity": tensor(env.uav_connectivity, torch.bool),
        "uav_parent": tensor(env.uav_parent, torch.int64),
        "neighbor_hop_ids": tensor(neighbor_hop_ids, torch.int64),
        "parent_eligible": tensor(parent_eligible, torch.bool),
        "cone_axis": tensor(cone_axis, torch.float32),
        "cone_half_angle": tensor(cone_half_angle, torch.float32),
        "remaining_time": tensor([1 - env.current_time / env.max_time], torch.float32),
        "u2s_range": tensor([env.u2s_range / scale], torch.float32),
        "u2u_range": tensor([env.u2u_range / scale], torch.float32),
    }
