import numpy as np


def _new_trajectory(env):
	return {
		"uav_locs": [env.uav_locs.copy()],
		"times": [env.current_time],
		"reward_per_step": [],
		"visited_fraction": [float(np.mean(env.visited))],
		"visited_mask": [np.asarray(env.visited, dtype=bool).copy()],
		"connectivity": [env.uav_connectivity.copy()],
		"sensor_locs": np.asarray(env.sensor_locs, dtype=np.float32).copy(),
		"base_station": np.asarray(env.bs_loc, dtype=np.float32).copy(),
		"u2u_range": float(env.u2u_range),
		"u2s_range": float(env.u2s_range),
		"u2u_safe_dist": float(env.u2u_safe_dist),
		"space_min": np.asarray(env.space_min, dtype=np.float32).copy(),
		"space_max": np.asarray(env.space_max, dtype=np.float32).copy(),
		"head_uav_idx": int(env.head_uav_idx),
		"follower_uav_ids": [i for i in range(env.n_uavs) if i != env.head_uav_idx],
	}


def _record_trajectory_step(trajectory, env, reward):
	trajectory["uav_locs"].append(env.uav_locs.copy())
	trajectory["times"].append(env.current_time)
	trajectory["reward_per_step"].append(float(reward))
	trajectory["visited_fraction"].append(float(np.mean(env.visited)))
	trajectory["visited_mask"].append(np.asarray(env.visited, dtype=bool).copy())
	trajectory["connectivity"].append(env.uav_connectivity.copy())


def _finalize_trajectory(trajectory, terminated, truncated):
	for key in ("uav_locs", "times", "reward_per_step", "visited_fraction", "visited_mask", "connectivity"):
		trajectory[key] = np.asarray(trajectory[key])
	trajectory["terminated"] = terminated
	trajectory["truncated"] = truncated
	return trajectory


def simulate_heuristic(
		env,
		max_steps=None,
		reset=True,
		connectivity_update_freq=1,
		collision_filter=False,
		height_filter=False,
		use_reachability_cone=True):
	"""
	Roll out the deterministic sensor-selection heuristic (no learning).

	With use_reachability_cone, each follower chooses its nearest unvisited sensor
	inside any valid neighbor cone and reparents to the largest such cone. Only
	parent-tree links are protected, and followers without a target move toward
	their parent.
	Connectivity is refreshed every step in this mode. If False, use the legacy
	clustering heuristic and connectivity_update_freq.

	Returns the trajectory and sensor_targets: (T, U) sensor indices.
	Each row records targets used for the next step; -1 means no target, including the final frame.
	sensor_collections records (uav_id, sensor_idx) pairs at each post-step frame.
	"""
	previous_freq = env.connectivity_update_freq
	previous_filters = (env.use_collision_filter, env.use_height_filter)
	previous_parent_tree_filter = getattr(env, "use_parent_tree_filter", False)
	env.connectivity_update_freq = max(1, int(connectivity_update_freq))
	env.use_collision_filter = bool(collision_filter)
	env.use_height_filter = bool(height_filter)
	env.use_parent_tree_filter = bool(use_reachability_cone)
	try:
		if reset:
			env.reset_env(env.n_sensors)
		else:
			env.update_states()
		if max_steps is None:
			max_steps = int(np.ceil((env.max_time - env.current_time) / env.dt))

		trajectory = _new_trajectory(env)
		trajectory["sensor_targets"] = []
		trajectory["sensor_collections"] = [[]]
		terminated = truncated = False
		for _ in range(max_steps):
			directions = env.select_follower_directions(use_reachability_cone=use_reachability_cone)
			targets = np.full(env.n_uavs, -1, dtype=int)
			for uav_id, sensor_idx in env._sensor_targets.items():
				if sensor_idx is not None:
					targets[uav_id] = sensor_idx
			trajectory["sensor_targets"].append(targets)
			_, reward, terminated, truncated, info = env.step(directions, sensor_targets=targets)
			_record_trajectory_step(trajectory, env, reward)
			trajectory["sensor_collections"].append(info["collected_sensors"])
			if terminated or truncated:
				break
		trajectory["sensor_targets"].append(np.full(env.n_uavs, -1, dtype=int))
		trajectory["sensor_targets"] = np.asarray(trajectory["sensor_targets"])
	finally:
		env.connectivity_update_freq = previous_freq
		env.use_collision_filter, env.use_height_filter = previous_filters
		env.use_parent_tree_filter = previous_parent_tree_filter

	return _finalize_trajectory(trajectory, terminated, truncated)
