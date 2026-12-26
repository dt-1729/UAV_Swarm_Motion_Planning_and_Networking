"""MAPPO training for the pair policy and centralized swarm critic.

Create a configured UAVSwarmEnv3D, pair policy, and CentralCriticMLP, then
call MAPPOTrainer(env, policy, critic).train(num_episodes). Pass output_dir to
save episode metrics and plots. Use save() to write the policy state_dict in the
format accepted by main.py --model.
"""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

if __package__:
    from .adapter import states_to_critic_tensors, states_to_policy_tensors
else:
    from adapter import states_to_critic_tensors, states_to_policy_tensors


def _snapshot(tensors):
    return {key: value.clone() for key, value in tensors.items()}


def _batch_states(states):
    return {key: torch.cat([state[key] for state in states]) for key in states[0]}


_METRIC_FIELDS = (
    "episode", "steps", "reward", "visited_fraction", "policy_loss",
    "value_loss", "entropy", "terminated", "truncated",
)


def plot_training_history(history, path):
    """Plot episode metrics and their trailing 10-episode means."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(13, 9), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 2)
    episodes = np.asarray([row["episode"] for row in history])
    for ax, (key, label) in zip(axes.flat, (
        ("reward", "Episode reward"),
        ("visited_fraction", "Sensors collected (fraction)"),
        ("steps", "Episode steps"),
        ("policy_loss", "Policy loss"),
        ("value_loss", "Value loss"),
        ("entropy", "Mean follower entropy"),
    )):
        values = np.asarray([np.nan if row[key] is None else row[key] for row in history], dtype=float)
        valid = np.isfinite(values)
        if valid.any():
            window = np.ones(10)
            sums = np.convolve(np.where(valid, values, 0), window, mode="full")[:len(values)]
            counts = np.convolve(valid.astype(float), window, mode="full")[:len(values)]
            moving_average = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
            ax.plot(episodes, values, color="tab:blue", alpha=0.35, marker=".", markersize=3, label="Episode")
            ax.plot(episodes, moving_average, color="tab:blue", label="10-episode mean")
        else:
            ax.text(0.5, 0.5, "Not recorded", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(label)
        ax.set_xlabel("Episode")
        ax.grid(alpha=0.25)
    axes.flat[0].legend()
    figure.savefig(path, dpi=150)


class MAPPOTrainer:
    """Train one shared follower policy using one complete episode per update."""

    def __init__(
        self,
        env,
        policy,
        critic,
        device="cpu",
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        ppo_clip=0.2,
        entropy_coef=0.01,
        update_epochs=4,
        minibatch_size=32,
        max_grad_norm=0.5,
        run_config=None,
    ):
        self.env = env
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.critic = critic.to(self.device)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ppo_clip = ppo_clip
        self.entropy_coef = entropy_coef
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm
        self.run_config = run_config
        self.episodes_completed = 0
        self.training_history = []

    def collect_episode(self):
        """Collect exactly one trajectory, stopping at termination or truncation."""
        env = self.env
        previous_filter = env.use_parent_tree_filter
        env.use_parent_tree_filter = True
        steps = []
        include_neighbor_proximity = getattr(self.policy, "requires_neighbor_proximity", False)
        include_neighbor_targets = getattr(self.policy, "requires_neighbor_targets", False)
        try:
            env.reset_env(env.n_sensors)
            follower_ids = [i for i in range(env.n_uavs) if i != env.head_uav_idx]
            with torch.no_grad():
                while True:
                    env.update_uav_connectivity()
                    critic_state = _snapshot(states_to_critic_tensors(env, device=self.device))
                    value = self.critic(critic_state).squeeze(0)
                    sensor_targets = np.full(env.n_uavs, -1, dtype=int)
                    directions = []
                    decisions = []

                    for uav_id in follower_ids:
                        state = env.update_states(
                            include_neighbor_proximity=include_neighbor_proximity,
                            include_neighbor_targets=include_neighbor_targets,
                        )["follower_state"][uav_id]
                        observation, eligible, axis, angle = states_to_policy_tensors(
                            {"follower_state": {uav_id: state}}, device=self.device,
                            include_neighbor_proximity=include_neighbor_proximity,
                            include_neighbor_targets=include_neighbor_targets,
                        )
                        observation = _snapshot(observation)
                        eligible, axis, angle = eligible.clone(), axis.clone(), angle.clone()
                        probabilities, pair_mask = self.policy(observation, eligible, axis, angle)
                        if pair_mask.any():
                            distribution = Categorical(probs=probabilities.flatten(start_dim=1))
                            action = distribution.sample()
                            sensor_id, parent_id = divmod(action.item(), env.n_uavs)
                            env.uav_parent[uav_id] = parent_id
                            sensor_targets[uav_id] = sensor_id
                            directions.append(env._direction_to_sensor(uav_id, sensor_id))
                            decisions.append(
                                (observation, eligible, axis, angle, action, distribution.log_prob(action))
                            )
                        else:
                            directions.append(env._direction_to_parent(uav_id))

                    _, reward, terminated, truncated, info = env.step(
                        np.asarray(directions), sensor_targets=sensor_targets
                    )
                    steps.append({
                        "critic_state": critic_state,
                        "value": value,
                        "reward": reward,
                        "decisions": decisions,
                    })
                    if terminated or truncated:
                        if terminated:
                            bootstrap = torch.zeros_like(value)
                        else:
                            next_state = states_to_critic_tensors(env, device=self.device)
                            bootstrap = self.critic(next_state).squeeze(0)
                        break
        finally:
            env.use_parent_tree_filter = previous_filter

        return {
            "steps": steps,
            "bootstrap": bootstrap,
            "terminated": terminated,
            "truncated": truncated,
            "visited_fraction": info["visited_fraction"],
        }

    def update(self, episode):
        """Compute GAE and update the policy and critic from this trajectory."""
        steps = episode["steps"]
        values = torch.stack([step["value"] for step in steps])
        advantages = torch.zeros_like(values)
        gae = torch.zeros_like(episode["bootstrap"])
        next_value = episode["bootstrap"]
        for index in reversed(range(len(steps))):
            delta = steps[index]["reward"] + self.gamma * next_value - values[index]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[index] = gae
            next_value = values[index]
        returns = advantages + values
        if len(steps) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        policy_loss_sum = 0.0
        value_loss_sum = 0.0
        entropy_sum = 0.0
        policy_updates = 0
        value_updates = 0
        for _ in range(self.update_epochs):
            indices = torch.randperm(len(steps)).tolist()
            for start in range(0, len(steps), self.minibatch_size):
                batch_indices = indices[start:start + self.minibatch_size]
                batch_steps = [steps[index] for index in batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                decisions = []
                decision_steps = []
                for batch_index, step in enumerate(batch_steps):
                    decisions.extend(step["decisions"])
                    decision_steps.extend([batch_index] * len(step["decisions"]))
                if decisions:
                    observations = _batch_states([decision[0] for decision in decisions])
                    eligible = torch.cat([decision[1] for decision in decisions])
                    axis = torch.cat([decision[2] for decision in decisions])
                    angle = torch.cat([decision[3] for decision in decisions])
                    actions = torch.cat([decision[4] for decision in decisions])
                    old_log_probs = torch.cat([decision[5] for decision in decisions])
                    probabilities, _ = self.policy(observations, eligible, axis, angle)
                    distribution = Categorical(probs=probabilities.flatten(start_dim=1))
                    step_indices = torch.tensor(decision_steps, device=self.device)
                    log_ratio = torch.zeros(len(batch_steps), device=self.device).index_add(
                        0, step_indices, distribution.log_prob(actions) - old_log_probs
                    )
                    entropy = torch.zeros(len(batch_steps), device=self.device).index_add(
                        0, step_indices, distribution.entropy()
                    )
                    counts = torch.bincount(step_indices, minlength=len(batch_steps))
                    active = counts > 0
                    ratio = log_ratio[active].exp()
                    objective = ratio * batch_advantages[active]
                    clipped = ratio.clamp(1 - self.ppo_clip, 1 + self.ppo_clip) * batch_advantages[active]
                    mean_entropy = (entropy[active] / counts[active]).mean()
                    policy_loss = -torch.minimum(objective, clipped).mean() - self.entropy_coef * mean_entropy

                    self.policy_optimizer.zero_grad()
                    policy_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.policy_optimizer.step()
                    policy_loss_sum += policy_loss.item()
                    entropy_sum += mean_entropy.item()
                    policy_updates += 1

                critic_states = _batch_states([step["critic_state"] for step in batch_steps])
                value_loss = (self.critic(critic_states) - batch_returns).square().mean()
                self.critic_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()
                value_loss_sum += value_loss.item()
                value_updates += 1

        return {
            "policy_loss": policy_loss_sum / policy_updates if policy_updates else None,
            "value_loss": value_loss_sum / value_updates,
            "entropy": entropy_sum / policy_updates if policy_updates else None,
        }

    def train(self, num_episodes, checkpoint_dir=None, checkpoint_every=25, output_dir=None, suffix=""):
        """Train additional episodes, optionally saving checkpoints and training plots."""
        metrics_path = plot_path = None
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = output_dir / f"training_metrics{suffix}.csv"
            plot_path = output_dir / f"training_plot{suffix}.png"
            if plot_path.exists():
                raise FileExistsError(f"Training plot already exists: {plot_path}")
            with metrics_path.open("x", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=_METRIC_FIELDS)
                writer.writeheader()
                writer.writerows(self.training_history)
            if len(self.training_history) < self.episodes_completed:
                print("Earlier episode metrics are unavailable in this checkpoint; the plot will be incomplete.")

        history = []
        for index in range(num_episodes):
            episode = self.collect_episode()
            metrics = self.update(episode)
            self.episodes_completed += 1
            metrics.update({
                "episode": self.episodes_completed,
                "steps": len(episode["steps"]),
                "reward": float(sum(step["reward"] for step in episode["steps"])),
                "visited_fraction": episode["visited_fraction"],
                "terminated": episode["terminated"],
                "truncated": episode["truncated"],
            })
            history.append(metrics)
            self.training_history.append(metrics)
            if metrics_path is not None:
                with metrics_path.open("a", newline="", encoding="utf-8") as file:
                    csv.DictWriter(file, fieldnames=_METRIC_FIELDS).writerow(metrics)
            print(
                f"episode: {metrics['episode']}\tsteps: {metrics['steps']}\t"
                f"reward: {metrics['reward']:.6g}\tvisited: {metrics['visited_fraction']:.4f}"
            )
            if checkpoint_dir is not None and checkpoint_every > 0 and self.episodes_completed % checkpoint_every == 0:
                path = Path(checkpoint_dir) / f"episode_{self.episodes_completed:06d}.pt"
                self.save_checkpoint(path)
                print(f"Saved checkpoint: {path}")
            if plot_path is not None and (
                index == 0 or index == num_episodes - 1
                or self.episodes_completed % (checkpoint_every if checkpoint_every > 0 else 25) == 0
            ):
                plot_training_history(self.training_history, plot_path)
        return history

    def save_checkpoint(self, path):
        """Save the complete training state at an episode boundary."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rng_name, rng_keys, rng_pos, rng_has_gauss, rng_cached = self.env.rng.get_state()
        checkpoint = {
            "policy": self.policy.state_dict(),
            "policy_type": self.policy.policy_name,
            "critic": self.critic.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "episodes_completed": self.episodes_completed,
            "training_history": self.training_history,
            "run_config": self.run_config,
            "torch_rng": torch.get_rng_state(),
            "env_rng": (rng_name, rng_keys.tolist(), rng_pos, rng_has_gauss, rng_cached),
        }
        with path.open("xb") as file:
            torch.save(checkpoint, file)

    def load_checkpoint(self, checkpoint):
        """Restore training state; the environment configuration must match."""
        if checkpoint["run_config"] != self.run_config:
            raise ValueError(
                f"Checkpoint environment configuration {checkpoint['run_config']} "
                f"does not match current configuration {self.run_config}"
            )
        self.policy.load_state_dict(checkpoint["policy"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.policy_optimizer.load_state_dict(checkpoint["policy_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.episodes_completed = checkpoint["episodes_completed"]
        self.training_history = checkpoint.get("training_history", []).copy()
        rng_name, rng_keys, rng_pos, rng_has_gauss, rng_cached = checkpoint["env_rng"]
        self.env.rng.set_state((rng_name, np.asarray(rng_keys, dtype=np.uint32), rng_pos, rng_has_gauss, rng_cached))
        torch.set_rng_state(checkpoint["torch_rng"])

    def save(self, output_dir, suffix=""):
        """Save policy and critic state_dicts; the policy can be used by main.py."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, model in (("policy", self.policy), ("critic", self.critic)):
            with (output_dir / f"{name}{suffix}.pt").open("xb") as file:
                torch.save(model.state_dict(), file)
