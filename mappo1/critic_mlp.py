"""Centralized value function for the UAV swarm."""

import torch
from torch import nn


class CentralCriticMLP(nn.Module):
    """Encode each UAV's state and pool the swarm into a scalar value."""

    def __init__(self, hidden_dim=128):
        super().__init__()
        self.sensor_encoder = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.neighbor_encoder = nn.Sequential(
            nn.Linear(14, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.uav_encoder = nn.Sequential(
            nn.Linear(2 * hidden_dim + 12, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state):
        """Return one value per batch item, shaped (B,).

        UAV tensors use shape (B, U, ...), sensor tensors (B, S, ...),
        connectivity (B, U, U), and global scalars (B, 1). The state
        is produced by states_to_critic_tensors; all UAVs include the head.
        """
        uav_pos = state["uav_pos"]
        uav_vel = state["uav_vel"]
        n_uavs = uav_pos.shape[1]
        sensor_offset = state["sensor_pos"].unsqueeze(1) - uav_pos.unsqueeze(2)
        sensor_distance = torch.linalg.vector_norm(sensor_offset, dim=-1, keepdim=True)
        sensor_visited = state["sensor_visited"].unsqueeze(1).unsqueeze(-1)
        sensor_visited = sensor_visited.expand(-1, n_uavs, -1, -1).to(uav_pos.dtype)
        sensor_features = torch.cat((sensor_offset, sensor_distance, sensor_visited), dim=-1)
        sensor_embedding = self.sensor_encoder(sensor_features).mean(dim=2)

        neighbor_offset = uav_pos.unsqueeze(1) - uav_pos.unsqueeze(2)
        neighbor_velocity = uav_vel.unsqueeze(1) - uav_vel.unsqueeze(2)
        parent_ids = torch.arange(n_uavs, device=uav_pos.device)
        is_parent = state["uav_parent"].unsqueeze(-1) == parent_ids
        neighbor_features = torch.cat(
            (
                neighbor_offset,
                neighbor_velocity,
                state["uav_connectivity"].unsqueeze(-1).to(uav_pos.dtype),
                is_parent.unsqueeze(-1).to(uav_pos.dtype),
                state["neighbor_hop_ids"].unsqueeze(-1).to(uav_pos.dtype),
                state["parent_eligible"].unsqueeze(-1).to(uav_pos.dtype),
                state["cone_axis"],
                state["cone_half_angle"].unsqueeze(-1),
            ),
            dim=-1,
        )
        neighbor_embedding = self.neighbor_encoder(neighbor_features)
        other_uavs = ~torch.eye(n_uavs, dtype=torch.bool, device=uav_pos.device)
        neighbor_embedding = (neighbor_embedding * other_uavs[None, :, :, None]).sum(dim=2)
        neighbor_embedding = neighbor_embedding / (n_uavs - 1)

        global_features = torch.cat(
            (state["remaining_time"], state["u2s_range"], state["u2u_range"]), dim=-1
        ).unsqueeze(1).expand(-1, n_uavs, -1)
        uav_features = torch.cat(
            (
                uav_pos,
                uav_vel,
                state["uav_sensor_coverage"],
                state["remaining_energy"],
                state["is_head"],
                global_features,
                sensor_embedding,
                neighbor_embedding,
            ),
            dim=-1,
        )
        swarm_embedding = self.uav_encoder(uav_features).mean(dim=1)
        return self.value_head(swarm_embedding).squeeze(-1)
