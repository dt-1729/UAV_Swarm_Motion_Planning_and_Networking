"""Sensor and neighbor attention policy with previous neighbor targets."""

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .pair_policy_SA import PairPolicySA
else:
    from pair_policy_SA import PairPolicySA


class PairPolicySNA1(PairPolicySA):
    """Extend SA with attention over communication neighbors and their targets."""

    policy_name = "pair_policy_SNA1"
    requires_neighbor_targets = True

    def __init__(self, hidden_dim=128):
        super().__init__(hidden_dim=hidden_dim)
        self.neighbor_encoder = nn.Sequential(
            nn.Linear(16, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.neighbor_attention = nn.MultiheadAttention(hidden_dim, num_heads=1, batch_first=True)

    def forward(self, observation, parent_eligible, cone_axis, cone_half_angle):
        """Score sensor-parent pairs using the preceding step's neighbor targets.

        neighbor_mask identifies communication neighbors. neighbor_target_pos
        contains normalized locations and neighbor_target_valid marks targets
        available on the preceding step; missing locations are zero.
        """
        sensor_pos = observation["sensor_pos"]
        self_pos = observation["self_pos"]
        sensor_offset = sensor_pos - self_pos
        sensor_distance = torch.linalg.vector_norm(sensor_offset, dim=-1, keepdim=True)
        sensor_features = torch.cat((sensor_offset, sensor_distance), dim=-1)

        neighbor_offset = observation["neighbor_pos"] - self_pos
        relative_velocity = observation["neighbor_vel"] - observation["self_vel"]
        cos_half_angle = torch.cos(cone_half_angle)
        dot = torch.einsum("bsd,bud->bsu", sensor_offset, cone_axis)
        inside_cone = dot >= cos_half_angle.unsqueeze(1) * sensor_distance - 1e-10
        pair_mask = (
            ~observation["sensor_visited"].unsqueeze(-1)
            & parent_eligible.unsqueeze(1)
            & inside_cone
        )
        sensor_count = pair_mask.sum(dim=1, keepdim=False).unsqueeze(-1)
        neighbor_features = torch.cat(
            (
                neighbor_offset,
                relative_velocity,
                observation["neighbor_hop_ids"].unsqueeze(-1),
                cone_axis,
                ((1 - cos_half_angle) / 2).unsqueeze(-1),
                sensor_count,
                observation["neighbor_target_pos"],
                observation["neighbor_target_valid"].unsqueeze(-1).to(sensor_pos.dtype),
            ),
            dim=-1,
        )

        sensor_embedding = self.sensor_encoder(sensor_features)
        visited = observation["sensor_visited"]
        active = (~visited).any(dim=1)
        if active.any():
            active_embeddings = sensor_embedding[active]
            context, _ = self.sensor_attention(
                active_embeddings, active_embeddings, active_embeddings,
                key_padding_mask=visited[active], need_weights=False,
            )
            sensor_embedding = sensor_embedding.index_copy(0, active.nonzero(as_tuple=True)[0], context)

        neighbor_embedding = self.neighbor_encoder(neighbor_features)
        neighbor_mask = observation["neighbor_mask"]
        active = neighbor_mask.any(dim=1)
        if active.any():
            active_embeddings = neighbor_embedding[active]
            context, _ = self.neighbor_attention(
                active_embeddings, active_embeddings, active_embeddings,
                key_padding_mask=~neighbor_mask[active], need_weights=False,
            )
            neighbor_embedding = neighbor_embedding.index_copy(0, active.nonzero(as_tuple=True)[0], context)

        n_sensors = sensor_embedding.shape[1]
        n_uavs = neighbor_embedding.shape[1]
        angular_margin = torch.einsum(
            "bsd,bud->bsu", F.normalize(sensor_offset, dim=-1), cone_axis
        ) - cos_half_angle.unsqueeze(1)
        pair_features = torch.cat(
            (
                sensor_embedding.unsqueeze(2).expand(-1, -1, n_uavs, -1),
                neighbor_embedding.unsqueeze(1).expand(-1, n_sensors, -1, -1),
                angular_margin.unsqueeze(-1),
            ),
            dim=-1,
        )
        scores = self.pair_scorer(pair_features).squeeze(-1)
        flat_mask = pair_mask.flatten(start_dim=1)
        masked_scores = scores.flatten(start_dim=1).masked_fill(~flat_mask, -torch.inf)
        has_valid_pair = flat_mask.any(dim=-1, keepdim=True)
        masked_scores = torch.where(has_valid_pair, masked_scores, torch.zeros_like(masked_scores))
        probabilities = torch.softmax(masked_scores, dim=-1).masked_fill(~flat_mask, 0)
        return probabilities.reshape_as(scores), pair_mask
