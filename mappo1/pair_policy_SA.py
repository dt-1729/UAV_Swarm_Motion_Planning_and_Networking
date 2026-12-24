"""Sensor-aware pair policy with self-attention over sensor embeddings."""

import torch
from torch import nn
from torch.nn import functional as F


class PairPolicySA(nn.Module):
    """Score sensor-parent pairs using sensor self-attention and shared MLPs."""

    policy_name = "pair_policy_SA"

    def __init__(self, hidden_dim=128):
        super().__init__()
        self.sensor_encoder = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.neighbor_encoder = nn.Sequential(
            nn.Linear(12, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.pair_scorer = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.sensor_attention = nn.MultiheadAttention(hidden_dim, num_heads=1, batch_first=True)

    def forward(self, observation, parent_eligible, cone_axis, cone_half_angle):
        """Return pair probabilities and their validity mask, both shaped (B, S, U).

        Observation tensors are batched versions of the follower state produced
        by update_states. Floating tensors must use the model's dtype. The
        boolean parent_eligible (B, U) must include neighbor, tree, degree,
        link-range, and cone-feasibility checks. cone_axis (B, U, 3) is a unit
        vector and cone_half_angle (B, U) is in radians; both describe the
        neighbors' one-step cones. Masked slots must contain finite values.

        Invalid pairs have probability zero. If a batch item has no valid pair,
        all its probabilities are zero and the caller must use the parent-motion
        fallback instead of sampling.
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
