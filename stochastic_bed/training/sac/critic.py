"""Q-value of a design given the history."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...policies.hybrid import MeanHistoryEncoder


class Critic(nn.Module):
    def __init__(
        self,
        d: int,  # Number of nodes
        enc_hidden_dim: int = 256,
        enc_output_dim: int = 64,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.history_encoder = MeanHistoryEncoder(d, enc_hidden_dim, enc_output_dim)

        self.q_fc1 = nn.Linear(enc_output_dim + 2 * d, hidden_dim)
        self.q_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q_fc3 = nn.Linear(hidden_dim, 1)
        self.layer_norm1 = nn.LayerNorm(hidden_dim)

        # Initialization
        nn.init.xavier_uniform_(self.q_fc1.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.zeros_(self.q_fc1.bias)
        nn.init.xavier_uniform_(self.q_fc2.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.zeros_(self.q_fc2.bias)
        nn.init.xavier_uniform_(self.q_fc3.weight, gain=1.0)
        nn.init.zeros_(self.q_fc3.bias)

    def forward(self, hist_designs, hist_outcomes, design, time_mask=None):
        enc = self.history_encoder(hist_designs, hist_outcomes, time_mask)
        x = torch.cat([enc, design.flatten(start_dim=1)], dim=-1)  # [B, enc_output_dim + 2*d]

        h1 = self.q_fc1(x)
        h1 = self.layer_norm1(h1)
        h1 = F.relu(h1)

        h2 = self.q_fc2(h1)
        h2 = F.relu(h2)

        out = self.q_fc3(h2)  # [B, 1]
        return out.squeeze(-1)  # [B]
