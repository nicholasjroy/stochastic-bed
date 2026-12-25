"""Shared building blocks for policies and posteriors: MLP and history encoder."""

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: tuple[int, ...]):
        super().__init__()
        dims = (input_dim, *hidden_dims)
        layers = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class HistoryEncoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: tuple[int, ...] = (256, 256)):
        super().__init__()
        self.output_dim = output_dim
        self.mlp = MLP(input_dim, output_dim, hidden_dims)

    def forward(self, hist_designs, hist_outcomes):
        B, t = hist_designs.shape[:2]

        if t == 0:
            return hist_designs.new_zeros(B, self.output_dim)

        xi_flat = hist_designs.flatten(start_dim=2)  # [B, t, D*p]
        x = torch.cat([xi_flat, hist_outcomes], dim=-1)  # [B, t, D*p + D]

        z = self.mlp(x)  # [B, t, output_dim]
        return z.sum(dim=1)  # [B, output_dim]
