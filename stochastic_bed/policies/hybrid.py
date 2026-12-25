"""Policy networks map history to a [2, d] design (intervened node and its value)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal, TransformedDistribution
from torch.distributions.transforms import TanhTransform


class MeanHistoryEncoder(nn.Module):
    """Mean-pooled history encoder, with an optional mask for padded histories."""

    def __init__(self, d: int, hidden_dim: int = 256, output_dim: int = 64):
        super().__init__()
        self.output_dim = output_dim
        self.enc_fc1 = nn.Linear(3 * d, hidden_dim)
        self.enc_fc2 = nn.Linear(hidden_dim, output_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, hist_designs, hist_outcomes, time_mask=None):
        B, t = hist_designs.shape[:2]

        if t == 0:
            return hist_designs.new_zeros(B, self.output_dim)

        xi_flat = hist_designs.flatten(start_dim=2)  # [B, t, 2*d]
        x = torch.cat([xi_flat, hist_outcomes], dim=-1)  # [B, t, 3*d]

        h = self.enc_fc1(x)
        h = self.layer_norm(h)
        h = F.relu(h)
        out = self.enc_fc2(h)  # [B, t, output_dim]

        if time_mask is None:
            return out.mean(dim=1)

        tm = time_mask.float().unsqueeze(-1)  # [B, t, 1]
        return (out * tm).sum(dim=1) / tm.sum(dim=1).clamp_min(1.0)


class TanhGaussianPolicy(nn.Module):
    def __init__(
        self,
        d: int,  # Number of nodes
        enc_hidden_dim: int = 256,
        enc_output_dim: int = 64,
        hidden_dim: int = 256,
        min_std: float = 0.01,
        max_std: float = 3.0,
        init_mean: float = 0.0,
        init_std: float = 1.0,
    ):
        super().__init__()
        self.d = d
        self.history_encoder = MeanHistoryEncoder(d, enc_hidden_dim, enc_output_dim)

        self.min_log_std = math.log(min_std)
        self.max_log_std = math.log(max_std)

        # Discrete head: which node to intervene on
        self.disc_fc1 = nn.Linear(enc_output_dim, hidden_dim)
        self.disc_fc_mid = nn.Linear(hidden_dim, hidden_dim)
        self.disc_fc2 = nn.Linear(hidden_dim, d)
        self.disc_ln1 = nn.LayerNorm(hidden_dim)

        # Continuous heads: intervention value, given the node
        self.mean_fc1 = nn.Linear(enc_output_dim + d, hidden_dim)
        self.mean_fc_mid = nn.Linear(hidden_dim, hidden_dim)
        self.mean_fc2 = nn.Linear(hidden_dim, 1)
        self.mean_ln1 = nn.LayerNorm(hidden_dim)

        self.log_std_fc1 = nn.Linear(enc_output_dim + d, hidden_dim)
        self.log_std_fc_mid = nn.Linear(hidden_dim, hidden_dim)
        self.log_std_fc2 = nn.Linear(hidden_dim, 1)
        self.log_std_ln1 = nn.LayerNorm(hidden_dim)

        # Initialization
        for layer in [
            self.disc_fc1,
            self.disc_fc_mid,
            self.mean_fc1,
            self.mean_fc_mid,
            self.log_std_fc1,
            self.log_std_fc_mid,
        ]:
            nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain("relu"))
            nn.init.zeros_(layer.bias)

        for layer in [self.disc_fc2, self.mean_fc2, self.log_std_fc2]:
            nn.init.xavier_uniform_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)

        self.mean_fc2.bias.data.add_(init_mean)
        self.log_std_fc2.bias.data.add_(math.log(max(init_std, 1e-8)))

        self._tanh = TanhTransform(cache_size=1)

    def node_logits(self, enc):
        h = self.disc_ln1(self.disc_fc1(enc))
        h = F.relu(h)
        h = self.disc_fc_mid(h)
        h = F.relu(h)
        return self.disc_fc2(h)  # [B, d]

    def _value_params(self, enc, node):
        z = torch.cat([enc, node], dim=-1)  # [B, enc_output_dim + d]

        hm = self.mean_ln1(self.mean_fc1(z))
        hm = F.relu(hm)
        hm = self.mean_fc_mid(hm)
        hm = F.relu(hm)
        mean = self.mean_fc2(hm).squeeze(-1)  # [B]

        hs = self.log_std_ln1(self.log_std_fc1(z))
        hs = F.relu(hs)
        hs = self.log_std_fc_mid(hs)
        hs = F.relu(hs)
        log_std = self.log_std_fc2(hs).squeeze(-1)
        log_std = torch.clamp(log_std, self.min_log_std, self.max_log_std)
        std = torch.exp(log_std)
        return mean, std

    def sample_value(self, enc, node_idx):
        """Sample a value for the given node, returning the design and the value's log-probability."""
        node = F.one_hot(node_idx.long(), num_classes=self.d).float()  # [B, d]
        mean, std = self._value_params(enc, node)

        value_dist = TransformedDistribution(Normal(mean, std), [self._tanh])
        value = value_dist.rsample()  # [B]

        design = torch.stack([node, node * value.unsqueeze(-1)], dim=1)  # [B, 2, d]
        return design, value_dist.log_prob(value)

    def forward(self, hist_designs, hist_outcomes):
        enc = self.history_encoder(hist_designs, hist_outcomes)  # [B, enc_output_dim]
        node_idx = Categorical(logits=self.node_logits(enc)).sample()  # [B]
        design, _ = self.sample_value(enc, node_idx)
        return design

    @torch.no_grad()
    def mean_action(self, hist_designs, hist_outcomes):
        """Most likely node, with its value set to the squashed mean."""
        enc = self.history_encoder(hist_designs, hist_outcomes)  # [B, enc_output_dim]
        node_idx = self.node_logits(enc).argmax(dim=-1)
        node = F.one_hot(node_idx, num_classes=self.d).float()  # [B, d]

        mean, _ = self._value_params(enc, node)
        value = torch.tanh(mean)

        return torch.stack([node, node * value.unsqueeze(-1)], dim=1)  # [B, 2, d]


class RandomPolicy(nn.Module):
    def __init__(
        self,
        d: int,  # Number of nodes
        eps: float = 1e-3,  # Margin keeping values inside (-1, 1)
    ):
        super().__init__()
        self.d = d
        self.eps = eps

    def forward(self, hist_designs, hist_outcomes):
        B = hist_designs.shape[0]

        node_idx = torch.randint(self.d, (B,), device=hist_designs.device)
        node = F.one_hot(node_idx, num_classes=self.d).float()  # [B, d]
        value = hist_designs.new_empty(B, 1).uniform_(-1.0 + self.eps, 1.0 - self.eps)

        return torch.stack([node, node * value], dim=1)  # [B, 2, d]


class ObservationPolicy(nn.Module):
    """Observes without intervening."""

    def __init__(self, d: int):
        super().__init__()
        self.d = d

    def forward(self, hist_designs, hist_outcomes):
        B = hist_designs.shape[0]
        return hist_designs.new_zeros(B, 2, self.d)
