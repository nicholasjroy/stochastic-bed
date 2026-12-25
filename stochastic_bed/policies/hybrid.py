"""Hybrid policies for causal discovery: pick an intervention node, then its value."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Normal, TransformedDistribution, Categorical
from torch.distributions.transforms import TanhTransform


class HistoryEncoder(nn.Module):
    def __init__(self, d: int, hidden_dim: int = 256, output_dim: int = 64, device=torch.device('cpu')):
        super().__init__()
        self.d = d
        self.output_dim = output_dim
        self.device = device
        self.enc_fc1 = nn.Linear(3*d, hidden_dim).to(device)
        self.enc_fc2 = nn.Linear(hidden_dim, output_dim).to(device)
        self.layer_norm = nn.LayerNorm(hidden_dim).to(device)

    def forward(self,
                hist_node: Tensor,               # [*B, t, d]
                hist_val: Tensor,                # [*B, t, d]
                hist_out: Tensor,                # [*B, t, d]
                time_mask: Tensor | None = None  # [*B, t]
                ):
        *batch_shape, t, _ = hist_node.shape

        if t == 0:
            return torch.zeros(*batch_shape, self.output_dim, device=self.device)

        x = torch.cat([hist_node, hist_val, hist_out], dim=-1)       # [*B, t, 3*d]
        h = self.enc_fc1(x)                                          # [*B, t, hidden_dim]
        h = self.layer_norm(h)
        h = F.relu(h)
        out = self.enc_fc2(h)                                        # [*B, t, output_dim]

        if time_mask is None:
            enc = out.mean(dim=-2)                              
        else:
            tm = time_mask.float().unsqueeze(-1)                     # [*B, t, 1]
            enc = (out * tm).sum(dim=-2) / tm.sum(dim=-2).clamp_min(1.0)

        return enc


class TanhGaussianPolicy(nn.Module):
    def __init__(
        self,
        d: int,
        enc_hidden_dim: int = 256,
        enc_output_dim: int = 64,
        hidden_dim: int = 256,
        min_std: float = 0.01,
        max_std: float = 3.0,
        init_mean: float = 0.0,
        init_std: float = 1.0,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.d = d
        self.device = device
        self.history_encoder = HistoryEncoder(d, enc_hidden_dim, enc_output_dim, device)

        self.min_log_std = math.log(min_std)
        self.max_log_std = math.log(max_std)

        # Discrete head
        self.disc_fc1 = nn.Linear(enc_output_dim, hidden_dim)
        self.disc_fc_mid = nn.Linear(hidden_dim, hidden_dim)
        self.disc_fc2 = nn.Linear(hidden_dim, d)
        self.disc_ln1 = nn.LayerNorm(hidden_dim)

        # Continuous heads (conditioned on one-hot intervention node)
        self.mean_fc1 = nn.Linear(enc_output_dim + d, hidden_dim)
        self.mean_fc_mid = nn.Linear(hidden_dim, hidden_dim)
        self.mean_fc2 = nn.Linear(hidden_dim, 1)
        self.mean_ln1 = nn.LayerNorm(hidden_dim)

        self.log_std_fc1 = nn.Linear(enc_output_dim + d, hidden_dim)
        self.log_std_fc_mid = nn.Linear(hidden_dim, hidden_dim)
        self.log_std_fc2 = nn.Linear(hidden_dim, 1)
        self.log_std_ln1 = nn.LayerNorm(hidden_dim)

        # Initialization
        for layer in [self.disc_fc1, self.disc_fc_mid, self.mean_fc1, self.mean_fc_mid, self.log_std_fc1, self.log_std_fc_mid]:
            nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain("relu"))
            nn.init.zeros_(layer.bias)

        for layer in [self.disc_fc2, self.mean_fc2, self.log_std_fc2]:
            nn.init.xavier_uniform_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)

        self.mean_fc2.bias.data.add_(init_mean)
        self.log_std_fc2.bias.data.add_(math.log(max(init_std, 1e-8)))

        # Transformations
        self._tanh = TanhTransform(cache_size=1)
        self.to(device)

    def _encode(self, hist_node: Tensor, hist_val: Tensor, hist_out: Tensor, time_mask: Tensor | None):
        return self.history_encoder(hist_node, hist_val, hist_out, time_mask)    # [*B, enc_output_dim]

    def _disc_logits(self, enc: Tensor):
        h = self.disc_ln1(self.disc_fc1(enc))
        h = F.relu(h)
        h = self.disc_fc_mid(h)
        h = F.relu(h)
        return self.disc_fc2(h)    # [*B, d]

    def _value_params(self, enc: Tensor, one_hot: Tensor):
        z = torch.cat([enc, one_hot], dim=-1)           # [*B, enc_output_dim+d]

        hm = self.mean_ln1(self.mean_fc1(z))
        hm = F.relu(hm)
        hm = self.mean_fc_mid(hm)
        hm = F.relu(hm)
        mean = self.mean_fc2(hm).squeeze(-1)            # [*B]

        hs = self.log_std_ln1(self.log_std_fc1(z))
        hs = F.relu(hs)
        hs = self.log_std_fc_mid(hs)
        hs = F.relu(hs) 
        log_std = self.log_std_fc2(hs).squeeze(-1)      # [*B]
        log_std = torch.clamp(log_std, self.min_log_std, self.max_log_std)
        std = torch.exp(log_std)                        # [*B]
        return mean, std

    def _sample_cont(self, enc: Tensor, node_idx: Tensor):
        interv_node = F.one_hot(node_idx.long(), num_classes=self.d).float()    # [*B, d]
        mean, std = self._value_params(enc, interv_node)
        base = Normal(mean, std)
        cont_dist = TransformedDistribution(base, [self._tanh])
        val = cont_dist.rsample()
        interv_val = interv_node * val.unsqueeze(-1)     # [*B, d]
        logp_val = cont_dist.log_prob(val)
        return interv_node, interv_val, logp_val

    def sample_action(self, hist_node: Tensor, hist_val: Tensor, hist_out: Tensor, time_mask: Tensor | None = None):
        enc = self._encode(hist_node, hist_val, hist_out, time_mask)
        logits = self._disc_logits(enc)
        disc_dist = Categorical(logits=logits)
        idx = disc_dist.sample()                         # [*B]
        logp_idx = disc_dist.log_prob(idx)               # [*B]
        interv_node, interv_val, logp_val = self._sample_cont(enc, idx)
        info = {"logits": logits, "enc": enc, "idx": idx}
        return interv_node, interv_val, logp_idx, logp_val, info
    
    @torch.no_grad()
    def mean_action(self, hist_node: Tensor, hist_val: Tensor, hist_out: Tensor, time_mask: Tensor | None = None):
        enc = self._encode(hist_node, hist_val, hist_out, time_mask)      # [*B, enc_output_dim]
        logits = self._disc_logits(enc)                                   # [*B, d]
        idx = torch.argmax(logits, dim=-1)                                # [*B]
        interv_node = F.one_hot(idx.long(), num_classes=self.d).float()   # [*B, d]

        mean, _ = self._value_params(enc, interv_node)                    # [*B]
        val = self._tanh(mean)                                            
        interv_val = interv_node * val.unsqueeze(-1)                      # [*B, d]

        info = {"logits": logits, "enc": enc, "idx": idx}
        return interv_node, interv_val, None, None, info


class RandomPolicy(nn.Module):
    def __init__(self, d: int, eps: float = 1e-3,  device: torch.device = torch.device('cpu')):
        super().__init__()
        self.d = d
        self.eps = float(eps)
        self.device = device

    def forward(self):
        idx = torch.randint(self.d, (1,), device=self.device).squeeze(0)
        val = torch.empty((), device=self.device).uniform_(-1.0 + self.eps, 1.0 - self.eps)
        interv_node = torch.zeros(self.d, device=self.device)
        interv_node[idx] = 1.0
        interv_val = interv_node * val

        return interv_node, interv_val


class ObservationPolicy(nn.Module):
    def __init__(self, d: int, device: torch.device = torch.device('cpu')):
        super().__init__()
        self.d = d
        self.device = device

    def forward(self):
        interv_node = torch.zeros(self.d, device=self.device)
        interv_val  = torch.zeros(self.d, device=self.device)
        return interv_node, interv_val
