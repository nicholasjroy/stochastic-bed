"""Location-finding simulator: sensors observe signals with log-Gaussian noise."""

import torch
import torch.distributions as dist
from torch import Tensor

from .base import Simulator, Trajectory


class LocationFinding(Simulator):
    def __init__(
        self,
        p: int = 2,  # Number of coordinate dimensions
        K: int = 1,  # Number of sources
        D: int = 1,  # Number of sensors each time period
        T: int = 7,  # Number of time periods
        prior_mean: float | Tensor = 0.0,  # Gaussian prior mean, scalar or [K*p]
        prior_std: float = 1.0,  # Gaussian prior standard deviation (isotropic)
        a: float = 1.0,  # Source signal weight
        b: float = 0.1,  # Background signal weight
        m: float = 0.001,  # Minimum squared distance to a source
        noise_std: float = 0.5,  # Observation noise standard deviation
    ) -> None:
        super().__init__()

        self.p = p
        self.K = K
        self.D = D
        self.T = T

        mean = torch.as_tensor(prior_mean, dtype=torch.get_default_dtype())
        self.register_buffer("prior_mean", mean.expand(self.K * self.p).clone())
        self.prior_std = prior_std

        self.a = a
        self.b = b
        self.m = m
        self.noise_std = noise_std

    def prior(self):
        base = dist.Normal(self.prior_mean, self.prior_std)
        return dist.Independent(base, 1)  # event shape: [K*p]

    def likelihood(self, theta: Tensor, designs: Tensor):
        theta = theta.unflatten(-1, (self.K, self.p))  # [B, K, p]

        diffs = designs.unsqueeze(-2) - theta.unsqueeze(-3)  # [B, D, K, p]
        sq_distances = diffs.pow(2).sum(-1)  # [B, D, K]

        signals = self.a / (self.m + sq_distances)
        total_signal = signals.sum(dim=-1) + self.b  # [B, D]
        loc = torch.log(total_signal)

        return dist.Independent(dist.Normal(loc, self.noise_std), 1)

    def initial_history(self, theta: Tensor) -> Trajectory:
        """Empty history before the first experiment."""
        B = theta.shape[0]

        hist_designs = theta.new_zeros(B, 0, self.D, self.p)
        hist_outcomes = theta.new_zeros(B, 0, self.D)

        return Trajectory(designs=hist_designs, outcomes=hist_outcomes)
