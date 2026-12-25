"""Causal-discovery simulator: random DAG prior and linear-Gaussian SCM with interventions."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import Distribution, Gamma, Normal

from .base import Simulator, Trajectory


@dataclass(frozen=True)
class LinearGaussianSCM:
    """Batch of linear-Gaussian SCMs."""

    adjacency: Tensor  # [B, d, d], [j, k] is 1 iff there is an edge j -> k
    weights: Tensor  # [B, d, d], [j, k] is the weight of edge j -> k
    bias: Tensor  # [B, d], constant added to each node
    noise_std: Tensor  # [B, d], standard deviation of noise added to each node

    def to(self, device):
        return LinearGaussianSCM(
            adjacency=self.adjacency.to(device),
            weights=self.weights.to(device),
            bias=self.bias.to(device),
            noise_std=self.noise_std.to(device),
        )


class SCMPrior:
    """Prior over random linear-Gaussian SCMs."""

    def __init__(self, d: int, p: float, weight_scale: float, noise_std: float | None) -> None:
        self.d = d
        self.p = p
        self.weight_scale = weight_scale
        self.noise_std = noise_std

    def sample(self, sample_shape) -> LinearGaussianSCM:
        """Sample Erdős–Rényi DAGs with Gaussian edge weights and inverse-gamma noise.

        Nodes are placed in a random order. Each node always has an edge to the next node, and
        an edge to each later node with probability p.
        """
        d = self.d

        # Random node ordering
        order = torch.rand(*sample_shape, d).argsort(dim=-1)  # [B, d]

        # Forward edges, each with probability p
        mask = torch.rand(*sample_shape, d, d) < self.p  # [B, d, d]
        mask = torch.triu(mask, diagonal=1)

        # Chain consecutive nodes to keep the graph connected
        idx = torch.arange(d - 1)
        mask[..., idx, idx + 1] = True

        # Relabel from positions to nodes
        inv = order.argsort(dim=-1)
        adjacency = mask.gather(-2, inv.unsqueeze(-1).expand_as(mask))
        adjacency = adjacency.gather(-1, inv.unsqueeze(-2).expand_as(mask))

        # Scale weights so variance does not grow with the number of parents
        in_degree = adjacency.sum(dim=-2, keepdim=True).clamp_min(1.0)  # [B, 1, d]
        weight_std = (self.weight_scale / torch.sqrt(in_degree)).expand_as(adjacency)
        weights = torch.normal(mean=0.0, std=weight_std) * adjacency

        bias = torch.zeros(*sample_shape, d)

        if self.noise_std is None:
            noise_std = 1.0 / Gamma(10.0, 1.0).sample((*sample_shape, d))
        else:
            noise_std = torch.full((*sample_shape, d), self.noise_std)

        return LinearGaussianSCM(adjacency, weights, bias, noise_std)


class InterventionalDistribution(Distribution):
    """Distribution of an SCM's nodes under an intervention."""

    arg_constraints = {}
    has_rsample = True

    def __init__(self, theta: LinearGaussianSCM, design: Tensor) -> None:
        self.theta = theta
        self.mask = design[:, 0].bool()  # [B, d], intervened nodes
        self.value = design[:, 1]  # [B, d], intervention values

        super().__init__(theta.bias.shape[:-1], theta.bias.shape[-1:], validate_args=False)

    def _mean(self, x: Tensor) -> Tensor:
        return self.theta.bias + torch.einsum("...j,...jk->...k", x, self.theta.weights)

    def rsample(self, sample_shape=torch.Size()) -> Tensor:
        eps = Normal(0.0, self.theta.noise_std).rsample(sample_shape)  # [*sample_shape, B, d]
        x = torch.zeros_like(eps)

        # Each pass sets the nodes whose parents are already set
        for _ in range(x.shape[-1]):
            x = torch.where(self.mask, self.value, self._mean(x) + eps)

        return x

    def log_prob(self, x: Tensor) -> Tensor:
        log_prob = Normal(self._mean(x), self.theta.noise_std).log_prob(x)
        return (log_prob * ~self.mask).sum(dim=-1)


class CausalDiscovery(Simulator):
    def __init__(
        self,
        d: int = 5,  # Number of nodes
        p: float = 0.583,  # Edge probability
        T: int = 8,  # Number of interventions
        num_obs: int = 20,  # Number of initial observational samples
        weight_scale: float = 1.0,  # Edge weight scale
        noise_std: float | None = None,  # Noise standard deviation, sampled per node if None
    ) -> None:
        super().__init__()

        self.d = d
        self.p = p
        self.T = T
        self.num_obs = num_obs
        self.weight_scale = weight_scale
        self.noise_std = noise_std

    def prior(self):
        return SCMPrior(self.d, self.p, self.weight_scale, self.noise_std)

    def likelihood(self, theta: LinearGaussianSCM, design: Tensor):
        return InterventionalDistribution(theta, design)

    def initial_history(self, theta: LinearGaussianSCM) -> Trajectory:
        """Observational samples before the first experiment."""
        B = theta.bias.shape[0]

        hist_designs = theta.bias.new_zeros(B, self.num_obs, 2, self.d)
        observational = self.likelihood(theta, theta.bias.new_zeros(B, 2, self.d))
        hist_outcomes = observational.rsample((self.num_obs,)).transpose(0, 1)  # [B, num_obs, d]

        return Trajectory(designs=hist_designs, outcomes=hist_outcomes)
