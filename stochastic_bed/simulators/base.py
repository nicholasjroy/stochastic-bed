"""Base class shared by location finding and causal discovery simulators."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Distribution


@dataclass(frozen=True)
class Trajectory:
    """Designs and outcomes for a batch of rollouts."""

    designs: Tensor  # [B, t, *design_shape]
    outcomes: Tensor  # [B, t, *outcome_shape]


class Simulator(nn.Module, ABC):
    """Base class for simulators."""

    T: int  # Number of experiments in a rollout

    @abstractmethod
    def prior(self) -> Any:
        """Parameter prior p(theta)."""

    @abstractmethod
    def likelihood(self, theta: Any, design: Tensor) -> Distribution:
        """Outcome likelihood p(y | theta, design)."""

    def step(self, theta: Any, design: Tensor) -> Tensor:
        """Sample a batch of outcomes given parameters and designs."""
        return self.likelihood(theta, design).rsample()

    @abstractmethod
    def initial_history(self, theta: Any) -> Trajectory:
        """History before the first experiment."""

    def rollout(
        self, theta: Any, policy: nn.Module, history: Trajectory | None = None
    ) -> Trajectory:
        """Simulate a trajectory under a policy."""
        if history is None:
            history = self.initial_history(theta)
        designs, outcomes = history.designs, history.outcomes

        for _ in range(self.T):
            xi_t = policy(designs, outcomes)  # [B, *design_shape]
            y_t = self.step(theta, xi_t)  # [B, *outcome_shape]

            designs = torch.cat([designs, xi_t.unsqueeze(1)], dim=1)
            outcomes = torch.cat([outcomes, y_t.unsqueeze(1)], dim=1)

        return Trajectory(designs=designs, outcomes=outcomes)
