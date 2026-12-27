import torch
from torch import Tensor


class ReplayBuffer:
    """Stores transitions, with histories zero-padded to a fixed length and masked."""

    def __init__(
        self,
        d: int,  # Number of nodes
        max_len: int,  # Longest history
        cap: int,  # Number of transitions kept
        device=torch.device("cpu"),
    ):
        self.cap = cap
        self.device = device

        self.hist_designs = torch.zeros(cap, max_len, 2, d, device=device)
        self.hist_outcomes = torch.zeros(cap, max_len, d, device=device)
        self.time_mask = torch.zeros(cap, max_len, device=device)
        self.design = torch.zeros(cap, 2, d, device=device)
        self.reward = torch.zeros(cap, device=device)
        self.done = torch.zeros(cap, device=device)
        self.next_hist_designs = torch.zeros(cap, max_len, 2, d, device=device)
        self.next_hist_outcomes = torch.zeros(cap, max_len, d, device=device)
        self.next_time_mask = torch.zeros(cap, max_len, device=device)

        self.idx = 0
        self.size = 0

    @torch.no_grad()
    def add_transition(
        self,
        hist_designs: Tensor,  # [t, 2, d]
        hist_outcomes: Tensor,  # [t, d]
        design: Tensor,  # [2, d]
        reward: float | Tensor,
        next_hist_designs: Tensor,  # [t + 1, 2, d]
        next_hist_outcomes: Tensor,  # [t + 1, d]
        done: bool | Tensor,
    ):
        i, t = self.idx, hist_designs.shape[0]

        self.hist_designs[i].zero_()
        self.hist_outcomes[i].zero_()
        self.time_mask[i].zero_()
        self.hist_designs[i, :t] = hist_designs
        self.hist_outcomes[i, :t] = hist_outcomes
        self.time_mask[i, :t] = 1.0

        self.design[i] = design
        self.reward[i] = torch.as_tensor(reward, device=self.device)
        self.done[i] = torch.as_tensor(done, device=self.device)

        self.next_hist_designs[i].zero_()
        self.next_hist_outcomes[i].zero_()
        self.next_time_mask[i].zero_()
        self.next_hist_designs[i, : t + 1] = next_hist_designs
        self.next_hist_outcomes[i, : t + 1] = next_hist_outcomes
        self.next_time_mask[i, : t + 1] = 1.0

        self.idx = (self.idx + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int):
        """Sample a uniform random minibatch of transitions."""
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)

        return {
            "hist_designs": self.hist_designs[idx],
            "hist_outcomes": self.hist_outcomes[idx],
            "time_mask": self.time_mask[idx],
            "design": self.design[idx],
            "reward": self.reward[idx],
            "done": self.done[idx],
            "next_hist_designs": self.next_hist_designs[idx],
            "next_hist_outcomes": self.next_hist_outcomes[idx],
            "next_time_mask": self.next_time_mask[idx],
        }
