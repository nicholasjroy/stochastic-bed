"""Soft Actor-Critic for hybrid designs: critic, replay buffer, updates, and training loop."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils import clip_grad_norm_

from ..policies.hybrid import MeanHistoryEncoder, RandomPolicy, TanhGaussianPolicy
from ..posteriors.avici import AviciPosterior
from ..simulators.causal_discovery import CausalDiscovery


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


class SAC:
    def __init__(
        self,
        d: int,
        policy: nn.Module,
        critic1: nn.Module,
        critic2: nn.Module,
        lr_actor: float = 1e-4,
        lr_critic: float = 3e-4,
        lr_alpha: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha_d: float = 0.2,
        alpha_c: float = 0.2,
        tune_entropy: bool = False,
        target_entropy_disc: float | None = None,
        target_entropy_cont: float | None = None,
        clip_norm: float | None = None,
    ):
        self.d = d
        self.policy = policy
        self.critic1 = critic1
        self.critic2 = critic2
        self.gamma = gamma
        self.tau = tau
        self.clip_norm = clip_norm

        device = next(policy.parameters()).device

        self.target_critic1 = Critic(self.d).to(device)
        self.target_critic2 = Critic(self.d).to(device)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr_actor)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=lr_critic)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=lr_critic)

        self.tune_entropy = tune_entropy
        if self.tune_entropy:
            if target_entropy_disc is None:
                target_entropy_disc = 0.25 * math.log(self.d)
            if target_entropy_cont is None:
                target_entropy_cont = -1.0

            self.target_entropy_disc = float(target_entropy_disc)
            self.target_entropy_cont = float(target_entropy_cont)

            self.log_alpha_d = nn.Parameter(
                torch.log(torch.tensor(alpha_d, device=device).clamp_min(1e-8)), requires_grad=True
            )
            self.log_alpha_c = nn.Parameter(
                torch.log(torch.tensor(alpha_c, device=device).clamp_min(1e-8)), requires_grad=True
            )
            self.alpha_d_optimizer = torch.optim.Adam([self.log_alpha_d], lr=lr_alpha)
            self.alpha_c_optimizer = torch.optim.Adam([self.log_alpha_c], lr=lr_alpha)

            self.alpha_d = None
            self.alpha_c = None
        else:
            self.alpha_d = torch.tensor(alpha_d, device=device)
            self.alpha_c = torch.tensor(alpha_c, device=device)
            self.log_alpha_d = None
            self.log_alpha_c = None
            self.alpha_d_optimizer = None
            self.alpha_c_optimizer = None

    def _grad_norm(self, params):
        grads = [p.grad.detach().reshape(-1) for p in params if p.grad is not None]
        if not grads:
            return 0.0
        return torch.cat(grads).norm(2).item()

    def update_critics(self, batch: dict):
        hist_designs, hist_outcomes = batch["hist_designs"], batch["hist_outcomes"]
        time_mask, design = batch["time_mask"], batch["design"]
        reward, done = batch["reward"], batch["done"]
        next_hist_designs, next_hist_outcomes = (
            batch["next_hist_designs"],
            batch["next_hist_outcomes"],
        )
        next_time_mask = batch["next_time_mask"]

        with torch.no_grad():
            next_enc = self.policy.history_encoder(
                next_hist_designs, next_hist_outcomes, next_time_mask
            )
            next_logits = self.policy.node_logits(next_enc)
            next_probs_disc = F.softmax(next_logits, dim=-1)
            next_log_probs_disc = F.log_softmax(next_logits, dim=-1)

            B = reward.shape[0]
            expected_q_next = reward.new_zeros(B)
            exp_logp_cont_next = reward.new_zeros(B)

            for idx in range(self.d):
                idx_batch = torch.full((B,), idx, dtype=torch.long, device=reward.device)

                # --- Inner expectation over continuous actions ---
                next_design, logp_val_i = self.policy.sample_value(next_enc, idx_batch)

                tq1 = self.target_critic1(
                    next_hist_designs, next_hist_outcomes, next_design, next_time_mask
                )
                tq2 = self.target_critic2(
                    next_hist_designs, next_hist_outcomes, next_design, next_time_mask
                )
                tq_min = torch.min(tq1, tq2)

                expected_q_next += next_probs_disc[:, idx] * tq_min
                exp_logp_cont_next += next_probs_disc[:, idx] * logp_val_i

            exp_logp_disc_next = (next_probs_disc * next_log_probs_disc).sum(dim=-1)

            if self.tune_entropy:
                alpha_d_t = self.log_alpha_d.exp()
                alpha_c_t = self.log_alpha_c.exp()
            else:
                alpha_d_t = self.alpha_d
                alpha_c_t = self.alpha_c

            v_next = (
                expected_q_next - alpha_d_t * exp_logp_disc_next - alpha_c_t * exp_logp_cont_next
            )
            target_q = reward + (1.0 - done.float()) * self.gamma * v_next

        cq1 = self.critic1(hist_designs, hist_outcomes, design, time_mask)
        cq2 = self.critic2(hist_designs, hist_outcomes, design, time_mask)

        loss1 = F.smooth_l1_loss(cq1, target_q)
        loss2 = F.smooth_l1_loss(cq2, target_q)

        # Clip gradients
        self.critic1_optimizer.zero_grad()
        loss1.backward()
        if self.clip_norm is not None:
            clip_grad_norm_(self.critic1.parameters(), self.clip_norm)
        c1_grad_norm = self._grad_norm(self.critic1.parameters())
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad()
        loss2.backward()
        if self.clip_norm is not None:
            clip_grad_norm_(self.critic2.parameters(), self.clip_norm)
        c2_grad_norm = self._grad_norm(self.critic2.parameters())
        self.critic2_optimizer.step()

        return loss1.item(), loss2.item(), c1_grad_norm, c2_grad_norm

    def update_policy(self, batch: dict):
        hist_designs, hist_outcomes = batch["hist_designs"], batch["hist_outcomes"]
        time_mask, reward = batch["time_mask"], batch["reward"]

        B = reward.shape[0]

        enc = self.policy.history_encoder(hist_designs, hist_outcomes, time_mask)
        logits = self.policy.node_logits(enc)
        disc_probs = F.softmax(logits, dim=-1)
        log_probs_disc = F.log_softmax(logits, dim=-1)
        avg_logp_disc = reward.new_zeros(B)
        avg_logp_cont = reward.new_zeros(B)
        outer_obj = reward.new_zeros(B)

        if self.tune_entropy:
            alpha_d_t = self.log_alpha_d.exp()
            alpha_c_t = self.log_alpha_c.exp()
        else:
            alpha_d_t = self.alpha_d
            alpha_c_t = self.alpha_c

        for idx in range(self.d):
            idx_batch = torch.full((B,), idx, dtype=torch.long, device=reward.device)

            # --- Inner expectation over continuous actions ---
            design_i, logp_val_i = self.policy.sample_value(enc, idx_batch)
            q1 = self.critic1(hist_designs, hist_outcomes, design_i, time_mask)
            q2 = self.critic2(hist_designs, hist_outcomes, design_i, time_mask)
            q_min = torch.min(q1, q2)

            inner_obj = q_min - (alpha_c_t.detach() * logp_val_i)

            # --- Outer expectation over discrete actions ---
            outer_obj += disc_probs[:, idx] * (
                inner_obj - alpha_d_t.detach() * log_probs_disc[:, idx]
            )

            # --- average log probs. for entropy tuning ---
            avg_logp_disc += disc_probs[:, idx] * log_probs_disc[:, idx]
            avg_logp_cont += disc_probs[:, idx] * logp_val_i

        policy_loss = -outer_obj.mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        if self.clip_norm is not None:
            clip_grad_norm_(self.policy.parameters(), self.clip_norm)
        policy_grad_norm = self._grad_norm(self.policy.parameters())
        self.policy_optimizer.step()

        if self.tune_entropy:
            alpha_d_loss = -(
                self.log_alpha_d * (avg_logp_disc.detach() + self.target_entropy_disc)
            ).mean()
            alpha_c_loss = -(
                self.log_alpha_c * (avg_logp_cont.detach() + self.target_entropy_cont)
            ).mean()

            self.alpha_d_optimizer.zero_grad()
            alpha_d_loss.backward()
            self.alpha_d_optimizer.step()

            self.alpha_c_optimizer.zero_grad()
            alpha_c_loss.backward()
            self.alpha_c_optimizer.step()

            alpha_d_value = float(self.log_alpha_d.exp().item())
            alpha_c_value = float(self.log_alpha_c.exp().item())
        else:
            alpha_d_value = float(self.alpha_d.item())
            alpha_c_value = float(self.alpha_c.item())

        avg_logp_disc = float(avg_logp_disc.mean().item())
        avg_logp_cont = float(avg_logp_cont.mean().item())
        return (
            policy_loss.item(),
            avg_logp_disc,
            avg_logp_cont,
            alpha_d_value,
            alpha_c_value,
            policy_grad_norm,
        )

    def update_target_networks(self) -> None:
        with torch.no_grad():
            for tp, p in zip(self.target_critic1.parameters(), self.critic1.parameters()):
                tp.copy_(self.tau * p + (1 - self.tau) * tp)
            for tp, p in zip(self.target_critic2.parameters(), self.critic2.parameters()):
                tp.copy_(self.tau * p + (1 - self.tau) * tp)

    def train_step(self, batch: dict):
        c1, c2, c1_gn, c2_gn = self.update_critics(batch)
        pl, avg_logp_disc, avg_logp_cont, alpha_d_val, alpha_c_val, pol_gn = self.update_policy(
            batch
        )
        self.update_target_networks()

        return {
            "critic1_loss": c1,
            "critic2_loss": c2,
            "policy_loss": pl,
            "avg_log_prob_disc": avg_logp_disc,
            "avg_log_prob_cont": avg_logp_cont,
            "alpha_d": alpha_d_val,
            "alpha_c": alpha_c_val,
            "critic1_gn": c1_gn,
            "critic2_gn": c2_gn,
            "policy_gn": pol_gn,
        }


class DeltaReward:
    """Per-step reward: change in the posterior's score of the truth since the previous call."""

    def __init__(self, posterior):
        self.posterior = posterior
        self.prev_g = None

    def reset(self):
        self.prev_g = None

    def __call__(
        self,
        A_true: Tensor,  # [d, d]
        hist_nodes: Tensor,  # [t, d]
        hist_out: Tensor,  # [t, d]
    ):
        g_t = self.posterior.score(A_true, hist_nodes, hist_out)

        # Telescoping
        if self.prev_g is None:
            self.prev_g = g_t
            return 0.0
        r_t = g_t - self.prev_g
        self.prev_g = g_t
        return r_t


def train(
    simulator: CausalDiscovery,
    avici_model,
    *,
    batch_size: int = 128,
    num_episodes: int = 5000,
    print_every: int = 50,
    device: torch.device = torch.device("cpu"),
    tune_entropy: bool = True,
    target_entropy_disc: float = 0.5 * math.log(5),
    target_entropy_cont: float = -1.0,
    alpha_d: float = 0.5,
    alpha_c: float = 0.5,
    updates_per_step: int = 1,
    warmup_episodes: int = 500,
):
    d, T, num_obs = simulator.d, simulator.T, simulator.num_obs

    policy = TanhGaussianPolicy(d=d).to(device)
    rand_policy = RandomPolicy(d=d)
    critic1 = Critic(d=d).to(device)
    critic2 = Critic(d=d).to(device)
    replay_buffer = ReplayBuffer(d=d, max_len=num_obs + T, cap=T * num_episodes, device=device)

    sac = SAC(
        d=d,
        policy=policy,
        critic1=critic1,
        critic2=critic2,
        lr_actor=1e-4,
        lr_critic=3e-4,
        lr_alpha=2e-4,
        gamma=1.0,
        tau=0.005,
        alpha_d=alpha_d,
        alpha_c=alpha_c,
        tune_entropy=tune_entropy,
        target_entropy_disc=target_entropy_disc,
        target_entropy_cont=target_entropy_cont,
        clip_norm=5.0,
    )
    stat_names = [
        "critic1_loss",
        "critic2_loss",
        "policy_loss",
        "critic1_gn",
        "critic2_gn",
        "policy_gn",
        "avg_log_prob_disc",
        "avg_log_prob_cont",
    ]
    training_stats = {
        name: [] for name in [*stat_names, "episode_reward", "final_alpha_d", "final_alpha_c"]
    }

    print(
        "Episode   Train Reward   Policy Loss   Critic1 Loss   Critic2 Loss   "
        "LogP_disc   LogP_cont    Alpha_d   Alpha_c   Policy GN   Critic1 GN   Critic2 GN"
    )
    print("-" * 150)

    reward_fn = DeltaReward(AviciPosterior(avici_model))

    for episode in range(1, num_episodes + 1):
        # One graph per episode, since the reward scores a single graph
        theta = simulator.prior().sample((1,)).to(device)
        history = simulator.initial_history(theta)
        designs, outcomes = history.designs, history.outcomes

        # Prime the reward with the observational samples
        reward_fn.reset()
        reward_fn(theta.adjacency[0], designs[0, :, 0], outcomes[0])

        episode_stats = {name: [] for name in stat_names}
        episode_reward = 0.0

        for t in range(T):
            with torch.no_grad():
                acting_policy = rand_policy if episode < warmup_episodes else policy
                xi_t = acting_policy(designs, outcomes)  # [1, 2, d]
                y_t = simulator.step(theta, xi_t)  # [1, d]

            next_designs = torch.cat([designs, xi_t.unsqueeze(1)], dim=1)
            next_outcomes = torch.cat([outcomes, y_t.unsqueeze(1)], dim=1)

            r_t = reward_fn(theta.adjacency[0], next_designs[0, :, 0], next_outcomes[0])
            episode_reward += r_t

            replay_buffer.add_transition(
                designs[0], outcomes[0], xi_t[0], r_t, next_designs[0], next_outcomes[0], t == T - 1
            )
            designs, outcomes = next_designs, next_outcomes

            # Updates (skip until burn-in complete)
            if (episode >= warmup_episodes) and (replay_buffer.size >= batch_size):
                for _ in range(updates_per_step):
                    stats = sac.train_step(replay_buffer.sample(batch_size))
                    for name in stat_names:
                        episode_stats[name].append(stats[name])

        training_stats["episode_reward"].append(episode_reward)
        for name, values in episode_stats.items():
            training_stats[name].append(sum(values) / max(1, len(values)))

        if sac.tune_entropy:
            training_stats["final_alpha_d"].append(float(sac.log_alpha_d.exp().item()))
            training_stats["final_alpha_c"].append(float(sac.log_alpha_c.exp().item()))
        else:
            training_stats["final_alpha_d"].append(float(sac.alpha_d.item()))
            training_stats["final_alpha_c"].append(float(sac.alpha_c.item()))

        if episode % print_every == 0 or episode == 1:
            print(
                f"{episode:7d}  {training_stats['episode_reward'][-1]:12.4f}  "
                f"{training_stats['policy_loss'][-1]:11.4f}  {training_stats['critic1_loss'][-1]:12.4f}  "
                f"{training_stats['critic2_loss'][-1]:12.4f}      {training_stats['avg_log_prob_disc'][-1]:9.4f}   "
                f"{training_stats['avg_log_prob_cont'][-1]:9.4f}    "
                f"{training_stats['final_alpha_d'][-1]:7.4f}   {training_stats['final_alpha_c'][-1]:7.4f}  "
                f"{training_stats['policy_gn'][-1]:9.4f}  {training_stats['critic1_gn'][-1]:11.4f} "
                f"{training_stats['critic2_gn'][-1]:11.4f}"
            )

    return training_stats, sac, replay_buffer, policy
