"""Soft Actor-Critic updates for designs with a discrete node and a continuous value."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from .critic import Critic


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
