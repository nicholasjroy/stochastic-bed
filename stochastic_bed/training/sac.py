"""Soft Actor-Critic for hybrid designs: critic, replay buffer, updates, and training loop."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils import clip_grad_norm_

from ..policies.hybrid import HistoryEncoder, RandomPolicy, TanhGaussianPolicy
from ..posteriors.avici import AviciPosterior
from ..simulators.causal_discovery import LinearGaussianSCM, prior


class Critic(nn.Module):
    def __init__(self, 
                 d: int, 
                 enc_hidden_dim: int = 256, 
                 enc_output_dim: int = 64, 
                 hidden_dim: int = 256,
                 device=torch.device('cpu')):
        super().__init__()
        self.d = d
        self.device = device
        self.history_encoder = HistoryEncoder(d, enc_hidden_dim, enc_output_dim, device)

        self.q_fc1 = nn.Linear(enc_output_dim + 2*d, hidden_dim).to(device)
        self.q_fc2 = nn.Linear(hidden_dim, hidden_dim).to(device)
        self.q_fc3 = nn.Linear(hidden_dim, 1).to(device)
        self.layer_norm1 = nn.LayerNorm(hidden_dim).to(device)

        # Initialization
        nn.init.xavier_uniform_(self.q_fc1.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.zeros_(self.q_fc1.bias)
        nn.init.xavier_uniform_(self.q_fc2.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.zeros_(self.q_fc2.bias)
        nn.init.xavier_uniform_(self.q_fc3.weight, gain=1.0)
        nn.init.zeros_(self.q_fc3.bias)

        self.to(device)

    def forward(self,
                hist_node: Tensor,        # [*B, t, d]
                hist_val: Tensor,         # [*B, t, d]
                hist_out: Tensor,         # [*B, t, d]
                interv_node: Tensor,      # [*B, d]
                interv_val: Tensor,       # [*B, d] 
                time_mask: Tensor | None = None):
        
        enc = self.history_encoder(hist_node, hist_val, hist_out, time_mask)
        x = torch.cat([enc, interv_node, interv_val], dim=-1)      # [*B, enc_output_dim + 2*d]

        h1 = self.q_fc1(x)
        h1 = self.layer_norm1(h1)
        h1 = F.relu(h1)

        h2 = self.q_fc2(h1)
        h2 = F.relu(h2)

        out = self.q_fc3(h2)         # [*B, 1]
        return out.squeeze(-1)       # [*B]


class ReplayBuffer:
    """
    Stores transitions:
      - hist_node, hist_val, hist_out: [T, d]                    (0-padded; first t rows valid)
      - time_mask: [T]                                           (0-padded; first t rows valid)
      - interv_node, interv_val: [d]
      - reward: scalar
      - next_hist_node, next_hist_val, next_hist_out: [T, d]     (0-padded; first t+1 rows valid)
      - next_time_mask: [T]
      - done: scalar bool (=True at last step of trajectory)
    """
    def __init__(self, d: int, T: int, num_obs: int, cap: int, device=torch.device('cpu')):
        self.d = d
        self.T = T
        self.max_len = num_obs + T
        self.cap = cap
        self.device = device

        # Pre-allocate storage on GPU
        self.hist_node      = torch.zeros(cap, num_obs + T, d, device=device)
        self.hist_val       = torch.zeros(cap, num_obs + T, d, device=device)
        self.hist_out       = torch.zeros(cap, num_obs + T, d, device=device)
        self.time_mask      = torch.zeros(cap, num_obs + T, device=device)
        self.interv_node    = torch.zeros(cap, d, device=device, dtype=torch.bool)
        self.interv_val     = torch.zeros(cap, d, device=device)
        self.reward         = torch.zeros(cap, device=device)
        self.done           = torch.zeros(cap, device=device)
        self.next_hist_node = torch.zeros(cap, num_obs + T, d, device=device)
        self.next_hist_val  = torch.zeros(cap, num_obs + T, d, device=device)
        self.next_hist_out  = torch.zeros(cap, num_obs + T, d, device=device)
        self.next_time_mask = torch.zeros(cap, num_obs + T, device=device)

        self.idx = 0
        self.size = 0
    def _advance(self):
        self.idx = (self.idx + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    @torch.no_grad()
    def add_transition(self,
                       hist_node: Tensor,          # [t, d]
                       hist_val: Tensor,           # [t, d]
                       hist_out: Tensor,           # [t, d]
                       interv_node: Tensor,        # [d]
                       interv_val: Tensor,         # [d]
                       reward: float | Tensor,   
                       next_hist_node: Tensor,     # [t+1, d]
                       next_hist_val: Tensor,      # [t+1, d]
                       next_hist_out: Tensor,      # [t+1, d]
                       done: bool | Tensor):
        t = hist_node.shape[-2]
        i = self.idx

        # Move to device
        hist_node = hist_node.to(self.device)
        hist_val = hist_val.to(self.device)
        hist_out = hist_out.to(self.device)
        interv_node = interv_node.to(self.device)
        interv_val = interv_val.to(self.device)
        next_hist_node = next_hist_node.to(self.device)
        next_hist_val = next_hist_val.to(self.device)
        next_hist_out = next_hist_out.to(self.device)

        # Current history
        self.hist_node[i].zero_()
        self.hist_val[i].zero_()
        self.hist_out[i].zero_()
        if t > 0:
            self.hist_node[i, :t] = hist_node
            self.hist_val[i, :t]  = hist_val
            self.hist_out[i, :t]   = hist_out
        self.time_mask[i].zero_()
        if t > 0:
            self.time_mask[i, :t] = 1.0

        # Action
        self.interv_node[i] = interv_node
        self.interv_val[i]  = interv_val

        # Reward / done
        self.reward[i] = torch.as_tensor(reward, device=self.device)
        self.done[i] = torch.as_tensor(done, device=self.device)

        # Next history
        self.next_hist_node[i].zero_()
        self.next_hist_val[i].zero_()
        self.next_hist_out[i].zero_()
        self.next_hist_node[i, :t+1] = next_hist_node
        self.next_hist_val[i, :t+1] = next_hist_val
        self.next_hist_out[i, :t+1] = next_hist_out
        self.next_time_mask[i].zero_()
        self.next_time_mask[i, :t+1] = 1.0

        self._advance()

    def sample(self, batch_shape: tuple = ()):
        """Sample uniform random minibatch of transitions."""
        idx = torch.randint(0, self.size, batch_shape, device=self.device)

        batch = {
            "hist_node":     self.hist_node[idx],
            "hist_val":      self.hist_val[idx],
            "hist_out":       self.hist_out[idx],
            "time_mask":      self.time_mask[idx],
            "interv_node":   self.interv_node[idx],
            "interv_val":    self.interv_val[idx],
            "reward":         self.reward[idx],
            "done":           self.done[idx],
            "next_hist_node": self.next_hist_node[idx],
            "next_hist_val":  self.next_hist_val[idx],
            "next_hist_out":   self.next_hist_out[idx],
            "next_time_mask":  self.next_time_mask[idx],
        }
        return batch


class SAC:
    def __init__(self, 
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
                 device=torch.device('cpu')):
        
        self.d = d
        self.policy = policy
        self.critic1 = critic1
        self.critic2 = critic2
        self.gamma = gamma
        self.tau = tau
        self.clip_norm = clip_norm
        self.device = device

        self.target_critic1 = Critic(self.d, device=device)
        self.target_critic2 = Critic(self.d, device=device)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr_actor)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=lr_critic)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=lr_critic)

        self.tune_entropy = tune_entropy
        if self.tune_entropy:
            if target_entropy_disc is None:
                target_entropy_disc = 0.25*math.log(self.d)
            if target_entropy_cont is None:
                target_entropy_cont = -1.0

            self.target_entropy_disc = float(target_entropy_disc)
            self.target_entropy_cont = float(target_entropy_cont)

            self.log_alpha_d = nn.Parameter(torch.log(torch.tensor(alpha_d, device=device).clamp_min(1e-8)), requires_grad=True)
            self.log_alpha_c = nn.Parameter(torch.log(torch.tensor(alpha_c, device=device).clamp_min(1e-8)), requires_grad=True)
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
        hist_node, hist_val = batch["hist_node"], batch["hist_val"]
        hist_out, time_mask = batch["hist_out"], batch["time_mask"]
        interv_node, interv_val = batch["interv_node"], batch["interv_val"]
        reward, done = batch["reward"], batch["done"]
        next_hist_node, next_hist_val = batch["next_hist_node"], batch["next_hist_val"]
        next_hist_out, next_time_mask = batch["next_hist_out"], batch["next_time_mask"]

        with torch.no_grad():
            next_enc = self.policy._encode(next_hist_node, 
                                           next_hist_val, 
                                           next_hist_out, 
                                           next_time_mask)
            next_logits = self.policy._disc_logits(next_enc)
            next_probs_disc = F.softmax(next_logits, dim=-1)
            next_log_probs_disc = F.log_softmax(next_logits, dim=-1)

            B = hist_node.size(0)   
            expected_q_next = torch.zeros(B, device=self.device)
            exp_logp_cont_next = torch.zeros(B, device=self.device)

            for idx in range(self.d):
                idx_batch = torch.full((B,), idx, dtype=torch.long, device=self.device)

                # --- Inner expectation over continuous actions ---
                next_interv_node, next_interv_val, logp_val_i = self.policy._sample_cont(next_enc, idx_batch)

                tq1 = self.target_critic1(next_hist_node, next_hist_val, next_hist_out,
                                          next_interv_node, next_interv_val, next_time_mask)
                tq2 = self.target_critic2(next_hist_node, next_hist_val, next_hist_out,
                                          next_interv_node, next_interv_val, next_time_mask)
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

            v_next = expected_q_next - alpha_d_t * exp_logp_disc_next - alpha_c_t * exp_logp_cont_next
            target_q = reward + (1.0 - done.float()) * self.gamma * v_next

        cq1 = self.critic1(hist_node, hist_val, hist_out, interv_node, interv_val, time_mask)
        cq2 = self.critic2(hist_node, hist_val, hist_out, interv_node, interv_val, time_mask)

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
        hist_node, hist_val = batch["hist_node"], batch["hist_val"]
        hist_out, time_mask = batch["hist_out"], batch["time_mask"]

        B = hist_node.shape[0]
        
        enc = self.policy._encode(hist_node, hist_val, hist_out, time_mask)
        logits = self.policy._disc_logits(enc)
        disc_probs = F.softmax(logits, dim=-1)
        log_probs_disc = F.log_softmax(logits, dim=-1)
        avg_logp_disc = torch.zeros(B, device=self.device)
        avg_logp_cont = torch.zeros(B, device=self.device)
        outer_obj = torch.zeros(B, device=self.device)

        if self.tune_entropy:
            alpha_d_t = self.log_alpha_d.exp()
            alpha_c_t = self.log_alpha_c.exp()
        else:
            alpha_d_t = self.alpha_d
            alpha_c_t = self.alpha_c

        for idx in range(self.d):
            idx_batch = torch.full((B,), idx, dtype=torch.long, device=self.device)

            # --- Inner expectation over continuous actions ---
            interv_node_i, interv_val_i, logp_val_i = self.policy._sample_cont(enc, idx_batch)
            q1 = self.critic1(hist_node, hist_val, hist_out, interv_node_i, interv_val_i, time_mask)
            q2 = self.critic2(hist_node, hist_val, hist_out, interv_node_i, interv_val_i, time_mask)
            q_min = torch.min(q1, q2)

            inner_obj = q_min - (alpha_c_t.detach() * logp_val_i)

            # --- Outer expectation over discrete actions ---
            outer_obj += disc_probs[:, idx] * (inner_obj - alpha_d_t.detach() * log_probs_disc[:, idx])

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
            alpha_d_loss = -(self.log_alpha_d * (avg_logp_disc.detach() + self.target_entropy_disc)).mean()
            alpha_c_loss = -(self.log_alpha_c * (avg_logp_cont.detach() + self.target_entropy_cont)).mean()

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
        return policy_loss.item(), avg_logp_disc, avg_logp_cont, alpha_d_value, alpha_c_value, policy_grad_norm

    def update_target_networks(self) -> None:
        with torch.no_grad():
            for tp, p in zip(self.target_critic1.parameters(), self.critic1.parameters()):
                tp.copy_(self.tau * p + (1 - self.tau) * tp)
            for tp, p in zip(self.target_critic2.parameters(), self.critic2.parameters()):
                tp.copy_(self.tau * p + (1 - self.tau) * tp)

    def train_step(self, batch: dict):
        c1, c2, c1_gn, c2_gn = self.update_critics(batch)
        pl, avg_logp_disc, avg_logp_cont, alpha_d_val, alpha_c_val, pol_gn = self.update_policy(batch)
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
    d: int = 5, 
    p: float | None = 0.583,
    T: int = 8,
    batch_size: int = 128,
    num_episodes: int = 5000,
    num_obs: int = 20,
    print_every: int = 50,
    device: torch.device = torch.device("cpu"),
    avici_model=None, 
    tune_entropy: bool = True,
    target_entropy_disc: float = 0.5*math.log(5), 
    target_entropy_cont: float = -1.0,
    alpha_d: float = 0.5,
    alpha_c: float = 0.5,
    updates_per_step: int = 1,
    warmup_episodes: int = 500
):
    assert avici_model is not None, "avici_model must be provided"

    # Init
    policy = TanhGaussianPolicy(d=d, device=device)
    rand_policy = RandomPolicy(d=d, device=device)
    critic1 = Critic(d=d, device=device)
    critic2 = Critic(d=d, device=device)
    replay_buffer = ReplayBuffer(d=d, T=T, num_obs=num_obs, cap=T * num_episodes, device=device)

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
        device=device,
    )
    training_stats = {
        "critic1_loss": [], "critic2_loss": [], "policy_loss": [],
        "eval_critic1_loss": [], "eval_critic2_loss": [], "eval_policy_loss": [],
        "critic1_gn": [], "critic2_gn": [], "policy_gn": [],
        "episode_reward": [], "avg_log_prob_disc": [], "avg_log_prob_cont": [],
        "final_alpha_d": [], "final_alpha_c": [],
    }

    print(
        "Episode   Train Reward   Policy Loss   Critic1 Loss   Critic2 Loss   "
        "LogP_disc   LogP_cont    Alpha_d   Alpha_c   Policy GN   Critic1 GN   Critic2 GN"
    )
    print("-" * 150)

    # Preallocate histories on GPU: [num_obs + T, d]
    hist_node = torch.zeros(num_obs + T, d, device=device)
    hist_val  = torch.zeros(num_obs + T, d, device=device)
    hist_out  = torch.zeros(num_obs + T, d, device=device)

    # AVICI reward (CPU)
    reward_fn = DeltaReward(AviciPosterior(avici_model))

    for episode in range(1, num_episodes + 1):
        A, order = prior(d, p, device=device)
        scm = LinearGaussianSCM(A, device=device)

        # Observational prefix (no interventions)
        if num_obs > 0:
            obs_node = torch.zeros(num_obs, d, device=device)
            obs_val  = torch.zeros(num_obs, d, device=device)
            obs_out  = scm.rsample(A, order, interv_node=None, interv_val=None, batch_shape=(num_obs,))
        else:
            obs_node = torch.zeros(0, d, device=device)
            obs_val  = torch.zeros(0, d, device=device)
            obs_out  = torch.zeros(0, d, device=device)
        
        # Prime AVICI with obs
        reward_fn.reset()
        _ = reward_fn(A.cpu(), obs_node.cpu(), obs_out.cpu())

        # Reset histories and copy prefix
        hist_node.zero_(); hist_val.zero_(); hist_out.zero_()
        hist_node[:num_obs] = obs_node
        hist_val[:num_obs]  = obs_val
        hist_out[:num_obs]  = obs_out

        episode_losses = {"critic1": [], "critic2": [], "policy": []}
        episode_grad_norms = {"critic1": [], "critic2": [], "policy": []}
        episode_reward = 0.0
        episode_logp_disc = []
        episode_logp_cont = []
        episode_alpha_d = []
        episode_alpha_c = []

        for t in range(T):
            if episode < warmup_episodes:
                interv_node, interv_val = rand_policy() 
                logp_idx, logp_val, _ = None, None, None 
            else: 
                interv_node, interv_val, logp_idx, logp_val, _ = policy.sample_action(hist_node[: num_obs + t],
                                                                                  hist_val[: num_obs + t],
                                                                                  hist_out[: num_obs + t])
            # Environment step
            out = scm.rsample(A, order, interv_node=interv_node.bool(), interv_val=interv_val)

            # Append to histories
            hist_node[num_obs + t] = interv_node
            hist_val[num_obs + t]  = interv_val
            hist_out[num_obs + t]  = out

            # Calculate reward (CPU)
            r_t = reward_fn(A.cpu(), hist_node[: num_obs + t + 1].cpu(), hist_out[: num_obs + t + 1].cpu())
            episode_reward += r_t

            if logp_idx is not None: episode_logp_disc.append(float(logp_idx.item()))
            if logp_val is not None: episode_logp_cont.append(float(logp_val.item()))

            # Store transition
            replay_buffer.add_transition(
                hist_node[: num_obs + t],
                hist_val[: num_obs + t],
                hist_out[: num_obs + t],
                interv_node,
                interv_val,
                r_t,
                hist_node[: num_obs + t + 1],
                hist_val[: num_obs + t + 1],
                hist_out[: num_obs + t + 1],
                t == T - 1,
            )

            # Updates (skip until burn-in complete)
            if (episode >= warmup_episodes) and (replay_buffer.size >= batch_size):
                for _ in range(updates_per_step):
                    batch = replay_buffer.sample(batch_shape=(batch_size,))
                    stats = sac.train_step(batch)
                    episode_losses["critic1"].append(stats["critic1_loss"])
                    episode_losses["critic2"].append(stats["critic2_loss"])
                    episode_losses["policy"].append(stats["policy_loss"])
                    episode_grad_norms["critic1"].append(stats["critic1_gn"])
                    episode_grad_norms["critic2"].append(stats["critic2_gn"])
                    episode_grad_norms["policy"].append(stats["policy_gn"])
                    episode_alpha_d.append(stats["alpha_d"])
                    episode_alpha_c.append(stats["alpha_c"])

        # Aggregate stats
        training_stats["episode_reward"].append(episode_reward)
        training_stats["avg_log_prob_disc"].append(sum(episode_logp_disc) / max(1, len(episode_logp_disc)))
        training_stats["avg_log_prob_cont"].append(sum(episode_logp_cont) / max(1, len(episode_logp_cont)))
        training_stats["critic1_loss"].append(sum(episode_losses["critic1"]) / max(1, len(episode_losses["critic1"])))
        training_stats["critic2_loss"].append(sum(episode_losses["critic2"]) / max(1, len(episode_losses["critic2"])))
        training_stats["policy_loss"].append(sum(episode_losses["policy"]) / max(1, len(episode_losses["policy"])))
        training_stats["critic1_gn"].append(sum(episode_grad_norms["critic1"]) / max(1, len(episode_grad_norms["critic1"])))
        training_stats["critic2_gn"].append(sum(episode_grad_norms["critic2"]) / max(1, len(episode_grad_norms["critic2"])))
        training_stats["policy_gn"].append(sum(episode_grad_norms["policy"]) / max(1, len(episode_grad_norms["policy"])))

        if sac.tune_entropy and getattr(sac, "log_alpha_d", None) is not None:
            training_stats["final_alpha_d"].append(float(sac.log_alpha_d.exp().item()))
            training_stats["final_alpha_c"].append(float(sac.log_alpha_c.exp().item()))
        else:
            training_stats["final_alpha_d"].append(float(sac.alpha_d.item()))
            training_stats["final_alpha_c"].append(float(sac.alpha_c.item()))

        # Print row
        if episode % print_every == 0 or episode == 1:
            print(
                f"{episode:7d}  {training_stats['episode_reward'][-1]:12.4f}  "
                f"{training_stats['policy_loss'][-1]:11.4f}  {training_stats['critic1_loss'][-1]:12.4f}  "
                f"{training_stats['critic2_loss'][-1]:12.4f}      {training_stats['avg_log_prob_disc'][-1]:9.4f}   "
                f"{training_stats['avg_log_prob_cont'][-1]:9.4f}    "
                f"{training_stats['final_alpha_d'][-1]:7.4f}   {training_stats['final_alpha_c'][-1]:7.4f}  "
                f"{training_stats['policy_gn'][-1]:9.4f}  {training_stats['critic1_gn'][-1]:11.4f} {training_stats['critic2_gn'][-1]:11.4f}"
            )

    return training_stats, sac, replay_buffer, policy
