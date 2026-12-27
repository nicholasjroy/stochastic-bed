"""Train a causal-discovery policy with SAC, rewarded by AVICI's graph score."""

import math

import torch
from torch import Tensor

from ...policies.hybrid import RandomPolicy, TanhGaussianPolicy
from ...posteriors.avici import AviciPosterior
from ...simulators.causal_discovery import CausalDiscovery
from .algorithm import SAC
from .critic import Critic
from .replay_buffer import ReplayBuffer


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
