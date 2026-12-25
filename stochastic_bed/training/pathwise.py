"""Train policy and posterior jointly with the Barber-Agakov loss."""

from collections import defaultdict

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from ..posteriors.flow import PosteriorNet
from ..simulators.location_finding import LocationFinding


def train(
    simulator: LocationFinding,
    policy: nn.Module,
    posterior: PosteriorNet,
    *,
    num_steps: int = 3000,
    batch_size: int = 256,
    max_lr: float = 1e-3,
    clip_norm: float | None = 2.0,
    verbose: bool = True,
    print_every: int = 50,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device)
    posterior.to(device)

    trainable = nn.ModuleList([policy, posterior])
    trainable.train()
    optimizer = torch.optim.AdamW(trainable.parameters())
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=num_steps,
        pct_start=0.4,
        anneal_strategy="cos",
        div_factor=25,
        final_div_factor=25,
    )

    if clip_norm is None:
        clip_norm = float("inf")

    metrics = defaultdict(list)

    pbar = tqdm(range(num_steps), disable=not verbose)

    with torch.enable_grad():  # Bayesflow's torch backend disables autograd globally
        for step in pbar:
            theta = simulator.prior().sample((batch_size,)).to(device)
            traj = simulator.rollout(theta, policy)
            loss = posterior.loss(theta, traj.designs, traj.outcomes).mean()

            optimizer.zero_grad()
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable.parameters(), clip_norm)

            lr = scheduler.get_last_lr()[0]
            # A single non-finite grad would NaN all params via the clip
            if torch.isfinite(grad_norm):
                optimizer.step()
            elif verbose:
                tqdm.write(f"Step {step}: non-finite grad norm, skipping optimizer step")
            scheduler.step()

            step_metrics = {
                "loss": loss.item(),
                "grad_norm": grad_norm.item(),
                "learning_rate": lr,
            }
            for key, value in step_metrics.items():
                metrics[key].append(value)

            formatted = {key: f"{value:.4g}" for key, value in step_metrics.items()}
            pbar.set_postfix(formatted)
            if verbose and step % print_every == 0:
                tqdm.write(f"Step {step}: " + "   ".join(f"{k} {v}" for k, v in formatted.items()))

    return dict(metrics)
