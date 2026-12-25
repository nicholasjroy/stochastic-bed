"""Pretrained AVICI model as a posterior over graphs given the intervention history."""

from torch import Tensor

from ..evaluation.metrics import expected_correct_entries


class AviciPosterior:
    def __init__(self, avici_model):
        self.avici_model = avici_model

    def edge_probs(
        self,
        hist_nodes: Tensor,  # [t, d]
        hist_out: Tensor,  # [t, d]
    ):
        """Posterior edge probabilities [d, d] given the history."""
        x_np = hist_out.detach().cpu().numpy()
        interv_np = hist_nodes.detach().cpu().numpy()

        return self.avici_model(x=x_np, interv=interv_np)

    def score(
        self,
        A_true: Tensor,  # [d, d]
        hist_nodes: Tensor,  # [t, d]
        hist_out: Tensor,  # [t, d]
    ):
        """Score of the true graph under the posterior given the history."""
        g_prob = self.edge_probs(hist_nodes, hist_out)
        A_true_np = A_true.detach().cpu().numpy()

        return expected_correct_entries(A_true_np, g_prob)
