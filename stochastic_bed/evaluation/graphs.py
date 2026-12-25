"""Compare predicted edge probabilities with the true graph."""

import numpy as np


def expected_correct_entries(A_np, g_prob):
    """Expected number of correct adjacency matrix entries (CAASL-style reward)."""
    g_t_mat = A_np * g_prob + (1.0 - A_np) * (1.0 - g_prob)
    return g_t_mat.sum()


def graph_log_prob(A_np, g_prob, eps=1e-8):
    """Log-probability of the true graph if edges are independent."""
    p = np.clip(g_prob, eps, 1.0 - eps)
    return (A_np * np.log(p) + (1.0 - A_np) * np.log(1.0 - p)).sum()


def shd(A_np, g_prob):
    """Structural Hamming distance at threshold 0.5, counting a reversed edge as one error."""
    wrong = A_np != (g_prob > 0.5)
    return np.triu(wrong | wrong.T).sum()


def auroc(A_np, g_prob):
    """Probability that a random edge is scored above a random non-edge."""
    diff = g_prob[A_np == 1][:, None] - g_prob[A_np == 0]
    return (diff > 0).mean() + 0.5 * (diff == 0).mean()
