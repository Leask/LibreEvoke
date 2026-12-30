"""Training-only expected risk over exact, already feasible supports."""

from typing import NamedTuple

import torch

from l3_order_signal import terms


class Risk(NamedTuple):
    expected_change: torch.Tensor
    chosen_change: torch.Tensor
    keep_probability: torch.Tensor


def log_policy(logits, gate=None):
    """Scores for legal *changes* only, with the incumbent always at index 0.

    Gate (if used) is the log odds of any change. Both modes make a
    single joint MAP decision, not independent thresholded interventions.
    No judgments, posting scores, or retrieval results enter this function.
    """
    if logits.ndim != 1 or not logits.is_floating_point() or not torch.isfinite(logits).all():
        raise ValueError('Expected a finite vector')
    scores = logits.double()
    if gate is not None:
        if (gate.ndim or not gate.is_floating_point() or gate.device != logits.device
                or not torch.isfinite(gate)):
            raise ValueError('Expected a finite scalar on the same device')
        if len(scores):
            scores = gate.double() + scores.log_softmax(0)
        else:
            scores = scores + gate.double()
    return torch.cat((scores.new_zeros(1), scores)).log_softmax(0)


def risk(log_probs, losses):
    """One query, one frozen loss per action; gradient only through policy."""
    if (log_probs.shape != losses.shape or not losses.numel() or log_probs.ndim != 1
            or log_probs.device != losses.device or losses.requires_grad
            or not losses.is_floating_point() or not torch.isfinite(losses).all()
            or log_probs.dtype != torch.double or not torch.isfinite(log_probs).all()
            or log_probs.logsumexp(0).abs() > 1e-10):
        raise ValueError('Invalid policy or action table')
    shift = losses.double() - losses[0].double()
    probability = log_probs.exp()
    return Risk(probability @ shift, shift[log_probs.argmax()], probability[0])


def judged_table(scores, grades):
    """Each row is the *same* list of judged docs under a different action."""
    if scores.requires_grad or grades.ndim != 1:
        raise ValueError('Expected fixed scores and a shared grade vector')
    return terms(scores, grades.expand(scores.shape[0], -1))
