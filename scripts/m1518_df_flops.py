#!/usr/bin/env python3
"""DF-FLOPS primitives for the bounded M1518 training canary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def flops_loss(representations: torch.Tensor) -> torch.Tensor:
    """Return ordinary FLOPS regularization for a representation batch."""
    _validate_representations(representations)
    mean_activation = representations.abs().mean(dim=0)
    return mean_activation.square().sum()


def estimate_df_ratio(
    representations: torch.Tensor,
    *,
    active_threshold: float = 0.0,
) -> torch.Tensor:
    """Estimate per-dimension document-frequency ratios from a batch."""
    _validate_representations(representations)
    return (representations > active_threshold).to(torch.float64).mean(dim=0)


def generalized_logistic_df_weight(
    df_ratio: torch.Tensor,
    *,
    alpha: float = 0.10,
    beta: float = 10.0,
) -> torch.Tensor:
    """Compute the monotonic DF weight from Porco et al. (2025)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError('alpha must be strictly between zero and one')
    if beta <= 0.0:
        raise ValueError('beta must be positive')
    if not df_ratio.is_floating_point():
        raise TypeError('df_ratio must use a floating-point dtype')
    if torch.any((df_ratio < 0.0) | (df_ratio > 1.0)):
        raise ValueError('df_ratio must be within [0, 1]')

    exponent = torch.log(
        torch.as_tensor(2.0, dtype=df_ratio.dtype, device=df_ratio.device)
    ) / torch.log(
        torch.as_tensor(alpha, dtype=df_ratio.dtype, device=df_ratio.device)
    )
    tiny = torch.finfo(df_ratio.dtype).tiny
    powered = df_ratio.clamp_min(tiny).pow(exponent)
    return 1.0 / (1.0 + (powered - 1.0).pow(beta))


def df_flops_loss(
    representations: torch.Tensor,
    df_ratio: torch.Tensor,
    *,
    alpha: float = 0.10,
    beta: float = 10.0,
) -> torch.Tensor:
    """Return DF-conditioned FLOPS regularization for one batch."""
    _validate_representations(representations)
    if df_ratio.ndim != 1 or df_ratio.shape[0] != representations.shape[1]:
        raise ValueError('df_ratio must match the representation width')
    weights = generalized_logistic_df_weight(
        df_ratio.to(
            dtype=representations.dtype,
            device=representations.device,
        ),
        alpha=alpha,
        beta=beta,
    )
    mean_activation = representations.abs().mean(dim=0)
    return (weights * mean_activation).square().sum()


@dataclass
class DocumentFrequencyEstimator:
    """Streaming document-frequency estimator with checkpointable state."""

    width: int
    active_threshold: float = 0.0
    alpha: float = 0.10
    beta: float = 10.0

    def __post_init__(self) -> None:
        if self.width <= 0:
            raise ValueError('width must be positive')
        self.document_count = 0
        self.active_counts = torch.zeros(self.width, dtype=torch.int64)

    def update(self, representations: torch.Tensor) -> None:
        """Add one document batch to the estimator."""
        _validate_representations(representations)
        if representations.shape[1] != self.width:
            raise ValueError('representation width does not match estimator')
        active = representations.detach() > self.active_threshold
        self.active_counts += active.sum(dim=0).to(
            device='cpu',
            dtype=torch.int64,
        )
        self.document_count += representations.shape[0]

    def df_ratio(self) -> torch.Tensor:
        """Return the current per-dimension document-frequency ratios."""
        if self.document_count == 0:
            return torch.zeros(self.width, dtype=torch.float64)
        return self.active_counts.to(torch.float64) / self.document_count

    def weights(self) -> torch.Tensor:
        """Return current DF-FLOPS weights."""
        return generalized_logistic_df_weight(
            self.df_ratio(),
            alpha=self.alpha,
            beta=self.beta,
        )

    def state_dict(self) -> dict[str, Any]:
        """Return serializable state for an experiment checkpoint."""
        return {
            'schema_version': 1,
            'width': self.width,
            'active_threshold': self.active_threshold,
            'alpha': self.alpha,
            'beta': self.beta,
            'document_count': self.document_count,
            'active_counts': self.active_counts.clone(),
        }

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
    ) -> DocumentFrequencyEstimator:
        """Restore and validate a checkpointed estimator."""
        if state.get('schema_version') != 1:
            raise ValueError('unsupported estimator schema version')
        estimator = cls(
            width=int(state['width']),
            active_threshold=float(state['active_threshold']),
            alpha=float(state['alpha']),
            beta=float(state['beta']),
        )
        counts = torch.as_tensor(state['active_counts'], dtype=torch.int64)
        if counts.shape != (estimator.width,):
            raise ValueError('active_counts do not match estimator width')
        document_count = int(state['document_count'])
        if document_count < 0 or torch.any(counts < 0):
            raise ValueError('DF estimator counts must be non-negative')
        if torch.any(counts > document_count):
            raise ValueError('active count cannot exceed document count')
        estimator.document_count = document_count
        estimator.active_counts = counts.clone()
        return estimator


def _validate_representations(representations: torch.Tensor) -> None:
    if representations.ndim != 2:
        raise ValueError('representations must have shape [batch, width]')
    if representations.shape[0] == 0 or representations.shape[1] == 0:
        raise ValueError('representations must have non-empty dimensions')
    if not representations.is_floating_point():
        raise TypeError('representations must use a floating-point dtype')
