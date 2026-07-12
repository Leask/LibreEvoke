from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from train_m1610_contextual_token_source import (  # noqa: E402
    ContextualTokenRouter,
    build_postings,
    lexical_routes,
    load_balance_loss,
)


def test_contextual_router_pool_respects_mask() -> None:
    model = ContextualTokenRouter(4, keys=8, logit_scale=3.0)
    states = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(4))
    mask = torch.tensor([[True, False, False], [True, True, False]])
    pooled, logits = model.pooled(states, mask)
    assert pooled.shape == (2, 8)
    assert logits.shape == (2, 3, 8)
    assert torch.isfinite(pooled).all()


def test_load_balance_loss_is_finite() -> None:
    logits = torch.randn(3, 4, 6, generator=torch.Generator().manual_seed(5))
    mask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
            [True, False, False, False],
        ]
    )
    loss = load_balance_loss(logits, mask)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_lexical_routes_deduplicate_tokens() -> None:
    token_ids = np.asarray([[3, 3, 7, 0], [2, 5, 2, 0]])
    mask = np.asarray(
        [[True, True, True, False], [True, True, True, False]]
    )
    routes = lexical_routes(token_ids, mask)
    assert routes[0][0].tolist() == [3, 7]
    assert routes[1][0].tolist() == [2, 5]


def test_build_postings_deduplicates_per_route() -> None:
    routes = [
        (np.asarray([1, 2]), np.ones(2)),
        (np.asarray([2, 3]), np.ones(2)),
    ]
    postings, df = build_postings(routes, key_count=4)
    assert postings[2].tolist() == [0, 1]
    assert df.tolist() == [0, 1, 2, 1]
