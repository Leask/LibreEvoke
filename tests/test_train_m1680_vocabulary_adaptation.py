from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'train_m1680_vocabulary_adaptation',
    SCRIPTS / 'train_m1680_vocabulary_adaptation.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class TokenizerStub:
    all_special_ids = [0, 1]
    mask_token_id = 1

    def __len__(self) -> int:
        return 10


def test_overlap_aware_masking_favors_new_tokens() -> None:
    input_ids = torch.tensor([[2, 3] * 2000])
    attention = torch.ones_like(input_ids)
    new_tokens = torch.zeros(10, dtype=torch.bool)
    new_tokens[3] = True
    generator = torch.Generator().manual_seed(4)
    _, labels = MODULE.mask_tokens(
        input_ids,
        attention,
        tokenizer=TokenizerStub(),
        new_tokens=new_tokens,
        probability=0.30,
        new_token_weight=2.0,
        generator=generator,
    )
    old_rate = (labels[:, 0::2] != -100).float().mean().item()
    new_rate = (labels[:, 1::2] != -100).float().mean().item()
    assert new_rate > old_rate * 1.7
    assert 0.25 <= (labels != -100).float().mean().item() <= 0.35


def passing_payload() -> dict[str, object]:
    return {
        'config': {'steps': 500},
        'evaluations': {
            '0': {
                'mlm': {
                    'loss': 10.0,
                    'new_token_loss': 12.0,
                },
            },
            '500': {
                'mlm': {
                    'loss': 8.0,
                    'new_token_loss': 9.0,
                },
                'embedding_drift': {
                    'overlap_cosine_mean': 0.99,
                    'new_cosine_mean': 0.95,
                },
                'activation_apc_c5': {
                    'token_activation_rate': 0.40,
                    'positive_logit_p99_p50': 3.0,
                    'finite': True,
                },
            },
        },
    }


def test_adaptation_gate_is_conjunctive() -> None:
    assert MODULE.adaptation_gate(passing_payload())[
        'authorize_retrieval_canary'
    ] is True
    payload = passing_payload()
    payload['evaluations']['500']['embedding_drift'][  # type: ignore[index]
        'new_cosine_mean'
    ] = 0.5
    assert MODULE.adaptation_gate(payload)[
        'authorize_retrieval_canary'
    ] is False
