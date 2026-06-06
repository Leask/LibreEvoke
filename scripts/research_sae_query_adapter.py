#!/usr/bin/env python3

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn

from diffsae import AdaptiveTopKSAE
from diffsae.sae import SAEEncodeOutput
from diffsae.topk import SoftTopKImpl, TopKMode, topk_mask


QueryAdapterType = Literal['none', 'bias', 'bias_temp', 'lora']
TemperatureMode = Literal['scalar', 'per_atom']


def freeze_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def parameter_count(module: nn.Module, *, trainable_only: bool = False) -> int:
    total = 0
    for parameter in module.parameters():
        if trainable_only and not parameter.requires_grad:
            continue
        total += int(parameter.numel())
    return total


def _init_parameter(parameter: nn.Parameter, init_std: float) -> None:
    if init_std > 0.0:
        nn.init.normal_(parameter, mean=0.0, std=float(init_std))
    else:
        nn.init.zeros_(parameter)


class QueryBiasAdapter(nn.Module):
    def __init__(self, n_features: int, *, init_std: float = 0.0) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.empty(n_features))
        _init_parameter(self.bias, init_std)

    def forward(self, x: torch.Tensor, preactivations: torch.Tensor) -> torch.Tensor:
        del x
        return preactivations + self.bias


class QueryBiasTemperatureAdapter(nn.Module):
    def __init__(
        self,
        n_features: int,
        *,
        temperature_mode: TemperatureMode,
        init_std: float = 0.0,
    ) -> None:
        super().__init__()
        self.temperature_mode = temperature_mode
        self.bias = nn.Parameter(torch.empty(n_features))
        if temperature_mode == 'scalar':
            tau_shape: tuple[int, ...] = ()
        elif temperature_mode == 'per_atom':
            tau_shape = (n_features,)
        else:
            raise ValueError(f'unsupported query temperature mode: {temperature_mode}')
        self.log_tau = nn.Parameter(torch.zeros(tau_shape))
        _init_parameter(self.bias, init_std)

    def forward(self, x: torch.Tensor, preactivations: torch.Tensor) -> torch.Tensor:
        del x
        tau = torch.exp(self.log_tau).clamp_min(1.0e-4)
        return (preactivations + self.bias) / tau


class QueryLoRAAdapter(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        n_features: int,
        rank: int,
        alpha: float,
        dropout: float,
        gated: bool = False,
        init_std: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError('query LoRA rank must be positive')
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError('query LoRA dropout must be in [0, 1)')
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.gated = bool(gated)
        self.dropout = nn.Dropout(p=float(dropout))
        self.lora_a = nn.Linear(d_model, rank, bias=False)
        self.lora_b = nn.Linear(rank, n_features, bias=False)
        self.gate = nn.Linear(d_model, 1) if self.gated else None
        self.bias = nn.Parameter(torch.empty(n_features))
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        if init_std > 0.0:
            nn.init.normal_(self.lora_b.weight, mean=0.0, std=float(init_std))
        else:
            nn.init.zeros_(self.lora_b.weight)
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        _init_parameter(self.bias, init_std)

    def forward(self, x: torch.Tensor, preactivations: torch.Tensor) -> torch.Tensor:
        delta = self.lora_b(self.lora_a(self.dropout(x))) * self.scaling
        if self.gate is not None:
            delta = torch.sigmoid(self.gate(x)) * delta
        return preactivations + delta + self.bias


class QueryAdapterSAE(nn.Module):
    """Query-side SAE wrapper that leaves the base SAE serving contract intact."""

    def __init__(
        self,
        base_sae: AdaptiveTopKSAE,
        *,
        adapter_type: QueryAdapterType,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
        gated: bool = False,
        temperature_mode: TemperatureMode = 'scalar',
        init_std: float = 0.0,
    ) -> None:
        super().__init__()
        if adapter_type == 'none':
            raise ValueError('QueryAdapterSAE requires a non-none adapter type')
        self.base_sae = base_sae
        self.adapter_type = adapter_type
        self.d_model = int(base_sae.d_model)
        self.n_features = int(base_sae.n_features)
        self.fixed_k = base_sae.fixed_k
        self.k_min = float(base_sae.k_min)
        self.k_max = int(base_sae.k_max)
        self.dynamic_k = bool(base_sae.dynamic_k)
        self.activation = base_sae.activation
        self.topk_impl = base_sae.topk_impl

        if adapter_type == 'bias':
            self.adapter = QueryBiasAdapter(
                self.n_features,
                init_std=init_std,
            )
        elif adapter_type == 'bias_temp':
            self.adapter = QueryBiasTemperatureAdapter(
                self.n_features,
                temperature_mode=temperature_mode,
                init_std=init_std,
            )
        elif adapter_type == 'lora':
            self.adapter = QueryLoRAAdapter(
                d_model=self.d_model,
                n_features=self.n_features,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                gated=gated,
                init_std=init_std,
            )
        else:
            raise ValueError(f'unsupported query adapter type: {adapter_type}')

    def _activate(self, preactivations: torch.Tensor) -> torch.Tensor:
        return self.base_sae._activate(preactivations)

    def predict_k(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_sae.predict_k(x)

    def encode(
        self,
        x: torch.Tensor,
        *,
        mode: TopKMode = 'soft',
        tau: float = 1.0,
        topk_impl: SoftTopKImpl | None = None,
        topk_iters: int = 64,
    ) -> SAEEncodeOutput:
        if x.size(-1) != self.d_model:
            raise ValueError(f'expected input dim {self.d_model}, got {x.size(-1)}')
        base_preactivations = self.base_sae.encoder(x)
        preactivations = self.adapter(x, base_preactivations)
        activations = self._activate(preactivations)
        k = self.predict_k(x)
        mask = topk_mask(
            activations,
            k,
            mode=mode,
            tau=tau,
            impl=topk_impl or self.topk_impl,
            iters=topk_iters,
        )
        z = activations * mask
        return SAEEncodeOutput(
            z=z,
            activations=activations,
            preactivations=preactivations,
            mask=mask,
            k=k,
        )

    def reconstruct(self, z: torch.Tensor) -> torch.Tensor:
        return self.base_sae.reconstruct(z)

    def forward(
        self,
        x: torch.Tensor,
        *,
        mode: TopKMode = 'soft',
        tau: float = 1.0,
        topk_impl: SoftTopKImpl | None = None,
        topk_iters: int = 64,
    ) -> tuple[torch.Tensor, SAEEncodeOutput]:
        encoded = self.encode(
            x,
            mode=mode,
            tau=tau,
            topk_impl=topk_impl,
            topk_iters=topk_iters,
        )
        return self.reconstruct(encoded.z), encoded


def build_query_adapter_sae(
    base_sae: AdaptiveTopKSAE,
    *,
    adapter_type: str,
    rank: int = 16,
    alpha: float = 16.0,
    dropout: float = 0.0,
    gated: bool = False,
    temperature_mode: str = 'scalar',
    init_std: float = 0.0,
) -> nn.Module:
    if adapter_type == 'none':
        return base_sae
    if adapter_type not in {'bias', 'bias_temp', 'lora'}:
        raise ValueError(f'unsupported query adapter type: {adapter_type}')
    if temperature_mode not in {'scalar', 'per_atom'}:
        raise ValueError(f'unsupported query temperature mode: {temperature_mode}')
    return QueryAdapterSAE(
        base_sae,
        adapter_type=adapter_type,  # type: ignore[arg-type]
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        gated=gated,
        temperature_mode=temperature_mode,  # type: ignore[arg-type]
        init_std=init_std,
    )


def sae_state_from_model_state(
    model_state: dict[str, Any],
    *,
    preferred_prefixes: tuple[str, ...],
) -> dict[str, Any]:
    for prefix in preferred_prefixes:
        extracted = {
            key[len(prefix):]: value
            for key, value in model_state.items()
            if key.startswith(prefix)
        }
        if extracted:
            return extracted
    raise KeyError(
        'checkpoint model state does not contain any SAE prefix from '
        f'{preferred_prefixes}',
    )


def max_abs_param_diff(left: nn.Module, right: nn.Module) -> float:
    left_state = left.state_dict()
    right_state = right.state_dict()
    diffs: list[float] = []
    for key, left_value in left_state.items():
        right_value = right_state.get(key)
        if right_value is None:
            continue
        diffs.append(float((left_value.detach() - right_value.detach()).abs().max()))
    return max(diffs) if diffs else 0.0
