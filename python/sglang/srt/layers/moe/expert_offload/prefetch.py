# Copyright 2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Prefetch strategies for expert weight offloading."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import torch


class ExpertPrefetchStrategy(ABC):
    """Abstract base class for expert prefetch strategies."""

    @abstractmethod
    def predict(self, topk_ids: torch.Tensor, layer_idx: int) -> List[int]:
        """Predict which expert IDs to prefetch for the next layer.

        Args:
            topk_ids: Current layer's top-k expert IDs [batch, top_k].
            layer_idx: Current layer index.

        Returns:
            List of expert IDs to prefetch (may be empty).
        """
        ...

    def update(self, topk_ids: torch.Tensor, layer_idx: int) -> None:
        """Update internal statistics after seeing actual expert usage."""
        pass


class NoPrefetch(ExpertPrefetchStrategy):
    """No-op prefetch strategy."""

    def predict(self, topk_ids: torch.Tensor, layer_idx: int) -> List[int]:
        return []


class SpeculativePrefetch(ExpertPrefetchStrategy):
    """Cross-layer correlation-based speculative prefetch.

    Maintains a co-occurrence matrix: ``corr[i, j]`` counts how often expert
    ``i`` in layer L predicts expert ``j`` in layer L+1.  After a warmup
    period, for each expert selected in the current layer we look up its
    top-correlated next-layer experts and return those as prefetch candidates.
    """

    WARMUP_STEPS = 32

    def __init__(self, num_experts: int, num_layers: int, num_predictions: int):
        self.num_experts = num_experts
        self.num_layers = num_layers
        self.num_predictions = num_predictions
        self._step = 0

        # corr[layer, expert_prev, expert_next] — updated online.
        self.corr = torch.zeros(num_layers, num_experts, num_experts, dtype=torch.float32)
        # Expert selections from the previous step, per layer.
        self._prev_ids: Optional[torch.Tensor] = None

    def predict(self, topk_ids: torch.Tensor, layer_idx: int) -> List[int]:
        if self._step < self.WARMUP_STEPS:
            return []
        next_layer = layer_idx + 1
        if next_layer >= self.num_layers:
            return []
        # Accumulate correlation scores for the next layer.
        scores = torch.zeros(self.num_experts, dtype=torch.float32)
        for eid in topk_ids.unique().tolist():
            eid = int(eid)
            if 0 <= eid < self.num_experts:
                scores += self.corr[next_layer, eid]
        _, top_ids = scores.topk(min(self.num_predictions, self.num_experts))
        return top_ids.tolist()

    def update(self, topk_ids: torch.Tensor, layer_idx: int) -> None:
        self._step += 1
        unique_ids = [int(x) for x in topk_ids.unique().tolist() if x >= 0]
        if self._prev_ids is not None and layer_idx > 0:
            prev_unique = [int(x) for x in self._prev_ids.unique().tolist() if x >= 0]
            for prev in prev_unique:
                for curr in unique_ids:
                    if 0 <= prev < self.num_experts and 0 <= curr < self.num_experts:
                        self.corr[layer_idx, prev, curr] += 1.0
        # Save current ids as "previous" for the next layer's update call.
        self._prev_ids = topk_ids.detach().cpu()


class FrequencyPrefetch(ExpertPrefetchStrategy):
    """Always prefetch the globally most-frequent experts."""

    def __init__(self, num_experts: int, num_predictions: int):
        self.num_experts = num_experts
        self.num_predictions = num_predictions
        self.freq = torch.zeros(num_experts, dtype=torch.long)
        self._top_ids: List[int] = []

    def predict(self, topk_ids: torch.Tensor, layer_idx: int) -> List[int]:
        return self._top_ids

    def update(self, topk_ids: torch.Tensor, layer_idx: int) -> None:
        for eid in topk_ids.unique().tolist():
            eid = int(eid)
            if 0 <= eid < self.num_experts:
                self.freq[eid] += 1
        _, top_ids = self.freq.topk(min(self.num_predictions, self.num_experts))
        self._top_ids = top_ids.tolist()


def create_prefetch_strategy(
    strategy_name: str,
    num_experts: int,
    num_layers: int,
    num_cache_slots: int,
) -> ExpertPrefetchStrategy:
    """Factory function for prefetch strategies."""
    if strategy_name == "none":
        return NoPrefetch()
    elif strategy_name == "speculative":
        return SpeculativePrefetch(num_experts, num_layers, num_predictions=num_cache_slots)
    elif strategy_name == "frequency":
        return FrequencyPrefetch(num_experts, num_predictions=num_cache_slots)
    else:
        raise ValueError(f"Unknown prefetch strategy: {strategy_name!r}")
