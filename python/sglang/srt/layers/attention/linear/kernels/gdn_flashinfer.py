"""FlashInfer-based kernel for GDN decode (requires flashinfer >= 0.6.4)."""

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)


class FlashInferGDNKernel(LinearAttnKernelBase):
    """FlashInfer pretranspose kernel for GDN decode.

    Uses gated_delta_rule_decode_pretranspose which accepts the state pool
    directly via initial_state_indices, eliminating gather/scatter overhead.

    State pool layout: [pool_size, HV, K, V] (K-contiguous, K stride=1).
    The kernel expects VK K-last [pool_size, HV, V, K], obtained via a
    zero-copy .transpose(-2, -1) view.

    Requires flashinfer >= 0.6.4.
    """

    def __init__(self):
        from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose

        self._kernel = gated_delta_rule_decode_pretranspose

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # Dispatcher passes q/k/v as [1, B, H, D]; flashinfer expects [B, T, H, D]
        q = q.transpose(0, 1)  # [B, 1, H, K]
        k = k.transpose(0, 1)  # [B, 1, H, K]
        v = v.transpose(0, 1)  # [B, 1, HV, V]

        # a, b: [B, HV] → [B, 1, HV]
        a = a.unsqueeze(1)
        b = b.unsqueeze(1)

        # Pool is K-contiguous [pool, HV, K, V]; .transpose(-2,-1) gives a
        # zero-copy VK K-last view [pool, HV, V, K] as required by the kernel.
        initial_state = ssm_states.transpose(-2, -1)

        core_attn_out, _ = self._kernel(
            q=q,
            k=k,
            v=v,
            state=None,
            A_log=A_log.detach().float(),
            a=a,
            dt_bias=dt_bias.detach(),
            b=b,
            use_qk_l2norm=True,
            initial_state=initial_state,
            initial_state_indices=cache_indices,
        )

        # core_attn_out: [B, 1, HV, V] → transpose back to [1, B, HV, V]
        return core_attn_out.transpose(0, 1)

    def extend(self, *args, **kwargs):
        raise NotImplementedError(
            "FlashInfer GDN kernel does not support prefill/extend. "
            "Use --linear-attn-prefill-backend triton."
        )

    def target_verify(self, *args, **kwargs):
        raise NotImplementedError(
            "FlashInfer GDN kernel does not support target_verify. "
            "Use triton backend for speculative decoding."
        )
