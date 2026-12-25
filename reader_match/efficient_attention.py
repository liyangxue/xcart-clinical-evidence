"""Opt-in SDPA for V100: explicit grouped KV heads, efficient kernel only.

PyTorch 2.7's native GQA dispatch does not support its memory-efficient backend.
Repeating KV heads implements the same attention equation without requesting
native GQA. The forced backend raises instead of falling back to quadratic math.
"""

NAME = "p2_sdpa_efficient_v1"


def repeated_kv_attention(
    query, key, value, attention_mask=None, *, dropout=0.0, scaling=None, is_causal=False
):
    import torch.nn.functional as functional
    from torch.nn.attention import SDPBackend, sdpa_kernel

    groups = query.shape[1] // key.shape[1]
    if query.shape[1] % key.shape[1] or key.shape[1] != value.shape[1]:
        raise ValueError("Incompatible grouped attention heads")
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        return functional.scaled_dot_product_attention(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=is_causal,
            enable_gqa=False,
        )


def attention_forward(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs
):
    """Follow Transformers 4.55.4 SDPA mask and output-layout conventions."""
    if kwargs.get("output_attentions") or kwargs.get("head_mask") is not None:
        raise ValueError(
            "Efficient inference does not return attention weights or support head_mask"
        )
    if attention_mask is not None and attention_mask.ndim == 4:
        attention_mask = attention_mask[:, :, :, : key.shape[-2]]
    if is_causal is None:
        is_causal = query.shape[2] > 1 and attention_mask is None and module.is_causal
    output = repeated_kv_attention(
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=bool(is_causal),
    )
    return output.transpose(1, 2).contiguous(), None


def register():
    from transformers import AttentionInterface
    from transformers.masking_utils import (
        ALL_MASK_ATTENTION_FUNCTIONS,
        AttentionMaskInterface,
    )

    AttentionInterface.register(NAME, attention_forward)
    # Registering only the attention function would silently omit causal/padding
    # masks. Reuse the pinned SDPA mask builder, including cached chunk offsets.
    AttentionMaskInterface.register(NAME, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
