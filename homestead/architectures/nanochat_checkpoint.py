from collections.abc import Mapping

import torch
from einops import rearrange
from shape_extensions import Int, IntVar
from torch import Tensor

from homestead.architectures.nanochat import NanoChatDecoderOnlyLM


def _interleave_rotary_rows[D: IntVar, N: IntVar](
    weight: Tensor[[D, D]], *, num_heads: Int[N]
) -> Tensor[[D, D]]:
    # Per head, turn NanoChat's split halves into Homestead's adjacent pairs.
    # Negating the second channel of each pair reverses the rotation direction.
    # Rearrange separates [a0, a1, a2, b0, b1, b2] into [a0, a1, a2] and [b0, b1, b2].
    # Stack pairs them as [[a0, -b0], [a1, -b1], [a2, -b2]] before flattening.
    # DK = D // N. [D, D] -> [2, N, DK // 2, D].
    halves = rearrange(weight, "(n two pairs) d -> two n pairs d", n=num_heads, two=2)
    # [2, N, DK // 2, D] -> [N, DK // 2, 2, D].
    pairs = torch.stack((halves[0], -halves[1]), dim=2)
    # [N, DK // 2, 2, D] -> [D, D].
    return pairs.reshape_as(weight)


def convert_nanochat_state_dict[V: IntVar, D: IntVar, N: IntVar, F: IntVar](
    state_dict: Mapping[str, Tensor], *, model: NanoChatDecoderOnlyLM[V, D, N, F]
) -> dict[str, Tensor]:
    """Convert NanoChat speedrun weights for a model built with make_nanochat_config.

    Keep the checkpoint tensor dtypes. Trim vocabulary padding, fuse the QKV
    projections, and convert Q/K rows to Homestead's rotary convention.
    """
    source = {
        key.removeprefix("_orig_mod."): value for key, value in state_dict.items()
    }
    if len(source) != len(state_dict):
        raise ValueError(
            "NanoChat checkpoint has duplicate keys after stripping _orig_mod."
        )

    vocab_size, d_model = model.embedding.weight.shape
    converted = {
        "embedding.weight": source.pop("transformer.wte.weight")[:vocab_size],
        "lm_head.weight": source.pop("lm_head.weight")[:vocab_size],
        "embedding_transform.gate.weight": source.pop("smear_gate.weight"),
        "embedding_transform.mix_scale": source.pop("smear_lambda"),
        "residual_mix.resid_lambdas": source.pop("resid_lambdas"),
        "residual_mix.x0_lambdas": source.pop("x0_lambdas"),
        "backout_lambda": source.pop("backout_lambda"),
    }

    for index, block in enumerate(model.blocks):
        old = f"transformer.h.{index}"
        new = f"blocks.{index}"
        q = source.pop(f"{old}.attn.c_q.weight")
        k = source.pop(f"{old}.attn.c_k.weight")
        v = source.pop(f"{old}.attn.c_v.weight")
        if any(weight.shape != (d_model, d_model) for weight in (q, k, v)):
            raise ValueError(
                f"Layer {index} requires square Q, K, and V weights of width {d_model}."
            )
        num_heads = block.attention.config.num_heads
        converted[f"{new}.attention.qkv_fused.weight"] = torch.cat(
            (
                _interleave_rotary_rows(q, num_heads=num_heads),
                _interleave_rotary_rows(k, num_heads=num_heads),
                v,
            )
        )
        converted[f"{new}.attention.out_proj.weight"] = source.pop(
            f"{old}.attn.c_proj.weight"
        )
        converted[f"{new}.mlp.linear1.weight"] = source.pop(f"{old}.mlp.c_fc.weight")
        converted[f"{new}.mlp.linear2.weight"] = source.pop(f"{old}.mlp.c_proj.weight")

    for layer in model.value_embeddings:
        converted[f"value_embeddings.{layer}.weight"] = source.pop(
            f"value_embeds.{layer}.weight"
        )[:vocab_size]
        converted[f"blocks.{layer}.attention.value_gate.weight"] = source.pop(
            f"transformer.h.{layer}.attn.ve_gate.weight"
        )

    if source:
        raise ValueError(
            f"Unexpected NanoChat checkpoint keys: {', '.join(sorted(source))}."
        )
    return converted
