import math

import torch
from einops import einsum, rearrange
from torch import nn

from homestead.nn.attention import MultiHeadAttention
from homestead.nn.rope import RoPE


@torch.no_grad()
def test_basic_multihead_attention_matches_pytorch() -> None:
    config = MultiHeadAttention.Config(d_model=8, num_heads=2)
    layer = config.make().eval()
    reference = nn.MultiheadAttention(8, 2, batch_first=True).eval()

    reference.in_proj_weight.copy_(layer.qkv_fused.weight)
    reference.in_proj_bias.copy_(layer.qkv_fused.bias)
    reference.out_proj.load_state_dict(layer.out_proj.state_dict())

    x = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(42))
    expected, _ = reference(x, x, x, need_weights=False)

    torch.testing.assert_close(layer(x, is_causal=False), expected)


@torch.no_grad()
def test_basic_multihead_attention_with_rope() -> None:
    config = MultiHeadAttention.Config(
        d_model=8, num_heads=2, rope=RoPE.Config(d_k=4, max_seq_len=4, theta=4.0)
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        layer = config.make().eval()
        x = torch.randn(2, 4, 8)

    # Each of q, k, v has shape [B, H, T, D // H] = [2, 2, 4, 4].
    q, k, v = rearrange(layer.qkv_fused(x), "b t (qkv h d) -> qkv b h t d", qkv=3, h=2)

    # For theta=4 and head width 4, the two pair angles are p and p/2 (see homestead/nn/rope_test.py).
    positions = torch.arange(4, dtype=x.dtype)
    # [4, 2].
    angles = torch.stack([positions, positions / 2], dim=-1)
    # [4, 2].
    cos, sin = angles.cos(), angles.sin()
    # Build a 2x2 rotation matrix for every token position t and channel pair p.
    # Within each matrix, i indexes the row and j indexes the column.
    # [4, 2, 2, 2].
    rotations = rearrange(
        torch.stack([cos, -sin, sin, cos], dim=-1), "t p (i j) -> t p i j", i=2, j=2
    )
    q = einsum(
        rotations,
        # If d is the head dimension, then d = p * j where p is the number of pairs and j=2 is the pair size.
        rearrange(q, "b h t (p j) -> b h t p j", j=2),
        # We do matrix-vector multiplication ("i j, j") for every token t and pair p.
        "t p i j, b h t p j -> b h t p i",
    )
    k = einsum(
        rotations,
        rearrange(k, "b h t (p j) -> b h t p j", j=2),
        "t p i j, b h t p j -> b h t p i",
    )

    scores = einsum(q, k, "b h t p i, b h s p i -> b h t s") / math.sqrt(layer.d_k)
    context = einsum(scores.softmax(dim=-1), v, "b h t s, b h s d -> b h t d")
    expected = layer.out_proj(rearrange(context, "b h t d -> b t (h d)"))

    torch.testing.assert_close(layer(x, is_causal=False), expected)
