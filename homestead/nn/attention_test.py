import math

import torch
import torch.nn.functional as F
from configgle import InlineConfig
from einops import einsum, rearrange
from torch import nn

from homestead.nn.attention import AttentionWithGatedValueEmbeddings, MultiHeadAttention
from homestead.nn.rope import RoPE


@torch.no_grad()
def test_basic_multihead_attention_matches_pytorch():
    config = MultiHeadAttention.Config(d_model=8, num_heads=2, use_bias=True)
    layer = config.make().eval()
    reference = nn.MultiheadAttention(8, 2, batch_first=True).eval()

    reference.in_proj_weight.copy_(layer.qkv_fused.weight)
    reference.in_proj_bias.copy_(layer.qkv_fused.bias)
    reference.out_proj.load_state_dict(layer.out_proj.state_dict())

    x = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(42))
    expected, _ = reference(x, x, x, need_weights=False)

    torch.testing.assert_close(layer(x, is_causal=False), expected)


@torch.no_grad()
def test_qk_layer_norm_uses_independent_parameters():
    layer = MultiHeadAttention.Config(
        d_model=8, num_heads=2, qk_transform=InlineConfig(nn.LayerNorm, 4)
    ).make()
    assert isinstance(layer.q_transform, nn.LayerNorm)
    assert isinstance(layer.k_transform, nn.LayerNorm)
    layer.q_transform.weight.fill_(0.5)
    layer.k_transform.weight.fill_(1.5)
    assert layer.q_transform.weight is not layer.k_transform.weight

    x = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(42))
    q, k, v = rearrange(layer.qkv_fused(x), "b t (qkv h d) -> qkv b h t d", qkv=3, h=2)
    q = F.layer_norm(q, (4,), torch.full((4,), 0.5))
    k = F.layer_norm(k, (4,), torch.full((4,), 1.5))
    context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = layer.out_proj(rearrange(context, "b h t d -> b t (h d)"))

    torch.testing.assert_close(layer(x), expected)


@torch.no_grad()
def test_causal_sliding_window_includes_self_and_the_previous_token():
    layer = MultiHeadAttention.Config(d_model=4, num_heads=2, window_left=1).make()
    x = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)

    # Zero Q and K give every visible key a score of zero, so softmax weights them equally.
    # Identity V and output projections make the result the mean of the visible input vectors.
    # With window_left=1, that mean includes the current token and its predecessor, if any.
    layer.qkv_fused.weight.zero_()
    layer.qkv_fused.weight[8:].copy_(torch.eye(4))
    layer.out_proj.weight.copy_(torch.eye(4))
    expected = x.clone()
    expected[:, 1:] = (x[:, 1:] + x[:, :-1]) / 2

    torch.testing.assert_close(layer(x), expected)
    torch.testing.assert_close(
        layer(x, is_causal=False), x.mean(dim=1, keepdim=True).expand_as(x)
    )


@torch.no_grad()
def test_causal_attention_mixes_gated_value_embeddings():
    value_gate_scale = 2.5
    layer = AttentionWithGatedValueEmbeddings.Config(
        d_model=8, num_heads=2, value_gate_channels=3, value_gate_scale=value_gate_scale
    ).make()
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(2, 4, 8, generator=generator)
    value_embedding = torch.randn(2, 4, 8, generator=generator)
    gate_weight = torch.randn(2, 3, generator=generator)
    layer.value_gate.weight.copy_(gate_weight)

    # Zero Q and K give every visible token a score of zero, so softmax weights them equally.
    # Identity V and output projections let us check the average of the gated values directly.
    layer.qkv_fused.weight.zero_()
    layer.qkv_fused.weight[16:].copy_(torch.eye(8))
    layer.out_proj.weight.copy_(torch.eye(8))
    gate = value_gate_scale * (x[..., :3] @ gate_weight.T).sigmoid()
    values = x + gate.repeat_interleave(4, dim=-1) * value_embedding
    counts = torch.arange(1, 5).view(1, 4, 1)

    torch.testing.assert_close(
        layer(x, value_embedding=value_embedding), values.cumsum(dim=1) / counts
    )
    torch.testing.assert_close(layer(x), x.cumsum(dim=1) / counts)


@torch.no_grad()
def test_basic_multihead_attention_with_rope():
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
