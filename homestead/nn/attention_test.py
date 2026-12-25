import torch
from torch import nn

from homestead.nn.attention import MultiHeadAttention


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
