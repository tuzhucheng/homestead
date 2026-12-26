import torch
import torch.nn.functional as F
from configgle import PartialConfig

from homestead.nn.mlp import MLP


@torch.no_grad()
def test_relu_ffn():
    """Checks that the MLP implementation matches equation 2 of https://arxiv.org/pdf/2002.05202 for ReLU."""
    layer = MLP.Config(
        d_model=2,
        d_ff=3,
        activation_fn=PartialConfig(F.relu),
    ).make()
    x = torch.tensor([[[2.0, -1.0], [-1.0, 2.0], [0.0, 0.0]]])
    w1 = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]])
    w2 = torch.tensor([[1.0, 2.0], [-1.0, 1.0], [2.0, -1.0]])
    layer.linear1.weight.copy_(w1.T)
    layer.linear2.weight.copy_(w2.T)

    assert layer.linear1.bias is None
    assert layer.linear2.bias is None
    assert not hasattr(layer, "linear3")
    expected = (x @ w1).clamp_min(0) @ w2
    torch.testing.assert_close(layer(x), expected)


@torch.no_grad()
def test_swiglu_ffn():
    """Checks that the MLP implementation matches equation 6 of https://arxiv.org/pdf/2002.05202 for SwiGLU."""
    layer = MLP.Config(
        d_model=2,
        d_ff=3,
        activation_fn=PartialConfig(F.silu),
        use_glu=True,
    ).make()
    x = torch.tensor([[[1.0, -2.0], [-1.0, 1.0], [0.0, 0.0]]])
    w = torch.tensor([[1.0, 0.0, -1.0], [1.0, 1.0, 0.0]])
    v = torch.tensor([[2.0, -1.0, 1.0], [0.0, 1.0, 1.0]])
    w2 = torch.tensor([[2.0, 1.0], [1.0, -1.0], [-1.0, 2.0]])
    layer.linear1.weight.copy_(w.T)
    layer.linear2.weight.copy_(w2.T)
    layer.linear3.weight.copy_(v.T)

    assert layer.linear1.bias is None
    assert layer.linear2.bias is None
    assert layer.linear3.bias is None
    gate = x @ w
    expected = (gate * gate.sigmoid() * (x @ v)) @ w2
    torch.testing.assert_close(layer(x), expected)
