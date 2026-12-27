import torch
import torch.nn.functional as F
from configgle import InlineConfig, PartialConfig
from torch import nn

from homestead.architectures.nanochat import NanoChatDecoderOnlyLM
from homestead.nn.attention import AttentionWithGatedValueEmbeddings, MultiHeadAttention
from homestead.nn.mlp import MLP
from homestead.nn.transformer import TransformerBlock


@torch.no_grad()
def test_nanochat_mixes_residuals_and_subtracts_the_midpoint_output():
    mlp = MLP.Config(d_model=8, d_ff=12, activation_fn=PartialConfig(F.relu))
    norm = InlineConfig(nn.RMSNorm, 8, elementwise_affine=False)
    config = NanoChatDecoderOnlyLM.Config(
        embedding=InlineConfig(nn.Embedding, 17, 8),
        block=TransformerBlock.Config(
            attention=MultiHeadAttention.Config(d_model=8, num_heads=2),
            mlp=mlp,
            layer_norm=norm,
        ),
        num_layers=3,
        lm_head=InlineConfig(nn.Linear, 8, 17, bias=False),
        embedding_norm=norm,
        final_norm=norm,
        block_overrides={
            1: TransformerBlock.Config(
                attention=AttentionWithGatedValueEmbeddings.Config(
                    d_model=8, num_heads=2, value_gate_channels=3
                ),
                mlp=mlp,
                layer_norm=norm,
            )
        },
        value_embeddings={1: InlineConfig(nn.Embedding, 17, 8)},
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = config.make().eval()

    tokens = torch.tensor([[1, 2, 3, 4], [1, 9, 5, 7]])
    x0 = F.rms_norm(model.embedding(tokens), (8,))
    first, second, third = model.blocks
    assert [block.attention.config.window_left for block in model.blocks] == [
        512,
        512,
        2048,
    ]
    hidden = first(1.15 * x0 + 0.20 * x0)
    values = model.value_embeddings["1"](tokens)
    midpoint = second(1.10 * hidden + 0.125 * x0, value_embedding=values)
    hidden = third(1.05 * midpoint + 0.05 * x0)
    expected = model.lm_head(F.rms_norm(hidden - 0.2 * midpoint, (8,)))

    torch.testing.assert_close(model(tokens), expected)
