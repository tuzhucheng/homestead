import torch
import torch.nn.functional as F
from configgle import InlineConfig, PartialConfig
from torch import nn

from homestead.nn.attention import AttentionWithGatedValueEmbeddings, MultiHeadAttention
from homestead.nn.embedding import EmbeddingSmear
from homestead.nn.logits import LogitSoftCap
from homestead.nn.mlp import MLP
from homestead.nn.transformer import (
    DecoderOnlyLM,
    DecoderOnlyLMWithValueEmbeddings,
    TransformerBlock,
)


@torch.no_grad()
def test_transformer_block_matches_pytorch_causal_pre_norm():
    d_model, num_heads, d_ff = 8, 2, 12
    config = TransformerBlock.Config(
        attention=MultiHeadAttention.Config(
            d_model=d_model, num_heads=num_heads, use_bias=True
        ),
        mlp=MLP.Config(
            d_model=d_model,
            d_ff=d_ff,
            activation_fn=PartialConfig(F.relu),
            use_bias=True,
        ),
        layer_norm=InlineConfig(nn.LayerNorm, d_model),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        block = config.make().eval()
        reference = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=0.0,
            activation="relu",
            batch_first=True,
            norm_first=True,
        ).eval()
        x = torch.randn(2, 4, d_model)

    reference.self_attn.in_proj_weight.copy_(block.attention.qkv_fused.weight)
    reference.self_attn.in_proj_bias.copy_(block.attention.qkv_fused.bias)
    reference.self_attn.out_proj.load_state_dict(block.attention.out_proj.state_dict())
    reference.linear1.load_state_dict(block.mlp.linear1.state_dict())
    reference.linear2.load_state_dict(block.mlp.linear2.state_dict())

    # Give the two norms distinct weights so the comparison catches accidental reuse.
    assert isinstance(block.ln1, nn.LayerNorm)
    assert isinstance(block.ln2, nn.LayerNorm)
    reference.norm1.weight.fill_(0.75)
    reference.norm2.weight.fill_(1.25)
    block.ln1.load_state_dict(reference.norm1.state_dict())
    block.ln2.load_state_dict(reference.norm2.state_dict())

    # The encoder's eval fast path needs a mask to apply causality.
    causal_mask = nn.Transformer.generate_square_subsequent_mask(x.shape[1])
    expected = reference(x, src_mask=causal_mask, is_causal=True)
    torch.testing.assert_close(block(x), expected)


@torch.no_grad()
def test_transformer_block_forwards_value_embeddings_to_gated_attention():
    config = TransformerBlock.Config(
        attention=AttentionWithGatedValueEmbeddings.Config(
            d_model=8, num_heads=2, value_gate_channels=3
        ),
        mlp=MLP.Config(d_model=8, d_ff=12, activation_fn=PartialConfig(F.relu)),
        layer_norm=InlineConfig(nn.RMSNorm, 8, elementwise_affine=False),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        block = config.make().eval()
        x = torch.randn(2, 4, 8)
        value_embedding = torch.randn_like(x)

    assert isinstance(block.attention, AttentionWithGatedValueEmbeddings)
    hidden = x + block.attention(block.ln1(x), value_embedding=value_embedding)
    expected = hidden + block.mlp(block.ln2(hidden))

    torch.testing.assert_close(block(x, value_embedding=value_embedding), expected)


@torch.no_grad()
def test_decoder_only_lm_stacks_blocks_and_preserves_causality():
    vocab_size, d_model, num_heads, d_ff = 17, 8, 2, 12
    config = DecoderOnlyLM.Config(
        embedding=InlineConfig(nn.Embedding, vocab_size, d_model),
        block=TransformerBlock.Config(
            attention=MultiHeadAttention.Config(d_model=d_model, num_heads=num_heads),
            mlp=MLP.Config(
                d_model=d_model,
                d_ff=d_ff,
                activation_fn=PartialConfig(F.relu),
            ),
            layer_norm=InlineConfig(nn.LayerNorm, d_model),
        ),
        num_layers=2,
        lm_head=InlineConfig(nn.Linear, d_model, vocab_size, bias=False),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = config.make().eval()

    assert len(model.blocks) == 2
    first, second = model.blocks
    assert first.attention.qkv_fused.weight is not second.attention.qkv_fused.weight

    tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    logits = model(tokens)
    expected = model.lm_head(second(first(model.embedding(tokens))))
    assert logits.shape == (2, 4, vocab_size)
    torch.testing.assert_close(logits, expected)

    # When final token changes, earlier logits are unchanged.
    changed_tokens = tokens.clone()
    changed_tokens[:, -1] = vocab_size - 1
    torch.testing.assert_close(model(changed_tokens)[:, :-1], logits[:, :-1])


@torch.no_grad()
def test_decoder_only_lm_applies_embedding_and_final_transforms_in_order():
    norm = InlineConfig(nn.RMSNorm, 8, elementwise_affine=False)
    config = DecoderOnlyLM.Config(
        embedding=InlineConfig(nn.Embedding, 17, 8),
        block=TransformerBlock.Config(
            attention=MultiHeadAttention.Config(d_model=8, num_heads=2),
            mlp=MLP.Config(d_model=8, d_ff=12, activation_fn=PartialConfig(F.relu)),
            layer_norm=norm,
        ),
        num_layers=1,
        lm_head=InlineConfig(nn.Linear, 8, 17, bias=False),
        embedding_norm=norm,
        embedding_transform=EmbeddingSmear.Config(d_model=8, gate_channels=3),
        final_norm=norm,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = config.make().eval()

    smear = model.embedding_transform
    assert isinstance(smear, EmbeddingSmear)
    smear.mix_scale.fill_(0.4)

    tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    hidden = F.rms_norm(model.embedding(tokens), (8,))
    hidden = model.blocks[0](smear(hidden))
    expected = model.lm_head(F.rms_norm(hidden, (8,)))

    torch.testing.assert_close(model(tokens), expected)


@torch.no_grad()
def test_decoder_only_lm_soft_caps_logits_in_float32():
    cap = 15.0
    config = DecoderOnlyLM.Config(
        embedding=InlineConfig(nn.Embedding, 17, 8),
        block=TransformerBlock.Config(
            attention=MultiHeadAttention.Config(d_model=8, num_heads=2),
            mlp=MLP.Config(d_model=8, d_ff=12, activation_fn=PartialConfig(F.relu)),
            layer_norm=InlineConfig(nn.LayerNorm, 8),
        ),
        num_layers=0,
        lm_head=InlineConfig(nn.Linear, 8, 17, bias=False),
        logits_transform=LogitSoftCap.Config(cap=cap),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = config.make().eval().to(dtype=torch.bfloat16)
        model.lm_head.weight.mul_(32)

    tokens = torch.tensor([[1, 2, 3, 4]])
    raw_logits = model.lm_head(model.embedding(tokens))
    assert raw_logits.dtype == torch.bfloat16
    expected = cap * torch.tanh(raw_logits.float() / cap)

    torch.testing.assert_close(model(tokens), expected)


@torch.no_grad()
def test_decoder_only_lm_routes_token_value_embeddings_to_selected_layers():
    mlp = MLP.Config(d_model=8, d_ff=12, activation_fn=PartialConfig(F.relu))
    norm = InlineConfig(nn.LayerNorm, 8)
    gated_block = TransformerBlock.Config(
        attention=AttentionWithGatedValueEmbeddings.Config(
            d_model=8, num_heads=2, value_gate_channels=3
        ),
        mlp=mlp,
        layer_norm=norm,
    )
    value_embedding = InlineConfig(nn.Embedding, 17, 8)
    alternating = slice(None, None, -2)
    config = DecoderOnlyLMWithValueEmbeddings.Config(
        embedding=InlineConfig(nn.Embedding, 17, 8),
        block=TransformerBlock.Config(
            attention=MultiHeadAttention.Config(d_model=8, num_heads=2),
            mlp=mlp,
            layer_norm=norm,
        ),
        num_layers=4,
        lm_head=InlineConfig(nn.Linear, 8, 17, bias=False),
        block_overrides={alternating: gated_block},
        value_embeddings={alternating: value_embedding},
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = config.make().eval()

    assert [type(block.attention) for block in model.blocks] == [
        MultiHeadAttention,
        AttentionWithGatedValueEmbeddings,
        MultiHeadAttention,
        AttentionWithGatedValueEmbeddings,
    ]
    assert set(model.value_embeddings.keys()) == {"1", "3"}
    assert model.value_embeddings["1"].weight is not model.value_embeddings["3"].weight
    tokens = torch.tensor([[1, 2, 1, 4], [5, 4, 7, 1]])
    first, second, third, fourth = model.blocks
    assert second.attention.qkv_fused.weight is not fourth.attention.qkv_fused.weight
    hidden = first(model.embedding(tokens))
    hidden = second(hidden, value_embedding=model.value_embeddings["1"].weight[tokens])
    hidden = fourth(
        third(hidden), value_embedding=model.value_embeddings["3"].weight[tokens]
    )

    torch.testing.assert_close(model(tokens), model.lm_head(hidden))
