from dataclasses import replace

import torch
import torch.nn.functional as F
from configgle import InlineConfig, Makes2
from shape_extensions import Int, IntTuple, IntVar
from torch import Tensor, nn

from homestead.nn.attention import AttentionWithGatedValueEmbeddings, MultiHeadAttention
from homestead.nn.embedding import EmbeddingSmear
from homestead.nn.logits import LogitSoftCap
from homestead.nn.mlp import MLP
from homestead.nn.residual import ResidualMix
from homestead.nn.rope import RoPE
from homestead.nn.transformer import DecoderOnlyLMWithValueEmbeddings, TransformerBlock
from homestead.nn.types import TensorTransform
from homestead.utils.selectors import ModuleListSelector, resolve_module_list_selectors


class NanoChatDecoderOnlyLM[V: IntVar, D: IntVar, N: IntVar, F: IntVar](
    DecoderOnlyLMWithValueEmbeddings[V, D, N, F]
):
    """A decoder with NanoChat's residual mixing, midpoint subtraction, and value embeddings.

    Backout lets later blocks use the midpoint activations as context, then
    subtracts a learned fraction of those activations before final normalization.
    The idea is to reduce their direct influence on the logits once later blocks
    have used them. See the [modded-nanogpt backout experiment](https://github.com/KellerJordan/modded-nanogpt/pull/140).

    Reference: https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L494-L508.
    """

    class Config[
        VocabSize: IntVar,
        ModelDim: IntVar,
        NumHeads: IntVar,
        HiddenDim: IntVar,
    ](
        Makes2["NanoChatDecoderOnlyLM[VocabSize, ModelDim, NumHeads, HiddenDim]"],
        DecoderOnlyLMWithValueEmbeddings.Config[
            VocabSize, ModelDim, NumHeads, HiddenDim
        ],
    ):
        """Configuration for the NanoChat decoder.

        Attributes:
            residual_mix: Per-layer residual mixing configuration. Defaults to
                NanoChat's initialization schedule at the decoder's depth.
            backout_init: Initial value of the learned midpoint subtraction coefficient.
            max_seq_len: Context length used to compute the attention windows.
            window_pattern: Repeating pattern of short (S) and long (L) windows.
                The final block always uses a long window.
        """

        residual_mix: ResidualMix.Config | None = None
        backout_init: float = 0.2
        max_seq_len: int = 2048
        window_pattern: str = "SSSL"

    def __init__(self, config: Config[V, D, N, F]):
        pattern = config.window_pattern.upper()
        if not pattern or any(window not in "SL" for window in pattern):
            raise ValueError("window_pattern must be a nonempty string of S and L.")

        tile_size = 128
        # Express one quarter of the context in tiles by dividing by 4 * tile_size.
        # Python's // rounds down, so -2049 // 512 is -5. Negating that result
        # gives 5 tiles, rounding up. Multiply the tile count back to get tokens.
        short_window = -(-config.max_seq_len // (4 * tile_size)) * tile_size
        overrides = resolve_module_list_selectors(
            selections=config.block_overrides, num_layers=config.num_layers
        )
        block_overrides: dict[ModuleListSelector, TransformerBlock.Config[D, N, F]] = {}
        for layer_index in range(config.num_layers):
            block = overrides.get(layer_index, config.block)
            long_window = (
                pattern[layer_index % len(pattern)] == "L"
                or layer_index == config.num_layers - 1
            )
            window_left = config.max_seq_len if long_window else short_window
            block_overrides[layer_index] = replace(
                block, attention=replace(block.attention, window_left=window_left)
            )
        super().__init__(replace(config, block_overrides=block_overrides))
        residual_mix = config.residual_mix or ResidualMix.Config(
            num_layers=config.num_layers
        )
        if residual_mix.num_layers != config.num_layers:
            raise ValueError(
                "Residual mixing depth must match the decoder's num_layers."
            )
        self.residual_mix = residual_mix.make()
        self.backout_lambda = nn.Parameter(torch.full((1,), config.backout_init))

    def _forward_blocks[B: IntVar, T: IntVar](
        self, hidden: Tensor[[B, T, D]], *, token_ids: Tensor[[B, T]]
    ) -> Tensor[[B, T, D]]:
        x0 = hidden
        backout_layer = len(self.blocks) // 2
        backout_hidden = None
        for layer_index, block in enumerate(self.blocks):
            hidden = self.residual_mix(hidden, x0=x0, layer_index=layer_index)
            hidden = self._forward_block(
                block=block, hidden=hidden, layer_index=layer_index, token_ids=token_ids
            )
            if layer_index == backout_layer:
                backout_hidden = hidden
        if backout_hidden is not None:
            hidden = hidden - self.backout_lambda.to(hidden.dtype) * backout_hidden
        return hidden


def _squared_relu[S: IntTuple](x: Tensor[S]) -> Tensor[S]:
    return F.relu(x).square()


def _make_qk_transform(head_dim: int) -> TensorTransform:
    def transform[S: IntTuple](x: Tensor[S], /) -> Tensor[S]:
        return F.rms_norm(x, (head_dim,)) * 1.2

    return transform


def make_nanochat_config[V: IntVar, D: IntVar, N: IntVar](
    *,
    vocab_size: Int[V],
    d_model: Int[D],
    num_heads: Int[N],
    num_layers: int,
    max_seq_len: int = 2048,
    window_pattern: str = "SSSL",
) -> NanoChatDecoderOnlyLM.Config[V, D, N, 4 * D]:
    """Build NanoChat's speedrun architecture with equal query and KV head counts."""
    if num_heads <= 0 or d_model % num_heads != 0:
        raise ValueError("num_heads must be positive and evenly divide d_model.")
    head_dim = d_model // num_heads
    norm = InlineConfig(nn.RMSNorm, d_model, elementwise_affine=False)
    rope = RoPE.Config(d_k=head_dim, max_seq_len=10 * max_seq_len, theta=100_000.0)
    qk_transform = InlineConfig(_make_qk_transform, head_dim)
    block = TransformerBlock.Config(
        attention=MultiHeadAttention.Config(
            d_model=d_model, num_heads=num_heads, rope=rope, qk_transform=qk_transform
        ),
        mlp=MLP.Config(
            d_model=d_model,
            d_ff=4 * d_model,
            activation_fn=InlineConfig(lambda: _squared_relu),
        ),
        layer_norm=norm,
    )
    gated_block = replace(
        block,
        attention=AttentionWithGatedValueEmbeddings.Config(
            d_model=d_model,
            num_heads=num_heads,
            rope=rope,
            qk_transform=qk_transform,
            value_gate_channels=12,
        ),
    )
    value_layers = slice(None, None, -2)
    return NanoChatDecoderOnlyLM.Config(
        embedding=InlineConfig(nn.Embedding, vocab_size, d_model),
        block=block,
        num_layers=num_layers,
        lm_head=InlineConfig(nn.Linear, d_model, vocab_size, bias=False),
        block_overrides={value_layers: gated_block},
        embedding_norm=norm,
        final_norm=norm,
        logits_transform=LogitSoftCap.Config(cap=15.0),
        embedding_transform=EmbeddingSmear.Config(d_model=d_model, gate_channels=24),
        value_embeddings={
            value_layers: InlineConfig(nn.Embedding, vocab_size, d_model)
        },
        max_seq_len=max_seq_len,
        window_pattern=window_pattern,
    )
