import torch
from configgle import Makes2
from shape_extensions import IntVar
from torch import Tensor, nn

from homestead.nn.residual import ResidualMix
from homestead.nn.transformer import DecoderOnlyLMWithValueEmbeddings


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
        """

        residual_mix: ResidualMix.Config | None = None
        backout_init: float = 0.2

    def __init__(self, config: Config[V, D, N, F]):
        super().__init__(config)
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
