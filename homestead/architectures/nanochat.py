from configgle import Makes2
from shape_extensions import IntVar
from torch import Tensor

from homestead.nn.residual import ResidualMix
from homestead.nn.transformer import DecoderOnlyLMWithValueEmbeddings


class NanoChatDecoderOnlyLM[V: IntVar, D: IntVar, N: IntVar, F: IntVar](
    DecoderOnlyLMWithValueEmbeddings[V, D, N, F]
):
    """A decoder with NanoChat's learned residual mixing and value embeddings."""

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
        residual_mix: ResidualMix.Config | None = None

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

    def _forward_blocks[B: IntVar, T: IntVar](
        self, hidden: Tensor[[B, T, D]], *, token_ids: Tensor[[B, T]]
    ) -> Tensor[[B, T, D]]:
        x0 = hidden
        for layer_index, block in enumerate(self.blocks):
            hidden = self.residual_mix(hidden, x0=x0, layer_index=layer_index)
            hidden = self._forward_block(
                block=block, hidden=hidden, layer_index=layer_index, token_ids=token_ids
            )
        return hidden
