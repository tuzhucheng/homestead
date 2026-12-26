from dataclasses import field

from configgle import Fig, Makeable
from shape_extensions import IntVar
from torch import Tensor, nn

from homestead.nn.attention import AttentionWithGatedValueEmbeddings, MultiHeadAttention
from homestead.nn.mlp import MLP
from homestead.nn.types import Normalization


class TransformerBlock[D: IntVar, N: IntVar, F: IntVar](nn.Module):
    """Transformer block.

    For dimension annotations, we follow the conventions of the JAX [How to Scale Your Model guide](https://jax-ml.github.io/scaling-book/transformers/#transformer-accounting).
        B = batch.
        T = sequence length.
        D = d_model, embedding dimension.
        F = MLP hidden dimension.
        N = number of query heads.
    """

    class Config[ModelDim: IntVar, NumHeads: IntVar, HiddenDim: IntVar](
        Fig["TransformerBlock[ModelDim, NumHeads, HiddenDim]"]
    ):
        attention: MultiHeadAttention.Config[ModelDim, NumHeads]
        mlp: MLP.Config[ModelDim, HiddenDim]
        layer_norm: Makeable[Normalization]

    def __init__(self, config: Config[D, N, F]):
        super().__init__()
        if config.attention.d_model != config.mlp.d_model:
            raise ValueError(
                f"Attention d_model ({config.attention.d_model}) must match "
                f"MLP d_model ({config.mlp.d_model})."
            )
        self.config = config

        self.attention = config.attention.make()
        self.mlp = config.mlp.make()
        self.ln1 = config.layer_norm.make()
        self.ln2 = config.layer_norm.make()

    def forward[B: IntVar, T: IntVar](
        self, x: Tensor[[B, T, D]], *, value_embedding: Tensor[[B, T, D]] | None = None
    ) -> Tensor[[B, T, D]]:
        # Currently just support pre-norm transformer.
        normed = self.ln1(x)
        if value_embedding is None:
            attention_output = self.attention(normed)
        else:
            if not isinstance(self.attention, AttentionWithGatedValueEmbeddings):
                raise ValueError(
                    "value_embedding requires AttentionWithGatedValueEmbeddings."
                )
            attention_output = self.attention(normed, value_embedding=value_embedding)
        x = x + attention_output
        x = x + self.mlp(self.ln2(x))
        return x


class DecoderOnlyLM[V: IntVar, D: IntVar, N: IntVar, F: IntVar](nn.Module):
    """A decoder-only language model."""

    class Config[
        VocabSize: IntVar,
        ModelDim: IntVar,
        NumHeads: IntVar,
        HiddenDim: IntVar,
    ](Fig["DecoderOnlyLM[VocabSize, ModelDim, NumHeads, HiddenDim]"]):
        """Configuration for a decoder-only language model.

        Attributes:
            embedding: Token embedding with weights of shape [vocab_size, d_model].
            block: Default configuration used to build each transformer block independently.
            num_layers: Number of transformer blocks.
            lm_head: Linear projection from d_model to vocab_size.
            block_overrides: Replacement block configurations keyed by zero-based layer index.
        """

        embedding: Makeable[nn.Embedding[VocabSize, ModelDim]]
        block: TransformerBlock.Config[ModelDim, NumHeads, HiddenDim]
        num_layers: int
        lm_head: Makeable[nn.Linear[ModelDim, VocabSize]]
        block_overrides: dict[
            int, TransformerBlock.Config[ModelDim, NumHeads, HiddenDim]
        ] = field(default_factory=dict)

    def __init__(self, config: Config[V, D, N, F]):
        super().__init__()
        self.config = config

        self.embedding = config.embedding.make()
        self.lm_head = config.lm_head.make()
        vocab_size, embedding_dim = self.embedding.weight.shape
        d_model = config.block.attention.d_model
        if embedding_dim != d_model:
            raise ValueError(
                f"Embedding dimension ({embedding_dim}) must match block d_model ({d_model})."
            )
        if self.lm_head.weight.shape != (vocab_size, d_model):
            raise ValueError(
                f"LM head weight must have shape ({vocab_size}, {d_model}), "
                f"got {tuple(self.lm_head.weight.shape)}."
            )
        for layer_index, block_config in config.block_overrides.items():
            if not 0 <= layer_index < config.num_layers:
                raise ValueError(f"Block override index {layer_index} is out of range.")
            if block_config.attention.d_model != d_model:
                raise ValueError(
                    f"Block {layer_index} d_model ({block_config.attention.d_model}) "
                    f"must match the decoder d_model ({d_model})."
                )
        self.blocks = nn.ModuleList(
            config.block_overrides.get(layer_index, config.block).make()
            for layer_index in range(config.num_layers)
        )

    def forward[B: IntVar, T: IntVar](
        self, token_ids: Tensor[[B, T]]
    ) -> Tensor[[B, T, V]]:
        """Return logits of shape [batch, sequence, vocabulary] for batched token IDs."""
        hidden = self.embedding(token_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return self.lm_head(hidden)
