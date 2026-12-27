from collections.abc import Mapping
from dataclasses import field

from configgle import Fig, Makeable, Makes
from shape_extensions import IntVar
from torch import Tensor, nn

from homestead.nn.attention import AttentionWithGatedValueEmbeddings, MultiHeadAttention
from homestead.nn.mlp import MLP
from homestead.nn.types import Normalization, SequenceTransform, TensorTransform
from homestead.utils.selectors import (
    ModuleListSelector,
    resolve_module_list_selectors,
)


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
            block_overrides: Replacement block configurations keyed by layer index or slice.
            embedding_norm: Optional normalization after token embedding.
                References: https://x.com/zhaisf/status/1998676815771005439.
                ModernBERT (sec 2.1.1) https://arxiv.org/pdf/2412.13663.
            embedding_transform: Optional sequence transform after embedding normalization.
            final_norm: Optional normalization before the LM head.
                References: [GPT-2: Language Models are Unsupervised Multitask Learners sec 2.3](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
            logits_transform: Optional shape-preserving transform after the LM head.
        """

        embedding: Makeable[nn.Embedding[VocabSize, ModelDim]]
        block: TransformerBlock.Config[ModelDim, NumHeads, HiddenDim]
        num_layers: int
        lm_head: Makeable[nn.Linear[ModelDim, VocabSize]]
        block_overrides: Mapping[
            ModuleListSelector, TransformerBlock.Config[ModelDim, NumHeads, HiddenDim]
        ] = field(default_factory=dict)
        embedding_norm: Makeable[Normalization] | None = None
        final_norm: Makeable[Normalization] | None = None
        logits_transform: Makeable[TensorTransform] | None = None
        embedding_transform: Makeable[SequenceTransform[ModelDim]] | None = None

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
        block_overrides = resolve_module_list_selectors(
            selections=config.block_overrides, num_layers=config.num_layers
        )
        for layer_index, block_config in block_overrides.items():
            if block_config.attention.d_model != d_model:
                raise ValueError(
                    f"Block {layer_index} d_model ({block_config.attention.d_model}) "
                    f"must match the decoder d_model ({d_model})."
                )
        self.blocks = nn.ModuleList(
            block_overrides.get(layer_index, config.block).make()
            for layer_index in range(config.num_layers)
        )
        self.embedding_norm = (
            config.embedding_norm.make() if config.embedding_norm is not None else None
        )
        self.embedding_transform = (
            config.embedding_transform.make()
            if config.embedding_transform is not None
            else None
        )
        self.final_norm = (
            config.final_norm.make() if config.final_norm is not None else None
        )
        self.logits_transform = (
            config.logits_transform.make()
            if config.logits_transform is not None
            else None
        )

    def forward[B: IntVar, T: IntVar](
        self, token_ids: Tensor[[B, T]]
    ) -> Tensor[[B, T, V]]:
        """Return logits of shape [batch, sequence, vocabulary] for batched token IDs."""
        hidden = self.embedding(token_ids)
        if self.embedding_norm is not None:
            hidden = self.embedding_norm(hidden)
        if self.embedding_transform is not None:
            hidden = self.embedding_transform(hidden)
        hidden = self._forward_blocks(hidden=hidden, token_ids=token_ids)
        if self.final_norm is not None:
            hidden = self.final_norm(hidden)
        logits = self.lm_head(hidden)
        if self.logits_transform is not None:
            logits = self.logits_transform(logits)
        return logits

    def _forward_blocks[B: IntVar, T: IntVar](
        self, hidden: Tensor[[B, T, D]], *, token_ids: Tensor[[B, T]]
    ) -> Tensor[[B, T, D]]:
        for block in self.blocks:
            hidden = block(hidden)
        return hidden


class DecoderOnlyLMWithValueEmbeddings[V: IntVar, D: IntVar, N: IntVar, F: IntVar](
    DecoderOnlyLM[V, D, N, F]
):
    """A decoder with token-indexed value embeddings at selected layers.

    Reference: [NanoChat table construction](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L189-L192)
    and [per-layer lookup](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L499-L502).
    """

    class Config[
        VocabSize: IntVar,
        ModelDim: IntVar,
        NumHeads: IntVar,
        HiddenDim: IntVar,
    ](
        Makes[
            "DecoderOnlyLMWithValueEmbeddings[VocabSize, ModelDim, NumHeads, HiddenDim]"
        ],
        DecoderOnlyLM.Config[VocabSize, ModelDim, NumHeads, HiddenDim],
    ):
        # Token-indexed tables keyed by layer index or slice.
        value_embeddings: Mapping[
            ModuleListSelector, Makeable[nn.Embedding[VocabSize, ModelDim]]
        ] = field(default_factory=dict)

    def __init__(self, config: Config[V, D, N, F]):
        super().__init__(config)
        vocab_size, d_model = self.embedding.weight.shape
        self.value_embeddings: nn.ModuleDict[nn.Embedding[V, D]] = nn.ModuleDict()
        value_embeddings = resolve_module_list_selectors(
            selections=config.value_embeddings, num_layers=config.num_layers
        )
        for layer_index, embedding_config in value_embeddings.items():
            if not isinstance(
                self.blocks[layer_index].attention, AttentionWithGatedValueEmbeddings
            ):
                raise TypeError(
                    f"Value embedding at layer {layer_index} requires "
                    "AttentionWithGatedValueEmbeddings."
                )
            embedding = embedding_config.make()
            if embedding.weight.shape != (vocab_size, d_model):
                raise ValueError(
                    f"Value embedding at layer {layer_index} must have shape "
                    f"({vocab_size}, {d_model}), got {tuple(embedding.weight.shape)}."
                )
            self.value_embeddings[str(layer_index)] = embedding

    def _forward_blocks[B: IntVar, T: IntVar](
        self, hidden: Tensor[[B, T, D]], *, token_ids: Tensor[[B, T]]
    ) -> Tensor[[B, T, D]]:
        if not self.value_embeddings:
            return super()._forward_blocks(hidden=hidden, token_ids=token_ids)
        for layer_index, block in enumerate(self.blocks):
            hidden = self._forward_block(
                block=block, hidden=hidden, layer_index=layer_index, token_ids=token_ids
            )
        return hidden

    def _forward_block[B: IntVar, T: IntVar](
        self,
        *,
        block: TransformerBlock[D, N, F],
        hidden: Tensor[[B, T, D]],
        layer_index: int,
        token_ids: Tensor[[B, T]],
    ) -> Tensor[[B, T, D]]:
        layer_key = str(layer_index)
        value_embedding_keys = self.value_embeddings.keys()
        if layer_key not in value_embedding_keys:
            return block(hidden)
        values = self.value_embeddings[layer_key](token_ids).to(hidden.dtype)
        return block(hidden, value_embedding=values)
