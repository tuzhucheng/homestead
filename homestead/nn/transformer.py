from typing import Protocol

from configgle import Fig, Makeable
from shape_extensions import IntTuple, IntVar
from torch import Tensor, nn

from homestead.nn.attention import MultiHeadAttention
from homestead.nn.mlp import MLP


class Normalization(Protocol):
    def __call__[S: IntTuple](self, x: Tensor[S], /) -> Tensor[S]: ...


class TransformerBlock[D: IntVar, N: IntVar, F: IntVar](nn.Module):
    """Transformer block.

    For dimension annotations, we follow the conventions of the JAX [How to Scale Your Model guide](https://jax-ml.github.io/scaling-book/transformers/#transformer-accounting).
        B = batch.
        T = sequence length.
        D = d_model, embedding dimension.
        F = MLP hidden dimension.
        N = number of query heads.
    """

    class Config[ModelDim: IntVar, NumHeads: IntVar, HiddenDim: IntVar](Fig):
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

    def forward[B: IntVar, T: IntVar](self, x: Tensor[[B, T, D]]) -> Tensor[[B, T, D]]:
        # Currently just support pre-norm transformer.
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
