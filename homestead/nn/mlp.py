from typing import Protocol

from configgle import Fig, Makeable
from shape_extensions import Elements, Int, IntTuple, IntVar
from torch import Tensor, nn


class Activation(Protocol):
    def __call__[S: IntTuple](
        self, x: Tensor[[*Elements[S]]]
    ) -> Tensor[[*Elements[S]]]: ...


class MLP[D: IntVar, F: IntVar](nn.Module):
    class Config[ModelDim: IntVar, HiddenDim: IntVar](Fig["MLP[ModelDim, HiddenDim]"]):
        """Configuration for feed-forward network.

        Attributes:
            d_model: Input dimension.
            d_ff: Number of hidden dimensions.
            activation_fn: Activation function.
            use_glu: Whether to use a Gated Linear Units (GLU) variant. See [GLU Variants Improve Transformer](https://arxiv.org/pdf/2002.05202).
                If False, we return linear2(activation_fn(linear1(x))).
                If True, we return linear2(activation_fn(linear1(x)) * linear3(x))
            use_bias: Whether to use bias in the linear layers.
        """

        d_model: Int[ModelDim]
        d_ff: Int[HiddenDim]
        activation_fn: Makeable[Activation]
        use_glu: bool = False
        use_bias: bool = False

    def __init__(self, config: Config[D, F]):
        super().__init__()
        self.config = config

        self.activation_fn = config.activation_fn.make()
        self.linear1 = nn.Linear(config.d_model, config.d_ff, bias=config.use_bias)
        self.linear2 = nn.Linear(config.d_ff, config.d_model, bias=config.use_bias)

        if config.use_glu:
            # linear3 corresponds with V in equation 6 of https://arxiv.org/pdf/2002.05202.
            self.linear3 = nn.Linear(config.d_model, config.d_ff, bias=config.use_bias)

    def forward[B: IntTuple](
        self, x: Tensor[[*Elements[B], D]]
    ) -> Tensor[[*Elements[B], D]]:
        hidden = self.activation_fn(self.linear1(x))
        if self.config.use_glu:
            hidden = hidden * self.linear3(x)
        return self.linear2(hidden)
