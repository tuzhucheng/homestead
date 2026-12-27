import torch
from configgle import Fig
from shape_extensions import IntTuple
from torch import Tensor, nn


class ResidualMix(nn.Module):
    """Scale the residual stream and add back the initial hidden state before a block.

    Each layer has two learned scalars. By default they decrease with depth,
    following NanoChat's initialization.

    See [NanoChat's experiment log on per-layer residual scalars](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/dev/LOG.md#2026-01-11-per-layer-residual-scalars-x0--resid-lambdas).
    Reference: https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L495-L502.
    """

    class Config(Fig["ResidualMix"]):
        """Set the initial coefficients and the total drop from first to last layer."""

        num_layers: int
        resid_init_start: float = 1.15
        resid_init_decay: float = 0.10
        x0_init_start: float = 0.20
        x0_init_decay: float = 0.15

    def __init__(self, config: Config):
        super().__init__()
        layers = range(config.num_layers)
        span = max(config.num_layers - 1, 1)
        self.resid_lambdas = nn.Parameter(
            torch.tensor(
                [
                    config.resid_init_start - config.resid_init_decay * i / span
                    for i in layers
                ]
            )
        )
        self.x0_lambdas = nn.Parameter(
            torch.tensor(
                [config.x0_init_start - config.x0_init_decay * i / span for i in layers]
            )
        )

    def forward[S: IntTuple](
        self, x: Tensor[S], *, x0: Tensor[S], layer_index: int
    ) -> Tensor[S]:
        return self.resid_lambdas[layer_index] * x + self.x0_lambdas[layer_index] * x0
