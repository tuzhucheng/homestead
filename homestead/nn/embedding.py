import torch
from configgle import Fig
from shape_extensions import Int, IntVar
from torch import Tensor, nn


class EmbeddingSmear[D: IntVar](nn.Module):
    """Mix the previous token's embedding into the current one using a learned gate.

    This gives the first transformer block direct access to one token of local context.
    The gate reads the current embedding to decide how much of the previous embedding to mix in.
    The design was motivated by attention heads that consistently looked one token back.

    See the [original embedding smear in modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt/pull/130).
    Reference: https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L475-L480.
    """

    class Config[ModelDim: IntVar](Fig["EmbeddingSmear[ModelDim]"]):
        d_model: Int[ModelDim]
        gate_channels: int

    def __init__(self, config: Config[D]):
        super().__init__()
        if not 1 <= config.gate_channels <= config.d_model:
            raise ValueError(
                f"gate_channels {config.gate_channels} must be between 1 and d_model."
            )
        self.gate = nn.Linear(config.gate_channels, 1, bias=False)
        nn.init.uniform_(self.gate.weight, 0.0, 0.02)
        self.mix_scale = nn.Parameter(torch.zeros(1))

    def forward[B: IntVar, T: IntVar](self, x: Tensor[[B, T, D]]) -> Tensor[[B, T, D]]:
        gate_logits = self.gate(x[:, 1:, : self.gate.in_features])
        gate = self.mix_scale.to(x.dtype) * gate_logits.sigmoid()
        return torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
