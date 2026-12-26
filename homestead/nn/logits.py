import math

from configgle import Fig
from shape_extensions import IntTuple
from torch import Tensor, nn


class LogitSoftCap(nn.Module):
    """Smoothly limit logits to ±cap using tanh in FP32.

    See logit soft-capping in [Gemma 2: Improving Open Language Models at a Practical Size sec 2](https://arxiv.org/pdf/2408.00118#page=2).
    Reference: https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L511-L515.
    """

    class Config(Fig["LogitSoftCap"]):
        cap: float

    def __init__(self, config: Config):
        super().__init__()
        if not math.isfinite(config.cap) or config.cap <= 0:
            raise ValueError("Logit soft cap must be positive and finite.")
        self.cap = config.cap

    def forward[S: IntTuple](self, logits: Tensor[S], /) -> Tensor[S]:
        return self.cap * (logits.float() / self.cap).tanh()
