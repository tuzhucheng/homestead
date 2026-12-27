import torch
from shape_extensions import Int, IntVar
from torch import Tensor


def causal_sliding_window_mask[T: IntVar](
    *, seq_len: Int[T], window_left: int, like: Tensor
) -> Tensor[[T, T]]:
    """Build an additive mask in the dtype and on the device of `like`.

    Each query can see itself and up to `window_left` preceding keys.
    """
    if window_left < 0:
        raise ValueError("window_left must be nonnegative.")

    visible = like.new_ones((seq_len, seq_len), dtype=torch.bool)
    visible.tril_().triu_(diagonal=-window_left)
    mask = like.new_full((seq_len, seq_len), -torch.inf)
    return mask.masked_fill_(visible, 0.0)
