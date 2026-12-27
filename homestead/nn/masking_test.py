import torch

from homestead.nn.masking import causal_sliding_window_mask


def test_causal_sliding_window_mask():
    mask = causal_sliding_window_mask(
        seq_len=4, window_left=1, like=torch.empty((), dtype=torch.bfloat16)
    )
    blocked = -torch.inf
    expected = torch.tensor(
        [
            [0, blocked, blocked, blocked],
            [0, 0, blocked, blocked],
            [blocked, 0, 0, blocked],
            [blocked, blocked, 0, 0],
        ],
        dtype=torch.bfloat16,
    )

    torch.testing.assert_close(mask, expected)
