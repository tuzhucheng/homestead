import math

import torch

from homestead.nn.rope import RoPE


def test_rope_rotates_adjacent_pairs_at_requested_positions():
    rope = RoPE.Config(d_k=4, max_seq_len=4, theta=4.0).make()
    x = torch.tensor([1.0, 0.0, 0.0, 2.0]).expand(2, 2, 4)
    positions = torch.tensor([[3, 0], [1, 2]])

    # At position p, the two pairs rotate by p and p / 2 radians.
    def expected_at(p: int) -> list[float]:
        # angle = position / theta ** ((2 * k - 2) / d_k)
        # For first pair, k = 1, so angle = position / theta ** 0 = position
        # For second pair, k = 2, so angle = position / theta ** 0.5 = position / 2
        # A pair (a, b) after rotation by angle theta becomes (a*cos(theta) - b*sin(theta), a*sin(theta) + b*cos(theta)).
        return [
            # First pair is (1, 0).
            math.cos(p),
            math.sin(p),
            # Second pair is (0, 2).
            -2 * math.sin(p / 2),
            2 * math.cos(p / 2),
        ]

    expected = torch.tensor(
        [
            [expected_at(3), expected_at(0)],
            [expected_at(1), expected_at(2)],
        ]
    )

    torch.testing.assert_close(rope(x, positions), expected)
