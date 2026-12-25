import torch
from configgle import Fig
from shape_extensions import Elements, Int, IntTuple, IntVar
from torch import Tensor, nn


class RoPE[DK: IntVar](nn.Module):
    class Config[KeyDim: IntVar](Fig):
        d_k: Int[KeyDim]
        max_seq_len: int
        theta: float

    def __init__(self, config: Config[DK]):
        super().__init__()
        if config.d_k % 2 != 0:
            raise ValueError(f"d_k ({config.d_k}) must be an even number.")

        self.config = config
        self.num_pairs = config.d_k // 2
        # [DK // 2].
        ks = torch.arange(1, self.num_pairs + 1)
        # [T].
        positions = torch.arange(config.max_seq_len)

        # [T, DK // 2].
        theta_ik = positions[:, None] / config.theta ** ((2 * ks - 2) / config.d_k)
        # [T, DK // 2].
        sin_ik = torch.sin(theta_ik)
        # [T, DK // 2].
        cos_ik = torch.cos(theta_ik)

        self.register_buffer("sin_ik", sin_ik, persistent=False)
        self.register_buffer("cos_ik", cos_ik, persistent=False)

    def forward[B: IntTuple, T: IntVar](
        self,
        x: Tensor[[*Elements[B], T, DK]],
        token_positions: Tensor[[*Elements[B], T]],
    ) -> Tensor[[*Elements[B], T, DK]]:
        """RoPE forward pass.

        Args:
            x: Input tensor with an arbitrary number of batch dimensions.
            token_positions: Tensor specifying the token positions of x along the sequence dimension.
        """
        # R_ik = [[cos(theta_ik), -sin(theta_ik)],
        #         [sin(theta_ik), cos(theta_ik)]]
        # Full rotation matrix R_i of size (d_k, d_k) where 0 represents a (2, 2) zero matrix:
        # [R_i1, 0.  , 0,    ...             0]
        # [0.  , R_i2, 0,    ...             0]
        # [0.  , 0.  , R_i3, ...             0]
        # [... , ... , ...,  ...             0]
        # [... , ... , ...,  ... R_i(d_k // 2)]
        # For every token x_i of d_k dimensions, we apply pairwise rotation matrix R_i: x_i' = R_i @ x_i.
        # See equation 15 in [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/pdf/2104.09864).

        # For every query or key vector at position i, we can group adjacent elements into pairs:
        # e.g. (index is 1-based) (q_i1, q_i2), (q_i3, q_i4), ...
        # there are self.num_pairs pairs.
        # We do matrix multiplication for every pair (column vector (a, b)) by R_ik: R_ik @ (a, b).
        # (2, 2) x (2, 1) = (2, 1) -> we can get a column vector output where
        # the top element = a*cos(theta_ik) - b*sin(theta_ik)
        # the bottom element = a*sin(theta_ik) + b*cos(theta_ik)
        # We can do these in a vectorized way and combine the results - all odd positions are a, all even positions are b.
        # [..., seq_len, num_pairs].
        a = x[..., 0::2].narrow(dim=-1, start=0, length=self.num_pairs)
        # [..., seq_len, num_pairs].
        b = x[..., 1::2]

        # [..., seq_len, num_pairs].
        sin: Tensor[[*Elements[B], T, DK // 2]] = self.sin_ik[token_positions]
        cos: Tensor[[*Elements[B], T, DK // 2]] = self.cos_ik[token_positions]

        # [..., seq_len, num_pairs].
        top_rotated = a * cos - b * sin
        bottom_rotated = a * sin + b * cos

        # [..., seq_len, num_pairs, 2].
        paired: Tensor[[*Elements[B], T, DK // 2, 2]] = torch.stack(
            [top_rotated, bottom_rotated], dim=-1
        )
        # [..., seq_len, d_k].
        x = paired.flatten(start_dim=-2)
        return x
