import torch
import torch.nn.functional as F
from configgle import Fig, Makeable
from einops import rearrange
from shape_extensions import Elements, Int, IntTuple, IntVar
from torch import Tensor, nn

from homestead.nn.rope import RoPE
from homestead.nn.types import Normalization


class MultiHeadAttention[D: IntVar, N: IntVar](nn.Module):
    """Multi-head attention layer.

    For dimension annotations, we follow the conventions of the JAX [How to Scale Your Model guide](https://jax-ml.github.io/scaling-book/transformers/#transformer-accounting).
    B = batch.
    T = sequence length.
    D = d_model, embedding dimension.
    H = attention head dimension.
    N = number of query heads.
    K = number of key / value heads.
    G = q heads per kv head = N // K.
    """

    class Config[ModelDim: IntVar, NumHeads: IntVar](Fig):
        d_model: Int[ModelDim]
        num_heads: Int[NumHeads]
        rope: RoPE.Config[ModelDim // NumHeads] | None = None
        use_bias: bool = False
        # Applied independently to queries and keys over the head dimension.
        qk_norm: Makeable[Normalization] | None = None
        qk_scale: float = 1.0

    def __init__(self, config: Config[D, N]):
        super().__init__()
        if config.d_model % config.num_heads != 0:
            raise ValueError(
                f"num_heads ({config.num_heads}) must evenly divide d_model ({config.d_model})"
            )

        self.config = config
        self.qkv_fused = nn.Linear(
            in_features=config.d_model,
            out_features=3 * config.d_model,
            bias=config.use_bias,
        )
        self.out_proj = nn.Linear(
            in_features=config.d_model,
            out_features=config.d_model,
            bias=config.use_bias,
        )
        self.d_k = self.config.d_model // self.config.num_heads

        self.rope = config.rope.make() if config.rope is not None else None
        self.q_norm = config.qk_norm.make() if config.qk_norm is not None else None
        self.k_norm = config.qk_norm.make() if config.qk_norm is not None else None

    def forward[B: IntTuple, T: IntVar](
        self, x: Tensor[[*Elements[B], T, D]], is_causal: bool = True
    ) -> Tensor[[*Elements[B], T, D]]:
        # TODO(michael): Support MQA / GQA.
        # [... T, 3*D].
        qkv_out = self.qkv_fused(x)
        # Although we can use something like torch.tensor_split, we use Tensor.narrow() to give the correct hints to pyrefly.
        # [... T, D].
        Q = qkv_out.narrow(dim=-1, start=0, length=self.config.d_model)
        # [... T, D].
        K = qkv_out.narrow(
            dim=-1, start=self.config.d_model, length=self.config.d_model
        )
        # [... T, D].
        V = qkv_out.narrow(
            dim=-1, start=2 * self.config.d_model, length=self.config.d_model
        )

        # [... N, T, H].
        Q = rearrange(
            Q,
            "... t (n h) -> ... n t h",
            h=self.d_k,
        )
        # [... N, T, H].
        K = rearrange(
            K,
            "... t (n h) -> ... n t h",
            h=self.d_k,
        )
        # [... N, T, H].
        V = rearrange(
            V,
            "... t (n h) -> ... n t h",
            h=self.d_k,
        )

        if self.rope is not None:
            positions = torch.arange(x.shape[-2])
            # [..., N, T, H].
            Q = self.rope(x=Q, token_positions=positions)
            # [..., N, T, H].
            K = self.rope(x=K, token_positions=positions)

        if self.q_norm is not None:
            Q = self.q_norm(Q)
        if self.k_norm is not None:
            K = self.k_norm(K)
        if self.config.qk_scale != 1.0:
            Q = Q * self.config.qk_scale
            K = K * self.config.qk_scale

        # [... N, T, H].
        attn = F.scaled_dot_product_attention(Q, K, V, is_causal=is_causal)
        # [... T, D].
        attn = rearrange(attn, "... n t h -> ... t (n h)", h=self.d_k)
        # [... T, D].
        out = self.out_proj(attn)
        return out
