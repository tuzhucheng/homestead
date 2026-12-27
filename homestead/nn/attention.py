import torch
import torch.nn.functional as F
from configgle import Fig, Makeable, Makes
from einops import rearrange
from shape_extensions import Elements, Int, IntTuple, IntVar
from torch import Tensor, nn

from homestead.nn.masking import causal_sliding_window_mask
from homestead.nn.rope import RoPE
from homestead.nn.types import TensorTransform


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

    class Config[ModelDim: IntVar, NumHeads: IntVar](
        Fig["MultiHeadAttention[ModelDim, NumHeads]"]
    ):
        d_model: Int[ModelDim]
        num_heads: Int[NumHeads]
        rope: RoPE.Config[ModelDim // NumHeads] | None = None
        use_bias: bool = False
        # Applied independently to queries and keys after RoPE.
        # This can be used for QK normalization, for example.
        # Reference for QK normalization: [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/pdf/2309.14322).
        qk_transform: Makeable[TensorTransform] | None = None
        # Maximum number of preceding tokens visible to each query in causal mode.
        window_left: int | None = None

    def __init__(self, config: Config[D, N]):
        super().__init__()
        if config.d_model % config.num_heads != 0:
            raise ValueError(
                f"num_heads ({config.num_heads}) must evenly divide d_model ({config.d_model})"
            )
        if config.window_left is not None and config.window_left < 0:
            raise ValueError("window_left must be nonnegative.")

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
        self.q_transform = (
            config.qk_transform.make() if config.qk_transform is not None else None
        )
        self.k_transform = (
            config.qk_transform.make() if config.qk_transform is not None else None
        )

    def forward[B: IntTuple, T: IntVar](
        self, x: Tensor[[*Elements[B], T, D]], is_causal: bool = True
    ) -> Tensor[[*Elements[B], T, D]]:
        Q, K, V = self._project_qkv(x)
        return self._attend(Q=Q, K=K, V=V, is_causal=is_causal)

    def _project_qkv[B: IntTuple, T: IntVar](
        self, x: Tensor[[*Elements[B], T, D]]
    ) -> tuple[
        Tensor[[*Elements[B], N, T, D // N]],
        Tensor[[*Elements[B], N, T, D // N]],
        Tensor[[*Elements[B], N, T, D // N]],
    ]:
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

        return Q, K, V

    def _attend[B: IntTuple, T: IntVar](
        self,
        Q: Tensor[[*Elements[B], N, T, D // N]],
        K: Tensor[[*Elements[B], N, T, D // N]],
        V: Tensor[[*Elements[B], N, T, D // N]],
        is_causal: bool,
    ) -> Tensor[[*Elements[B], T, D]]:
        if self.rope is not None:
            positions = torch.arange(Q.shape[-2])
            # [..., N, T, H].
            Q = self.rope(x=Q, token_positions=positions)
            # [..., N, T, H].
            K = self.rope(x=K, token_positions=positions)

        if self.q_transform is not None:
            Q = self.q_transform(Q)
        if self.k_transform is not None:
            K = self.k_transform(K)

        # [... N, T, H].
        window_left = self.config.window_left
        seq_len = Q.shape[-2]
        if is_causal and window_left is not None and window_left < seq_len:
            mask = causal_sliding_window_mask(
                seq_len=seq_len, window_left=window_left, like=Q
            )
            attn = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask)
        else:
            attn = F.scaled_dot_product_attention(Q, K, V, is_causal=is_causal)
        # [... T, D].
        attn = rearrange(attn, "... n t h -> ... t (n h)", h=self.d_k)
        # [... T, D].
        out = self.out_proj(attn)
        return out


class AttentionWithGatedValueEmbeddings[D: IntVar, N: IntVar](MultiHeadAttention[D, N]):
    """Multi-head attention with NanoChat-style gated value embeddings.

    Reference: https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L81-L97.

    The broader value residual mechanism is described in [Value Residual Learning](https://arxiv.org/pdf/2410.17897).
    """

    class Config[ModelDim: IntVar, NumHeads: IntVar](
        Makes["AttentionWithGatedValueEmbeddings[ModelDim, NumHeads]"],
        MultiHeadAttention.Config[ModelDim, NumHeads],
    ):
        value_gate_channels: int
        value_gate_scale: float = 3.0

    def __init__(self, config: Config[D, N]):
        super().__init__(config)
        if not 1 <= config.value_gate_channels <= config.d_model:
            raise ValueError("value_gate_channels must be between 1 and d_model.")
        self.value_gate_scale = config.value_gate_scale
        self.value_gate = nn.Linear(
            config.value_gate_channels, config.num_heads, bias=False
        )

    def forward[B: IntTuple, T: IntVar](
        self,
        x: Tensor[[*Elements[B], T, D]],
        is_causal: bool = True,
        *,
        value_embedding: Tensor[[*Elements[B], T, D]] | None = None,
    ) -> Tensor[[*Elements[B], T, D]]:
        Q, K, V = self._project_qkv(x)
        if value_embedding is not None:
            gate_logits = self.value_gate(x[..., : self.value_gate.in_features])
            gate = self.value_gate_scale * gate_logits.sigmoid()
            gate = rearrange(gate, "... t n -> ... n t 1")
            embedding = rearrange(
                value_embedding, "... t (n h) -> ... n t h", h=self.d_k
            )
            V = V + gate * embedding
        return self._attend(Q=Q, K=K, V=V, is_causal=is_causal)
