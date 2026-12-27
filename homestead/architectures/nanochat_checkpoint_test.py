import os
from importlib import import_module
from pathlib import Path

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from homestead.architectures.nanochat import make_nanochat_config
from homestead.architectures.nanochat_checkpoint import convert_nanochat_state_dict


def test_convert_nanochat_state_dict_loads_with_homestead_rotary_weights():
    vocab_size, d_model, num_heads = 17, 24, 2
    model = make_nanochat_config(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=2,
        max_seq_len=16,
    ).make()
    generator = torch.Generator().manual_seed(42)

    def random_weight(*shape):
        return torch.randn(*shape, generator=generator)

    checkpoint = {
        "transformer.wte.weight": random_weight(64, d_model),
        "lm_head.weight": random_weight(64, d_model),
        "smear_gate.weight": random_weight(1, 24),
        "smear_lambda": random_weight(1),
        "resid_lambdas": random_weight(2),
        "x0_lambdas": random_weight(2),
        "backout_lambda": random_weight(1),
        "value_embeds.1.weight": random_weight(64, d_model),
        "transformer.h.1.attn.ve_gate.weight": random_weight(num_heads, 12),
    }
    for layer in range(2):
        prefix = f"transformer.h.{layer}"
        for name in ("c_q", "c_k", "c_v", "c_proj"):
            checkpoint[f"{prefix}.attn.{name}.weight"] = random_weight(d_model, d_model)
        checkpoint[f"{prefix}.mlp.c_fc.weight"] = random_weight(4 * d_model, d_model)
        checkpoint[f"{prefix}.mlp.c_proj.weight"] = random_weight(d_model, 4 * d_model)

    compiled = {f"_orig_mod.{key}": weight for key, weight in checkpoint.items()}
    model.load_state_dict(
        convert_nanochat_state_dict(compiled, model=model), strict=True
    )

    torch.testing.assert_close(
        model.embedding.weight, checkpoint["transformer.wte.weight"][:vocab_size]
    )
    torch.testing.assert_close(
        model.lm_head.weight, checkpoint["lm_head.weight"][:vocab_size]
    )
    torch.testing.assert_close(
        model.value_embeddings["1"].weight,
        checkpoint["value_embeds.1.weight"][:vocab_size],
    )

    q, k, v = model.blocks[1].attention.qkv_fused.weight.chunk(3)
    for name, weight in (("c_q", q), ("c_k", k)):
        original = checkpoint[f"transformer.h.1.attn.{name}.weight"].reshape(
            num_heads, 12, d_model
        )
        interleaved = weight.reshape_as(original)
        torch.testing.assert_close(interleaved[:, ::2], original[:, :6])
        torch.testing.assert_close(interleaved[:, 1::2], -original[:, 6:])
    torch.testing.assert_close(v, checkpoint["transformer.h.1.attn.c_v.weight"])


@pytest.fixture
def nanochat_repo() -> Path:
    path = os.environ.get("NANOCHAT_REPO")
    if not path:
        pytest.skip(
            "Set NANOCHAT_REPO to a local NanoChat checkout to test logit parity."
        )
    checkout = Path(path).expanduser().resolve()
    if not (checkout / "nanochat" / "gpt.py").is_file():
        pytest.fail(f"NanoChat checkout not found at {checkout}.")
    return checkout


@torch.no_grad()
def test_converted_checkpoint_matches_nanochat_logits(
    nanochat_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare logits with the NanoChat checkout supplied via `NANOCHAT_REPO`.

    Tested against https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd.
    """
    monkeypatch.syspath_prepend(str(nanochat_repo))
    # Use the reference's CPU SDPA path even on a host with CUDA available.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    nanochat = import_module("nanochat.gpt")
    flash_attention = import_module("nanochat.flash_attention")
    assert nanochat.__file__ is not None
    assert (
        Path(nanochat.__file__).resolve()
        == (nanochat_repo / "nanochat" / "gpt.py").resolve()
    )
    monkeypatch.setattr(nanochat, "COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr(flash_attention, "USE_FA3", False)

    vocab_size, d_model, num_heads, num_layers = 37, 32, 4, 5
    max_seq_len = 256
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        reference = nanochat.GPT(
            nanochat.GPTConfig(
                sequence_len=max_seq_len,
                vocab_size=vocab_size,
                n_layer=num_layers,
                n_head=num_heads,
                n_kv_head=num_heads,
                n_embd=d_model,
            )
        ).eval()
        reference.init_weights()
        # Enable the branches that NanoChat initializes to zero.
        reference.smear_lambda.fill_(0.35)
        reference.smear_gate.weight.normal_(std=0.1)
        reference.lm_head.weight.normal_(std=0.3)
        for block in reference.transformer.h:
            block.attn.c_proj.weight.normal_(std=0.08)
            block.mlp.c_proj.weight.normal_(std=0.08)
        # Short blocks see only 128 prior tokens, so this exercises their mask.
        tokens = torch.randint(vocab_size, (2, 137))

    checkpoint_path = tmp_path / "model_000000.pt"
    torch.save(reference.state_dict(), checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = (
        make_nanochat_config(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
        )
        .make()
        .eval()
    )
    model.load_state_dict(
        convert_nanochat_state_dict(checkpoint, model=model), strict=True
    )

    with sdpa_kernel(SDPBackend.MATH):
        torch.testing.assert_close(
            model(tokens), reference(tokens), rtol=1e-5, atol=2e-6
        )
