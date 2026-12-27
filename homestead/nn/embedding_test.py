import torch

from homestead.nn.embedding import EmbeddingSmear


@torch.no_grad()
def test_embedding_smear_mixes_only_the_previous_token():
    smear = EmbeddingSmear.Config(d_model=2, gate_channels=1).make()
    smear.gate.weight.fill_(1.0)
    smear.mix_scale.fill_(0.5)
    x = torch.tensor([[[0.0, 2.0], [1.0, 4.0], [-1.0, 8.0]]])
    # The gate reads the first coordinate of each token with a predecessor: 1.0 and -1.0.
    # The mix scale of 0.5 sets how much of the previous embedding each gate can add.
    weights = 0.5 * torch.tensor([1.0, -1.0]).sigmoid()
    expected = x.clone()
    expected[0, 1] += weights[0] * x[0, 0]
    expected[0, 2] += weights[1] * x[0, 1]

    torch.testing.assert_close(smear(x), expected)
    torch.testing.assert_close(smear(x[:, :1]), x[:, :1])
