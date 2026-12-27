import torch

from homestead.nn.residual import ResidualMix


@torch.no_grad()
def test_residual_mix_uses_the_selected_layers_coefficients():
    mix = ResidualMix.Config(
        num_layers=3,
        resid_init_start=1.4,
        resid_init_decay=0.4,
        x0_init_start=0.3,
        x0_init_decay=0.2,
    ).make()
    x = torch.tensor([[[2.0, -3.0], [4.0, 5.0]]])
    x0 = torch.tensor([[[1.0, 2.0], [-2.0, 0.0]]])

    torch.testing.assert_close(mix(x, x0=x0, layer_index=0), 1.4 * x + 0.3 * x0)
    torch.testing.assert_close(mix(x, x0=x0, layer_index=1), 1.2 * x + 0.2 * x0)
    torch.testing.assert_close(mix(x, x0=x0, layer_index=2), x + 0.1 * x0)
