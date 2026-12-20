"""Tactile-only inference. The four depth streams never enter forward()."""

import torch
from torch import nn

AXIS = torch.arange(-44.0, 45.0, 2.0)
GRID = torch.cartesian_prod(AXIS, AXIS).flip(-1)  # raster order (x,y), mm
PADS = torch.cartesian_prod(*[(torch.arange(4) - 1.5) * 21.5] * 2).flip(-1)


class TactileNet(nn.Module):
    def __init__(self, variant="field"):
        super().__init__()
        self.variant = variant
        self.register_buffer("grid", GRID)
        self.register_buffer("pads", PADS)
        self.gru = nn.GRU(16, 48, batch_first=True)
        if variant == "dense":
            self.head = nn.Sequential(
                nn.Linear(48, 96), nn.SiLU(), nn.Linear(96, 3 + 15**2)
            )
        else:
            # Shared local convolution. No absolute pad ID or condition ID.
            self.conv = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.SiLU(),
            )
            self.local = nn.Sequential(
                nn.Linear(32 + 48, 48), nn.SiLU(), nn.Linear(48, 6)
            )
            self.force = nn.Linear(48, 1)

    def forward(self, x):
        # x: (batch, time, 16) baseline-subtracted counts, positive for loading
        x = x / 450.0
        if self.variant == "frame":
            x = x[:, -1:]
        _, h = self.gru(x)
        if self.variant == "dense":
            raw = self.head(h[0])
            coarse = raw[:, 3:].reshape(-1, 1, 15, 15)
            surface = nn.functional.interpolate(
                coarse, size=(45, 45), mode="bilinear", align_corners=True
            )
            return (
                nn.functional.softplus(raw[:, 0]) * 10,
                raw[:, 1:3] * 30,
                surface.flatten(1) * 5,
            )
        feats = torch.stack([x[:, -1], x.mean(1), x.amax(1)], 1)
        z = self.conv(feats.reshape(-1, 3, 4, 4)).flatten(2).transpose(1, 2)
        params = self.local(torch.cat([z, h[0][:, None].expand(-1, 16, -1)], -1))
        weights = params[..., 0].softmax(1)
        centres = self.pads + 18 * params[..., 1:3].tanh()
        widths = 3 + 27 * params[..., 3:5].sigmoid()
        compliance = 3 * params[..., 5].sigmoid()
        force = nn.functional.softplus(self.force(h[0])[:, 0]) * 10
        xy = (weights[..., None] * centres).sum(1)
        # Separable anisotropic influence functions, positive and linear at fixed state.
        d = (self.grid[:45, 0][None, None, :, None] - centres[:, :, None]) / widths[
            :, :, None
        ]
        kx, ky = (-0.5 * d.square()).exp().unbind(-1)
        amplitudes = force[:, None] * weights * compliance
        drop = (ky.transpose(1, 2) @ (kx * amplitudes[:, :, None])).flatten(1)
        return force, xy, drop
