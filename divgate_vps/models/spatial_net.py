import timm
import torch.nn.functional as F
from torch import nn


def resize(t, size):
    return F.interpolate(t, size=size, mode="bilinear", align_corners=False)


class GNFPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(d, 128, 1) for d in (64, 128, 320, 512))
        self.fusion = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(128, 128, 3, padding=1, bias=False),
                nn.GroupNorm(16, 128),
                nn.GELU(),
            )
            for _ in range(4)
        )
        self.heads = nn.ModuleList(nn.Conv2d(128, 1, 1) for _ in range(3))

    def forward(self, features, shape):
        lateral = [m(x) for m, x in zip(self.lateral, features, strict=True)]
        levels = [None] * 4
        y = levels[3] = self.fusion[3](lateral[3])
        for i in (2, 1, 0):
            x = lateral[i]
            y = levels[i] = self.fusion[i](x + resize(y, x.shape[-2:]))

        def read(i):
            return resize(self.heads[i](levels[i]).float(), shape)[:, 0]

        if not self.training:
            return read(0), lateral[1], lateral[2]
        return read(0), read(1), read(2)


class SpatialPolypNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "pvt_v2_b2", pretrained=False, num_classes=0, drop_path_rate=0.1
        )
        self.decoder = GNFPN()

    def forward(self, x):
        maps = self.backbone.forward_intermediates(x, intermediates_only=True)
        return self.decoder(maps, x.shape[-2:])
