from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .mnfs import mass_normalized_forward_splat


class State(NamedTuple):
    prob: torch.Tensor
    f4: torch.Tensor
    rgb: torch.Tensor


class SceneContinuityHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Linear(68, 1)

    def forward(self, x, prev):
        cos = F.cosine_similarity(x.float(), prev.float(), dim=1)
        feat = self.conv(cos[:, None]).float().flatten(2)
        a = cos.flatten(1)
        stats = torch.stack(
            [a.mean(1), a.std(1, unbiased=False), a.amin(1), a.amax(1)], 1
        )
        return (
            self.head(torch.cat((feat.mean(2), feat.amax(2), stats), 1))
            .flatten()
            .float()
        )


def entropy(p):
    return -(p * p.clamp_min(1e-7).log() + (1 - p) * (1 - p).clamp_min(1e-7).log())


class EntropyAwareGate(nn.Module):
    def __init__(self):
        super().__init__()

        def conv(cin):
            return nn.Sequential(
                nn.Conv2d(cin, 64, 3, padding=1, bias=False),
                nn.GroupNorm(16, 64),
                nn.SiLU(),
            )

        self.features = nn.Sequential(conv(7), conv(64), conv(64))
        self.readout = nn.Conv2d(64, 1, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.constant_(self.readout.bias, 1.35)

    def forward(self, p, pw, photo, valid):
        cues = torch.cat(
            (p, pw, (p - pw).abs(), entropy(p), entropy(pw), photo, valid.float()), 1
        )
        h = self.features(F.avg_pool2d(cues, 8))
        return F.interpolate(
            self.readout(h).float(),
            size=p.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).sigmoid()


class CausalBoundedGate(nn.Module):
    alpha_max = 0.95
    tau_cut = 0.30

    def __init__(self):
        super().__init__()
        self.sch = SceneContinuityHead()
        self.eag = EntropyAwareGate()
        nn.init.zeros_(self.sch.head.weight)
        nn.init.zeros_(self.sch.head.bias)

    def forward(self, z, f4, rgb, prev, flow, cut=None):
        p = z.float().sigmoid()
        if prev is None:
            return State(p, f4, rgb), None, None
        score = self.sch(f4, prev.f4)
        s = score.sigmoid()
        reset = (s < self.tau_cut) if cut is None else cut
        warped, valid = mass_normalized_forward_splat(
            torch.cat((prev.prob, prev.rgb), 1), flow
        )
        valid = valid & ~reset[:, None, None, None]
        pw = torch.where(valid, warped[:, :1].clamp(0, 1), p)
        photo = (rgb - warped[:, 1:]).abs().mean(1, keepdim=True)
        gate = self.eag(p, pw, photo, valid)
        alpha = self.alpha_max * s[:, None, None, None] * valid * gate
        return State(torch.lerp(p, pw, alpha), f4, rgb), score, alpha


class CausalStreamingSession:
    def __init__(self, gate):
        self.gate = gate
        self.reset()

    def reset(self):
        self.key = None
        self.prev = None

    def push(self, z, f4, rgb, flow, key):
        if key is None:
            raise ValueError("Segment key is required")
        if key != self.key:
            self.reset()
        self.key = key
        self.prev, score, alpha = self.gate(z, f4, rgb, self.prev, flow)
        return self.prev.prob, score, alpha
