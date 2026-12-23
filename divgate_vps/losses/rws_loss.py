import torch
from torch import nn
from torch.nn import functional as F


class RWSLoss(nn.Module):
    def forward(self, heads, pair, *, temporal=False):
        if temporal:
            use = pair[:, :, 1].flatten(2).sum(-1) > 0
            if not use.any():
                return heads.sum() * 0
            heads = [heads[use][:, 0]]
            pair = pair[use]
        y, w = pair[:, 0].float(), pair[:, 1].float()
        boundary = 1 + 5 * (F.avg_pool2d(y[:, None], 31, 1, 15)[:, 0] - y).abs()
        actual = boundary * w
        den = boundary.sum((-2, -1))
        mass = actual.sum((-2, -1)) / den

        def per_image(z):
            if temporal:
                p = z.float()
                bce = (
                    F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y, reduction="none")
                    * actual
                ).sum((-2, -1)) / den
            else:
                raw = F.binary_cross_entropy_with_logits(z.float(), y, reduction="none")
                bce = (raw * w).mean((-2, -1))
                p = z.float().sigmoid()
            inter = (p * y * actual).sum((-2, -1))
            union = ((p + y) * actual).sum((-2, -1)) - inter
            return bce + mass * (1 - (inter + 1) / (union + 1))

        weights = (1.0,) if temporal else (1.0, 0.4, 0.2)
        return sum(a * per_image(h) for h, a in zip(heads, weights, strict=True)).mean()


def continuity_loss(logits, cont, cut_rate):
    bce = F.binary_cross_entropy_with_logits(
        logits.float(), cont.float(), reduction="none"
    )
    return (bce * torch.where(cont.bool(), 0.5 / (1 - cut_rate), 0.5 / cut_rate)).mean()
