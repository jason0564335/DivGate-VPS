from functools import lru_cache

import cv2
import torch


@lru_cache(maxsize=8)
def grid(device, h=352, w=352):
    y, x = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    return x, y


def mass_normalized_forward_splat(a, flow):
    b, c, h, w = a.shape
    if flow.shape != (b, h, w, 2):
        raise ValueError("Use native H,W pixel displacement in channel-last order")
    gx, gy = grid(a.device, h, w)
    x = flow[..., 0].float() + gx
    y = flow[..., 1].float() + gy
    i = x.floor()
    j = y.floor()
    u = x - i
    v = y - j
    idx = (j.long() * w + i.long()).flatten(1)
    weights = [(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v]
    a = torch.cat(
        (a.float(), torch.ones_like(a[:, :1], dtype=torch.float32)), 1
    ).flatten(2)
    out = torch.zeros_like(a, dtype=torch.float64)
    for (dx, dy), wt in zip(((0, 0), (1, 0), (0, 1), (1, 1)), weights):
        ok = (i >= -dx) & (j >= -dy) & (i < w - dx) & (j < h - dy)
        key = (idx + dx + w * dy).clamp(0, w * h - 1)
        contrib = a * (wt * ok).flatten(1)[:, None]
        out = out.scatter_add(2, key[:, None].expand_as(a), contrib.to(out.dtype))
    out = out.float().view(b, c + 1, h, w)
    return out[:, :-1] / out[:, -1:].clamp_min(1e-12), out[:, -1:] > 0


def dis_medium():
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


class OnlineDIS:
    def __init__(self):
        self.dis = dis_medium()
        self.prev = None

    def update(self, image, reset):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        flow = (
            None if reset or self.prev is None else self.dis.calc(self.prev, gray, None)
        )
        self.prev = gray
        return flow
