import torch

from ..models.mnfs import grid


class TransientFaultInjector:
    def __call__(self, z, kind):
        b, t = z.shape[:2]
        z0 = z[:, :1]
        u = z[:, 1:].flatten(0, 1).float()
        k = kind.reshape(-1, 1, 1, 1)
        rnd = torch.rand_like(u)
        pos = rnd.masked_fill(u > 0, -1).flatten(1).argmax(1)
        mag = u.flatten(1).gather(1, pos[:, None]).view(-1, 1, 1, 1)
        cx = (pos % 352).view(-1, 1, 1, 1)
        cy = (pos // 352).view(-1, 1, 1, 1)
        radius = 12 + 26 * torch.rand_like(mag)
        xx, yy = grid(u.device)
        bump = (6.0 - mag).clamp(0, 30) * torch.exp(
            -0.5
            * ((xx - cx).float().square() + (yy - cy).float().square())
            / radius.square()
        )
        fp = u + bump * (mag <= 0)
        fn = u - (u.relu() + 6) * u.sigmoid()
        noisy = torch.where(k == 1, fp, torch.where(k == 2, fn, u))
        return torch.cat((z0, noisy.unflatten(0, (b, t - 1))), 1)
