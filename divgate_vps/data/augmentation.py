import cv2
import numpy as np
from PIL import Image


def mild(x, r):
    if r.random() < 1 / 3:
        k = int(r.choice([5, 7]))
        m = np.zeros((k, k), np.float32)
        m[k // 2] = 1.0
        m = cv2.warpAffine(
            m, cv2.getRotationMatrix2D((k // 2, k // 2), r.uniform(0, 180), 1), (k, k)
        )
        return cv2.filter2D(x, -1, m / m.sum())
    n = x.shape[0]
    a, b = r.integers(round(0.08 * n), round(0.92 * n), size=2)
    y, z = np.ogrid[:n, :n]
    bright = r.random() < 0.5
    rad = r.uniform(8, 18) if bright else r.uniform(32, 70)
    rad *= n / 352
    mask = np.exp(-0.5 * ((y - a) ** 2 + (z - b) ** 2) / rad**2).astype("f4")[..., None]
    v = x.astype("f4")
    return (
        (v + mask * ((255 - v) * 0.6 if bright else (10 - 0.36 * v)))
        .clip(0, 255)
        .astype("u1")
    )


class EndoscopicAugmentation:
    def __init__(self, seed, step, side):
        self.side = side
        self.geo = np.random.default_rng([seed, step, 1])
        self.noise = np.random.default_rng([seed, step, 2])
        self.rotations = np.random.default_rng([seed, step, 904]).choice(
            4, 32, p=[0.5, 1 / 6, 1 / 6, 1 / 6]
        )

    def __call__(self, img, pair, labeled, j):
        rng = np.random.default_rng(int(self.geo.integers(2**31)))
        angle = rng.uniform(-10.0, 10.0)
        size = round(self.side * rng.uniform(0.9, 1.1))
        flip, vertical = rng.random(2) < 0.5

        def warp(x, label):
            interpolation = (
                Image.Resampling.NEAREST if label else Image.Resampling.BILINEAR
            )
            arr = np.array(Image.fromarray(x).resize((size, size), interpolation))
            pad = 112
            padded = np.pad(
                arr, [(pad, pad)] * 2 + ([(0, 0)] if not label else []), mode="reflect"
            )
            pic = Image.fromarray(padded).rotate(angle, resample=interpolation)
            off = (size + 2 * pad - self.side) // 2
            pic = pic.crop((off, off, off + self.side, off + self.side))
            if flip:
                pic = pic.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if vertical:
                pic = pic.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            return np.array(pic)

        x = warp(img, False)
        y = np.stack([warp(u.astype("f4"), True) for u in pair])
        if not labeled and self.noise.random() < 0.15:
            x = mild(x, self.noise)
        n = int(self.rotations[j])
        return np.rot90(x, n, (0, 1)), np.rot90(y, n, (1, 2))
