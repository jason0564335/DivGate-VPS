import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..utils.compat import sha
from .augmentation import EndoscopicAugmentation
from .dwbp import checked_path


class Targets:
    def __init__(self, generator, cache):
        self.g = generator
        self.folder = Path(cache)
        file = self.folder / "cache.json"
        if sha(file) != file.with_suffix(".sha256").read_text().split()[0]:
            raise ValueError("Invalid cache")
        meta = json.loads(file.read_text())
        if (
            meta["protocol"] != generator.protocol
            or meta["index_sha256"] != generator.index_hash()
        ):
            raise ValueError("Cache protocol or training index mismatch")
        self.files = meta["files"]

    def __getitem__(self, i):
        if i in self.g.allowed:
            y = self.g.training_mask(i)
            return np.stack((y, np.ones_like(y)))
        side, d = self.g.coverage[i]
        if side == "unanchored":
            return np.zeros((2, 352, 352), np.float32)
        path = checked_path(self.folder, f"{i}.npz")
        if sha(path) != self.files[str(i)]:
            raise ValueError("Invalid target checksum")
        with np.load(path, allow_pickle=False) as z:
            q, delta = z["q_dis"].astype("f4"), z["D"].astype("f4")
        if not 0 <= q.min() <= q.max() <= 1 or not 0 <= delta.min() <= delta.max() <= 1:
            raise ValueError("Invalid probabilities")
        w = (
            np.clip(np.exp(-2.0 * delta), 0.1, 1.0)
            if side == "both"
            else np.full_like(q, 0.7 * math.exp(-0.04 * d))
        )
        return np.stack((q, w))

    def materialize(self, where):
        n = len(self.g.rows)
        path = Path(where) / "pairs.npy"
        buf = np.lib.format.open_memmap(
            path, mode="w+", dtype="f2", shape=(n, 2, 352, 352)
        )

        def store(i):
            buf[i] = self[i]

        ids = range(n)
        with ThreadPoolExecutor(8) as t:
            for _ in t.map(store, ids):
                pass
        buf.flush()
        return np.load(path, mmap_mode="r")


def spatial_schedule(g, seed):
    rng = np.random.default_rng([seed, 20])
    endpoints = np.array(sorted(g.allowed), dtype="i4")
    if not len(endpoints):
        raise ValueError("No labeled frames")
    pool = np.array(
        [
            *endpoints,
            *sorted(i for i, (s, _) in g.coverage.items() if s != "unanchored"),
        ]
    )
    if len(pool) < 32:
        raise ValueError("Fewer than 32 unique supervised frames")
    weights = np.ones(len(pool))
    weights[: len(endpoints)] = 1.2
    ids = rng.choice(pool, (10000, 32), p=weights / weights.sum()).astype("i4")
    while True:
        dup = (np.diff(np.sort(ids, axis=1), axis=1) == 0).any(1)
        if not dup.any():
            break
        ids[dup] = rng.choice(pool, (int(dup.sum()), 32), p=weights / weights.sum())
    scales = (
        np.random.default_rng([seed, 21])
        .choice([288, 352, 416], size=len(ids))
        .astype("i4")
    )
    return ids, scales


class SpatialBatches(torch.utils.data.Dataset):
    def __init__(self, g, pairs, seed):
        self.g = g
        self.pairs = pairs
        self.seed = seed
        self.ids, self.scales = spatial_schedule(g, seed)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        aug = EndoscopicAugmentation(self.seed, k, int(self.scales[k]))
        batch = [
            aug(self.g.image(int(i)), self.pairs[i], int(i) in self.g.allowed, j)
            for j, i in enumerate(self.ids[k])
        ]
        return tuple(torch.from_numpy(np.stack(part)) for part in zip(*batch))
