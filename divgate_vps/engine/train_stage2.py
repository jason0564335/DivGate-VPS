import math
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from ..data.dataset import Targets
from ..data.dwbp import resize_rgb
from ..losses.rws_loss import RWSLoss, continuity_loss
from ..models.cbg import CausalBoundedGate
from ..models.mnfs import dis_medium
from ..models.spatial_net import SpatialPolypNet
from ..utils.compat import load_ema, sha
from ..utils.layout import normalize
from .ema import fit
from .tfi import TransientFaultInjector
from .train_stage1 import options


def schedule(g, seed):
    windows = [s[j : j + 16] for s in g.segments for j in range(len(s) - 15)]
    if len({g.rows[s[0]]["source_case_id"] for s in windows}) < 2:
        raise ValueError("Need two cases with valid windows")
    rng = np.random.default_rng(seed)
    seq = np.concatenate(
        [rng.permutation(len(windows)) for _ in range(math.ceil(10000 / len(windows)))]
    )[:10000]
    ids = []
    cuts = []
    for j, item in zip(seq, rng.integers(0, 2**31, size=len(seq))):
        s = windows[j]
        p = np.random.default_rng([int(item), 2281])
        cut = -1
        if p.random() < 0.3:
            cut = int(p.integers(2, 15))
            while True:
                donor = windows[p.integers(len(windows))]
                if all(
                    g.rows[donor[0]][k] != g.rows[s[0]][k]
                    for k in ("source_case_id", "source_video_id")
                ):
                    break
            s = s[:cut] + donor[cut:]
        ids.append(s)
        cuts.append(cut)
    links = {}
    keys = np.array(
        [[links.setdefault((i, j), len(links)) for i, j in zip(s, s[1:])] for s in ids],
        dtype="i4",
    )
    noise = np.zeros(keys.size, "u1")
    noise[: int(keys.size * 0.15)] = 1
    noise[-int(keys.size * 0.15) :] = 2
    np.random.default_rng(seed + 509).shuffle(noise)
    return (
        np.array(ids, "i4"),
        np.array(cuts, "i4"),
        keys,
        noise.reshape(keys.shape),
        list(links),
    )


def precompute(g, base, folder, links):
    n = len(g.rows)

    def mem(name, shape, dtype="f2"):
        return np.lib.format.open_memmap(
            Path(folder) / (name + ".npy"), mode="w+", dtype=dtype, shape=shape
        )

    x = mem("rgb", (n, 352, 352, 3), "u1")
    gray = np.empty((n, 352, 352), "u1")

    def load(i):
        x[i] = resize_rgb(g.image(i))
        gray[i] = cv2.cvtColor(x[i], cv2.COLOR_RGB2GRAY)

    with ThreadPoolExecutor(8) as pool:
        for _ in pool.map(load, range(n)):
            pass
    flow = mem("flow", (len(links), 352, 352, 2))
    z = mem("logits", (n, 1, 352, 352))
    f4 = mem("features", (n, 128, 22, 22))

    def compute(k):
        d = dis_medium()
        for i in range(k, len(links), 10):
            left, right = links[i]
            flow[i] = d.calc(gray[left], gray[right], None)

    with ThreadPoolExecutor(10) as pool:
        jobs = [pool.submit(compute, k) for k in range(10)]
        net = load_ema(
            SpatialPolypNet(), base, base.with_suffix(".sha256").read_text().split()[0]
        ).cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for j in range(0, n, 32):
                sl = slice(j, j + 32)
                pred, _, v = net(normalize(torch.from_numpy(x[sl]), "cuda"))
                z[sl] = pred[:, None].half().cpu().numpy()
                f4[sl] = v.half().cpu().numpy()
        for job in jobs:
            job.result()
    return z, f4, x, flow


def main():
    args, cfg, g, identity = options(2)
    if cfg != dict(
        in_channels=7,
        alpha_max=0.95,
        tau_cut=0.30,
        lambda_cut=0.5,
        fp_noise=0.15,
        fn_noise=0.15,
        clip_len=16,
        batch_size=4,
        steps=2500,
        ema=0.996,
        warmup=200,
        lr=0.0003,
        wd=0.01,
        cut_prob=0.30,
    ):
        raise ValueError("CBG recipe is locked")
    identity["base"] = sha(args.base)
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        pairs = Targets(g, args.cache).materialize(tmp)
        ids, cuts, keys, noise, links = schedule(g, args.seed)
        z, f4, x, flow = precompute(g, args.base, tmp, links)
        rate = (cuts >= 0).sum() / keys.size
        model = CausalBoundedGate().cuda().train()
        opt = torch.optim.AdamW(
            model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"], fused=True
        )
        inject = TransientFaultInjector()
        loss = RWSLoss()

        def fetch(j):
            b = slice(j * 4, (j + 1) * 4)
            cont = (np.arange(1, 16)[None] != cuts[b, None]).astype("f4")
            vals = [v[ids[b]] for v in [z, f4, x, pairs]] + [
                flow[keys[b]],
                cont,
                noise[b],
            ]
            return [torch.from_numpy(v).pin_memory() for v in vals]

        def batches(start):
            with ThreadPoolExecutor(3) as pool:
                pending = deque()
                for i in range(start, 2500):
                    pending.append(pool.submit(fetch, i))
                    if len(pending) >= 4:
                        yield pending.popleft().result()
                for job in pending:
                    yield job.result()

        def step(batch, k):
            logits, features, images, pair, field, cont, kind = [
                u.cuda(non_blocking=True) for u in batch
            ]
            opt.param_groups[0]["lr"] = 0.0003 * (
                k / 200 if k <= 200 else 0.5 * (1 + np.cos(np.pi * (k - 200) / 2300))
            )
            noisy = inject(logits.float(), kind)
            prev = None
            outputs = []
            scores = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rgb = images.movedim(-1, 2).float() / 255
                for t in range(16):
                    prev, sc, _ = model(
                        noisy[:, t],
                        features[:, t],
                        rgb[:, t],
                        prev,
                        field[:, t - 1] if t else None,
                        (cont[:, t - 1] == 0) if t else None,
                    )
                    outputs.append(prev.prob)
                    if t:
                        scores.append(sc)
            return loss(torch.stack(outputs, 1), pair, temporal=True) + cfg[
                "lambda_cut"
            ] * continuity_loss(torch.stack(scores, 1), cont, rate)

        fit(model, opt, batches, step, cfg["steps"], args.output, identity)
