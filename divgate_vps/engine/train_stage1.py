import argparse
import math
import tempfile
from pathlib import Path

import cv2
import torch
import yaml

from ..data.dataset import SpatialBatches, Targets
from ..data.dwbp import PROTOCOLS, DWBPGenerator, read_index
from ..losses.rws_loss import RWSLoss
from ..models.spatial_net import SpatialPolypNet
from ..utils.compat import load_imagenet, sha
from ..utils.layout import normalize
from ..utils.seed import seed_all
from .ema import fit


def options(stage):
    p = argparse.ArgumentParser()
    for arg in [
        "config",
        "index",
        "root",
        "output",
        "scratch",
        "imagenet" if stage == 1 else "base",
    ]:
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--protocol", choices=PROTOCOLS, required=True)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if not torch.cuda.is_bf16_supported() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one BF16-capable device")
    args.scratch.mkdir(parents=True, exist_ok=True)
    g = DWBPGenerator(args.root, read_index(args.index), args.protocol)
    g.export(args.output)
    identity = dict(
        protocol=args.protocol,
        labels=g.labels_hash(),
        index=g.index_hash(),
        config=sha(args.config),
        seed=args.seed,
        stage=stage,
    )
    identity["cache"] = sha(args.cache / "cache.json")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = (
        torch.backends.cudnn.benchmark
    ) = True
    cv2.setNumThreads(1)
    seed_all(args.seed)
    return args, cfg, g, identity


def rate(step, peak, total):
    if step <= 500:
        return peak * step / 500
    return 1e-6 + (peak - 1e-6) * 0.5 * (
        1 + math.cos(math.pi * (step - 500) / (total - 500))
    )


def main():
    args, cfg, g, identity = options(1)
    if cfg != dict(
        size=352,
        beta=2.0,
        rot90_prob=0.5,
        ep_weight=1.2,
        deg_prob=0.15,
        scales=[288, 352, 416],
        batch_size=32,
        steps=10000,
        lr_encoder=3e-5,
        lr_head=3e-4,
        warmup=500,
        min_lr=1e-6,
        wd=0.01,
        ema=0.996,
        deep=[1.0, 0.4, 0.2],
    ):
        raise ValueError("Spatial recipe is locked")
    identity.update(pretrained=sha(args.imagenet))
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        pairs = Targets(g, args.cache).materialize(tmp)
        dataset = SpatialBatches(g, pairs, args.seed)
        net = load_imagenet(SpatialPolypNet(), args.imagenet).train().cuda()
        peaks = cfg["lr_encoder"], cfg["lr_head"]
        groups = [
            dict(params=m.parameters(), lr=top)
            for m, top in zip((net.backbone, net.decoder), peaks)
        ]
        opt = torch.optim.AdamW(groups, weight_decay=cfg["wd"], fused=True)
        loss = RWSLoss()

        def batches(start):
            return torch.utils.data.DataLoader(
                dataset,
                batch_size=None,
                sampler=range(start, len(dataset)),
                num_workers=10,
                pin_memory=True,
                persistent_workers=True,
                generator=torch.Generator().manual_seed(args.seed),
            )

        def step(batch, k):
            x, y = batch
            for group, top in zip(opt.param_groups, peaks):
                group["lr"] = rate(k, top, len(dataset))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                heads = net(normalize(x, "cuda"))
            return loss(heads, y.cuda(non_blocking=True))

        fit(net, opt, batches, step, len(dataset), args.output, identity)
