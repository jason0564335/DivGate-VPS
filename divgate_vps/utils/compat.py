import hashlib
from pathlib import Path

import torch

PREFIXES = {
    "encoder": "backbone",
    "lat": "decoder.lateral",
    "fpn": "decoder.fusion",
    "seg": "decoder.heads.0",
    "aux": "decoder.heads.1",
    "aux16": "decoder.heads.2",
    "cut": "sch",
    "gate": "eag.features",
    "gate_logit": "eag.readout",
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def translate(state):
    out = {}
    for k, v in state.items():
        root, sep, name = k.partition(".")
        new = PREFIXES.get(root, root) + sep + name
        if new in out:
            raise ValueError("Ambiguous checkpoint key")
        out[new] = v
    return out


def load_ema(model, path, digest=None):
    if digest and sha(path) != digest:
        raise ValueError("EMA digest mismatch")
    state = translate(torch.load(path, weights_only=True, map_location="cpu"))
    expected = model.state_dict()
    if set(expected) != set(state):
        raise ValueError(f"Unexpected key set {set(expected) ^ set(state)}")
    for k, x in state.items():
        if (
            x.shape != expected[k].shape
            or x.dtype != expected[k].dtype
            or not torch.isfinite(x).all()
        ):
            raise ValueError(k)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def load_imagenet(model, path):
    from timm.models.pvt_v2 import checkpoint_filter_fn

    if sha(path) != "80711cd1b37ffba12bec6c7a2a7c54efe2315ed635e6d2055fd51c3e909ede4d":
        raise ValueError("Unexpected ImageNet checkpoint")
    m = model.backbone
    sd = checkpoint_filter_fn(
        torch.load(path, map_location="cpu", weights_only=True), m
    )
    m.load_state_dict({k: sd[k] for k in m.state_dict()}, strict=True)
    return model
