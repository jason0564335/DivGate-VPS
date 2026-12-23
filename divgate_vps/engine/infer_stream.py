from pathlib import Path

import torch

from ..models.cbg import CausalBoundedGate, CausalStreamingSession
from ..models.mnfs import OnlineDIS
from ..models.spatial_net import SpatialPolypNet
from ..utils.compat import load_ema
from ..utils.layout import normalize


def load_weights(module, path):
    path = Path(path)
    checksum = path.with_suffix(".sha256")
    digest = checksum.read_text().split()[0] if checksum.exists() else None
    return load_ema(module, path, digest)


class StreamPredictor:
    def __init__(self, model, gate):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.session = CausalStreamingSession(gate.to(self.device).eval())
        self.flow = OnlineDIS()

    @classmethod
    def from_checkpoints(cls, spatial, cbg, device="cpu"):
        model = load_weights(SpatialPolypNet(), spatial).to(device)
        gate = load_weights(CausalBoundedGate(), cbg)
        return cls(model, gate)

    def reset(self):
        self.flow.prev = None
        self.session.reset()

    @torch.inference_mode()
    def push(self, image, key):
        if key is None or image.shape != (352, 352, 3) or image.dtype.name != "uint8":
            raise ValueError("A segment ID and a 352x352 RGB uint8 frame are required")
        inp = torch.from_numpy(image)[None]
        x = normalize(inp, self.device)
        rgb = inp.to(self.device).movedim(-1, 1).float() / 255
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            logit, _, feat = self.model(x)
            field = self.flow.update(image, key != self.session.key)
            flow = (
                None if field is None else torch.from_numpy(field)[None].to(self.device)
            )
            prob, _, _ = self.session.push(logit[:, None], feat, rgb, flow, key)
            return prob
