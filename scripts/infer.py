import argparse
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from PIL import Image

from divgate_vps import StreamPredictor
from divgate_vps.data.dwbp import resize_rgb, rgb
from divgate_vps.data.index import natural_key

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def frames(source):
    if source.is_dir():
        items = sorted(
            (
                p
                for p in source.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_TYPES
            ),
            key=lambda p: natural_key(p.name),
        )
        if not items or len({p.stem.casefold() for p in items}) != len(items):
            raise ValueError("Use a nonempty frame directory with unique file stems")
        for path in items:
            yield path.stem, rgb(path)
    elif source.suffix.lower() in IMAGE_TYPES:
        yield source.stem, rgb(source)
    else:
        reader = cv2.VideoCapture(str(source))
        n = 0
        try:
            while True:
                ok, frame = reader.read()
                if not ok:
                    break
                yield f"{n:06d}", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                n += 1
            if not n:
                raise ValueError(f"Cannot decode video {source}")
        finally:
            reader.release()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for name in ("spatial", "cbg", "input", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use an empty output directory")
    predictor = StreamPredictor.from_checkpoints(args.spatial, args.cbg, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    for name, frame in frames(args.input):
        probability = predictor.push(resize_rgb(frame), key=args.input)
        probability = F.interpolate(
            probability.float(),
            size=frame.shape[:2],
            mode="bilinear",
            align_corners=False,
        )
        mask = (probability[0, 0] > 0.5).byte().cpu().numpy() * 255
        Image.fromarray(mask).save(args.output / f"{name}.png")
        count += 1
    print(f"Saved {count} masks to {args.output}")


if __name__ == "__main__":
    main()
