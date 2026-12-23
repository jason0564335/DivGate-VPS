import json
import re
from pathlib import Path

from ..utils.compat import sha
from .dwbp import checked_path, read_index


def natural_key(name):
    return tuple(int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", name))


def build_index(root, output):
    root = Path(root)
    output = Path(output)
    clips = json.loads(Path(__file__).with_name("clip_order.json").read_text())
    rows = []
    for clip in clips:
        folder = checked_path(root, f"TrainDataset/Frame/{clip}")
        case = clip.split("_")[0]
        names = sorted(
            (p.stem for p in folder.glob("*.jpg") if not p.name.startswith(".")),
            key=natural_key,
        )
        if not names:
            raise FileNotFoundError(folder)
        for ordinal, frame in enumerate(names):
            image = f"TrainDataset/Frame/{clip}/{frame}.jpg"
            rows.append(
                dict(
                    split="Train",
                    source_case_id=case,
                    source_video_id=f"SUN-Positive/{case}",
                    official_clip_id=clip,
                    frame_id=frame,
                    ordinal=ordinal,
                    image=image,
                    mask=f"TrainDataset/GT/{clip}/{frame}.png",
                    sha256=sha(checked_path(root, image)),
                )
            )
    if len(rows) != 19544:
        raise ValueError(f"Expected 19544 SUN-SEG training frames, found {len(rows)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(rows, stream, ensure_ascii=False)
    try:
        read_index(output)
    except Exception:
        output.unlink()
        raise
