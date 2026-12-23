import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image

from ..models.mnfs import dis_medium
from ..utils.compat import sha

PROTOCOLS = ("10pct", "20pct", "1_16", "1_8")
GRID = np.indices((352, 352), np.float32)[::-1].transpose(1, 2, 0).copy()
ENDPOINT_DIGEST = "03f73bfcd5f7a9fff1d5776e6f59b87ae83df62f783360dfc859b02faef122f7"


def seal(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    if path.exists() and path.read_bytes() != encoded:
        raise FileExistsError(f"Conflicting manifest {path.name}")
    path.write_bytes(encoded)
    path.with_suffix(".sha256").write_text(sha(path) + "  " + path.name + "\n")
    return sha(path)


def checked_path(root, relative):
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in relative or ":" in relative:
        raise PermissionError(relative)
    p = Path(root).resolve()
    for part in rel.parts:
        p = p / part
        if p.is_symlink():
            raise PermissionError("Symlink in data path")
    return p


def read_index(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    rows = data["rows"] if isinstance(data, dict) else data
    if len(rows) == 19544 and all(row.get("split", "Train") == "Train" for row in rows):
        order = json.loads(Path(__file__).with_name("clip_order.json").read_text())
        lookup = {key: i for i, key in enumerate(order)}
        if set(lookup) != {r["official_clip_id"] for r in rows}:
            raise PermissionError("Unexpected training clip set")
        rows = sorted(rows, key=lambda r: (lookup[r["official_clip_id"]], r["ordinal"]))
        import csv
        import io

        lines = io.StringIO(newline="")
        writer = csv.writer(lines)
        writer.writerow(["train_image", "sha256"])
        for r in rows:
            writer.writerow([r["image"], r["sha256"]])
        expected = Path(__file__).with_name("image_index.sha256").read_text().strip()
        if hashlib.sha256(lines.getvalue().encode()).hexdigest() != expected:
            raise PermissionError("Unexpected inventory")
    return rows


def resize_rgb(a, side=352):
    return np.array(Image.fromarray(a).resize((side, side), Image.Resampling.BILINEAR))


def rgb(path, digest=None):
    blob = path.read_bytes()
    if digest and hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Frame checksum mismatch {path.name}")
    x = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if x is None:
        raise ValueError(path.name)
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


class DWBPGenerator:
    def __init__(self, root, rows, protocol):
        if protocol not in PROTOCOLS:
            raise ValueError(protocol)
        self.protocol = protocol
        self.root = Path(root)
        self.rows = tuple(dict(r) for r in rows)
        clips = defaultdict(list)
        identities = set()
        for i, r in enumerate(self.rows):
            clip = r["official_clip_id"]
            fid = r["frame_id"]
            if r.get("split", "Train") != "Train" or any(
                t in clip + fid
                for t in ("/", "\\", ":", "..", "TestEasyDataset", "TestHardDataset")
            ):
                raise PermissionError("Invalid training frame")
            identity = (r["source_video_id"], fid)
            if identity in identities:
                raise ValueError("Repeated frame ID")
            identities.add(identity)
            if r["ordinal"] != len(clips[clip]):
                raise ValueError("Invalid clip ordering")
            if clips[clip]:
                first = self.rows[clips[clip][0]]
                if any(first[k] != r[k] for k in ["source_case_id", "source_video_id"]):
                    raise ValueError("Mixed clip")
            for k, folder, suffix in [
                ("image", "Frame", ".jpg"),
                ("mask", "GT", ".png"),
            ]:
                if r[k] != f"TrainDataset/{folder}/{clip}/{fid}{suffix}":
                    raise PermissionError("Invalid frame path")
            clips[clip].append(i)
        self.segments = []
        run_id = {}
        for ids in clips.values():
            prev = None
            seen = set()
            for i in ids:
                prefix, num = self.rows[i]["frame_id"].rsplit("image", 1)
                key = self.rows[i]["sha256"]
                if prev != (prefix, int(num) - 1) or key in seen:
                    self.segments.append([])
                    seen.clear()
                self.segments[-1].append(i)
                run_id[i] = len(self.segments) - 1
                prev = (prefix, int(num))
                seen.add(key)
        visible = set()
        self.blocks = []
        if protocol in ("10pct", "20pct"):
            length = 20 if protocol == "10pct" else 10
            for clip in clips.values():
                for j in range(0, len(clip), length):
                    ids = clip[j : j + length]
                    if len(ids) == length:
                        visible.update((ids[0], ids[-1]))
                    group = defaultdict(list)
                    for i in ids:
                        group[run_id[i]].append(i)
                    self.blocks.extend(group.values())
        else:
            stride = int(protocol.split("_")[1])
            for seg in self.segments:
                for j in range(0, len(seg), stride):
                    visible.add(seg[j])
                    self.blocks.append(seg[j : j + stride + 1])
        self.allowed = frozenset(visible)
        self._labels = {i: self.rows[i]["mask"] for i in visible}
        self._image_paths = tuple(r["image"] for r in self.rows)
        self.coverage = {}
        for block in self.blocks:
            left, right = block[0] in visible, block[-1] in visible
            for j, i in enumerate(block):
                if i in visible:
                    continue
                direction = (
                    "both"
                    if left and right
                    else "forward" if left else "backward" if right else "unanchored"
                )
                dist = (j if left else len(block) - 1 - j) if left != right else 0
                if i in self.coverage:
                    raise ValueError("Overlapping unlabeled intervals")
                self.coverage[i] = (direction, dist)
        if set(self.coverage) != set(range(len(self.rows))) - visible:
            raise ValueError("Gap in coverage")
        if (
            len(rows) == 19544
            and protocol == "10pct"
            and self.labels_hash() != ENDPOINT_DIGEST
        ):
            raise PermissionError("Unexpected endpoint set")

    def labels_hash(self):
        ids = sorted(
            (self.rows[i]["source_video_id"], self.rows[i]["frame_id"])
            for i in self.allowed
        )
        return hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()

    def manifest(self):
        return dict(
            protocol=self.protocol,
            frames=len(self.rows),
            cases=len({r["source_case_id"] for r in self.rows}),
            segments=len(self.segments),
            visible=len(self.allowed),
            labels_sha256=self.labels_hash(),
            coverage=dict(Counter(side for side, _ in self.coverage.values())),
            endpoints=[self._labels[i] for i in sorted(self.allowed)],
        )

    def export(self, directory):
        return seal(Path(directory) / (self.protocol + ".json"), self.manifest())

    def training_mask(self, i):
        if type(i) is not int or i not in self.allowed:
            raise PermissionError("Not a supervised endpoint")
        with Image.open(checked_path(self.root, self._labels[i])) as im:
            return (
                np.array(im.convert("L").resize((352, 352), Image.Resampling.NEAREST))
                > 127
            ).astype("f4")

    def image(self, i):
        return rgb(
            checked_path(self.root, self._image_paths[i]), self.rows[i]["sha256"]
        )

    def _generate(self, ids, folder):
        left, right = ids[0] in self.allowed, ids[-1] in self.allowed
        steps = range(int(left), len(ids) - int(right))
        if not steps or not (left or right):
            return []
        gray = [
            cv2.cvtColor(resize_rgb(self.image(i)), cv2.COLOR_RGB2GRAY) for i in ids
        ]
        dis = dis_medium()
        ff = [dis.calc(x, y, None) for x, y in zip(gray, gray[1:])]
        bb = [dis.calc(y, x, None) for x, y in zip(gray, gray[1:])]

        def propagate(back):
            m = self.training_mask(ids[-1 if back else 0])
            out = {}
            for k in reversed(steps) if back else steps:
                m = cv2.remap(
                    m,
                    GRID + (ff[k] if back else bb[k - 1]),
                    None,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                )
                out[k] = m
            return out

        f = propagate(False) if left else {}
        b = propagate(True) if right else {}
        records = []
        for k in steps:
            if left and right:
                w = np.float32(math.cos(math.pi * k / (2 * (len(ids) - 1))) ** 2)
                q = np.clip(w * f[k] + (1 - w) * b[k], 0.0, 1.0)
                d = np.abs(f[k] - b[k])
            else:
                q = f[k] if left else b[k]
                d = np.zeros_like(q)
            if not (np.isfinite(q).all() and np.isfinite(d).all()):
                raise ValueError("Invalid DIS")
            i = ids[k]
            path = folder / f"{i}.npz"
            if i in self.allowed:
                raise PermissionError("Supervised target in DIS")
            with path.with_suffix(".part").open("wb") as file:
                np.savez_compressed(file, q_dis=q.astype("f2"), D=d.astype("f2"))
            path.with_suffix(".part").replace(path)
            records.append((i, sha(path)))
        return records

    def generate(self, directory, workers=10):
        folder = Path(directory)
        self.export(folder)
        if (folder / "cache.json").exists():
            raise FileExistsError("Cache already sealed")
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(workers) as pool:
            data = {
                str(i): h
                for chunk in pool.map(lambda b: self._generate(b, folder), self.blocks)
                for i, h in chunk
            }
        if set(data) != {
            str(i) for i, (s, _) in self.coverage.items() if s != "unanchored"
        }:
            raise ValueError("Missing DIS frames")
        return seal(
            folder / "cache.json",
            dict(protocol=self.protocol, index_sha256=self.index_hash(), files=data),
        )

    def index_hash(self):
        return hashlib.sha256(
            json.dumps([(r["image"], r["sha256"]) for r in self.rows]).encode()
        ).hexdigest()
