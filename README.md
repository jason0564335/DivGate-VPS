# DivGate-VPS

**Disagreement-Weighted Pseudo-Labeling and Bounded Causal Gating for Semi-Supervised Video Polyp Segmentation**

DivGate-VPS segments a video one frame at a time. A PVTv2-B2 encoder and a 128-channel feature pyramid produce a spatial prediction. The causal bounded gate (CBG) aligns the previous prediction with the current frame using optical flow and mass-normalized forward splatting. A scene continuity head resets the state at cuts.

Training uses disagreement-weighted bidirectional propagation (DWBP) to derive soft targets from sparse annotations. The second stage freezes the spatial network and trains the gate with transient fault injection.

## Installation

Use Python 3.12 in a clean environment. Install a PyTorch 2.8.0 build for your hardware and the matching torchvision 0.23.0 build, then run this command from the repository root.

```sh
python -m pip install -e .
```

Training requires one visible CUDA GPU with BF16 support. Inference also runs on CPU. The repository contains source code only. Provide the dataset and checkpoints separately.

## Inference

Pass a video, a single image, or a directory of frames from one continuous clip. Use an empty output directory. The script reads directory entries in natural filename order and writes one binary PNG per frame.

```sh
python scripts/infer.py --spatial runs/spatial/ema.pt --cbg runs/cbg/ema.pt --input data_local/clip.mp4 --output outputs/clip
```

The model processes RGB frames at 352 × 352. The script resizes the predicted probability map to the input dimensions with bilinear interpolation and thresholds it at `p > 0.5`. Use `--device cpu` for CPU inference.

For an application that supplies frames directly, create one predictor per stream. Pass a new key for each independent clip or call `predictor.reset()` before the next clip.

```python
from divgate_vps import StreamPredictor
from divgate_vps.data.dwbp import resize_rgb

predictor = StreamPredictor.from_checkpoints(
    "runs/spatial/ema.pt", "runs/cbg/ema.pt", device="cuda"
)
for frame in rgb_frames:
    probability = predictor.push(resize_rgb(frame), key="clip_01")
```

Each frame must be an RGB uint8 NumPy array. The returned tensor has shape `[1, 1, 352, 352]`.

## Training

Place the original SUN-SEG training frames and authorized masks under `data_local/SUN-SEG`. Keep their original filenames and clip directories.

```text
data_local/SUN-SEG/
└── TrainDataset/
    ├── Frame/<clip>/<frame>.jpg
    └── GT/<clip>/<frame>.png
```

Place the ImageNet-1K initialization at `weights/pvt_v2_b2.pth`. The expected SHA-256 is `80711cd1b37ffba12bec6c7a2a7c54efe2315ed635e6d2055fd51c3e909ede4d`. Reserve at least 40 GiB of scratch space in addition to the dataset and DWBP cache.

### Prepare sparse supervision

The following command builds the frame index if it is missing, verifies the training inventory, writes the endpoint allowlist, and generates the DWBP cache. Only authorized endpoint masks can be opened. With `10pct`, each complete 20-frame block supplies its first and last masks. Propagation stops at discontinuities.

```sh
python scripts/prepare_dwbp.py --root data_local/SUN-SEG --index runs/train.json --protocol 10pct --output runs/dwbp --workers 10
```

### Train the spatial network

```sh
python scripts/train_stage1.py --config configs/stage1_spatial.yaml --root data_local/SUN-SEG --index runs/train.json --protocol 10pct --cache runs/dwbp --imagenet weights/pvt_v2_b2.pth --seed 2026 --scratch scratch --output runs/spatial
```

### Train the causal gate

```sh
python scripts/train_stage2.py --config configs/stage2_cbg.yaml --root data_local/SUN-SEG --index runs/train.json --protocol 10pct --cache runs/dwbp --base runs/spatial/ema.pt --seed 2026 --scratch scratch --output runs/cbg
```

Each stage writes `ema.pt` and `ema.sha256` after its final update. Keep the checksum beside the checkpoint. To resume an interrupted stage, repeat the same command with the same inputs and output directory.

## License

The code is available under the [MIT License](LICENSE). Dataset and pretrained checkpoint licenses apply separately.

