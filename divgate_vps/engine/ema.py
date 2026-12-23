import copy
import json
from pathlib import Path

import torch

from ..utils.compat import sha


def atomic(path, state):
    tmp = path.with_suffix(".part")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(model, optimizer, batches, calculate, total, out, identity):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    final = out / "ema.pt"
    resume = out / "latest.pt"
    if final.exists():
        raise FileExistsError(final)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    start = 0
    if resume.exists():
        data = torch.load(resume, map_location="cpu", weights_only=True)
        if data["identity"] != identity:
            raise ValueError("Checkpoint provenance mismatch")
        start = data["step"]
        model.load_state_dict(data["model"])
        ema.load_state_dict(data["ema"])
        optimizer.load_state_dict(data["optimizer"])
        torch.set_rng_state(data["cpu"])
        torch.cuda.set_rng_state(data["gpu"])
    live = list(model.parameters())
    shadows = list(ema.parameters())
    step = start
    with (out / "trace.jsonl").open("a", encoding="utf8") as trace:
        for step, batch in enumerate(batches(start), start + 1):
            if step > total:
                raise ValueError("Unexpected update")
            optimizer.zero_grad(set_to_none=True)
            loss = calculate(batch, step)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite objective")
            loss.backward()
            norm = torch.linalg.vector_norm(
                torch.stack(
                    torch._foreach_norm([p.grad for p in live if p.grad is not None])
                )
            )
            if not torch.isfinite(norm) or norm <= 0:
                raise FloatingPointError("Invalid gradient")
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(shadows, live, 1 - 0.996)
                for dst, src in zip(ema.buffers(), model.buffers(), strict=True):
                    dst.copy_(src)
            print(
                json.dumps(
                    dict(
                        step=step,
                        loss=loss.item(),
                        grad=norm.item(),
                        lr=[g["lr"] for g in optimizer.param_groups],
                    )
                ),
                file=trace,
            )
            if step % 250 == 0 and step < total:
                trace.flush()
                atomic(
                    resume,
                    dict(
                        identity=identity,
                        step=step,
                        model=model.state_dict(),
                        ema=ema.state_dict(),
                        optimizer=optimizer.state_dict(),
                        cpu=torch.get_rng_state(),
                        gpu=torch.cuda.get_rng_state(),
                    ),
                )
    if step != total:
        raise RuntimeError("Incomplete schedule")
    state = {k: t.cpu() for k, t in ema.state_dict().items()}
    atomic(final, state)
    checked = torch.load(final, map_location="cpu", weights_only=True)
    if not all(
        torch.isfinite(v).all() and torch.equal(checked[k], v) for k, v in state.items()
    ):
        raise RuntimeError("EMA verification failed")
    final.with_suffix(".sha256").write_text(sha(final) + "  " + final.name + "\n")
    (out / "provenance.json").write_text(
        json.dumps(
            dict(steps=step, decay=0.996, identity=identity, sha256=sha(final)),
            indent=2,
        )
    )
    resume.unlink(missing_ok=True)
