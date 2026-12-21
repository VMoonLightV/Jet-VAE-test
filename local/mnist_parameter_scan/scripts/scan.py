"""Paired 8-parameter MNIST scan. Run from any directory."""

import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path

from PIL import Image
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "latent_dim_10" / "results"
RAW = ROOT.parents[1] / "ref/data/MNIST/raw/t10k-images-idx3-ubyte.gz"
CHECKPOINT = ROOT.parent / "mnist_table_iv/models/nonjet/mnist/z10_beta0.1/model.pt"


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return data


def test_images(path):
    raw = checked_bytes(path, "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6")
    images = np.frombuffer(gzip.decompress(raw), dtype=np.uint8, offset=16).reshape(10000, 28, 28)
    # Match the training pipeline's PIL resize before converting to float.
    resized = np.stack(
        [np.asarray(Image.fromarray(x).resize((32, 32), Image.Resampling.BILINEAR)) for x in images]
    )
    return torch.from_numpy(resized)[:, None].float() / 255


LEVELS = dict(
    blur=[0.4, 0.6, 0.8, 1, 1.25, 1.5, 2, 2.5, 3],
    noise=[0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3],
    intensity=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4],
    width=[0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1],
    scale=[0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3],
    rotation=[1, 2, 3, 4, 5, 10, 15, 20, 25, 30],
    translation=[0.1, 0.2, 0.3, 0.4, 0.5, 1, 1.5, 2, 3, 4],
    shear=[0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3],
)
TARGETS = (0.010, 0.015, 0.020, 0.025)


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def prepare(images=RAW, checkpoint=CHECKPOINT):
    torch.set_num_threads(6)
    x = test_images(images)
    weights = checked_bytes(
        checkpoint, "cbf4939567284804c8eedc4412fd8a9ef6f45d83fe4514bc202771837bac51d1"
    )
    state = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)

    def encode(images):
        # Same encoder as Table IV, without running the decoder.
        def layer(op, key, a, **kwargs):
            return op(
                a, state["encoder." + key + ".weight"], state["encoder." + key + ".bias"], **kwargs
            )

        out = []
        for a in images.split(256):
            for i in (1, 2, 3):
                a = layer(F.conv2d, f"conv{i}", a, stride=2, padding=1).relu()
            a = a.flatten(1)
            for i in (1, 2):
                a = layer(F.linear, f"lin{i}", a).relu()
            out.append(layer(F.linear, "mu_logvar_gen", a).reshape(-1, 10, 2))
        return torch.cat(out).double().numpy().transpose(2, 0, 1)

    mu, base = encode(x)
    assert len(x) == 10000 and (mu.var(0) > np.exp(base).mean(0)).all()
    eig, V = np.linalg.eigh(np.cov(base.T))
    pc = V[:, -1] * np.sign(V[:, -1].sum())
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(1234))
    thick = F.max_pool2d(x, 3, 1, 1)
    thin = -F.max_pool2d(-x, 3, 1, 1)
    y, xp = torch.meshgrid(torch.arange(32.0), torch.arange(32.0), indexing="ij")
    xy = torch.stack((xp, y), -1)
    mass = x[:, 0].sum((1, 2))
    center = (x[:, 0].flatten(1) @ xy.reshape(-1, 2) / mass[:, None])[:, None, None, :]

    def transform(k, t, n):
        a = x[:n]
        if k == "blur":
            return torch.from_numpy(gaussian_filter(a.numpy(), (0, 0, t, t), mode="reflect"))
        if k == "noise":
            return (a + t * noise[:n]).clamp(0, 1)
        if k == "intensity":
            return (a * (1 + t)).clamp(0, 1)
        if k == "width":
            return torch.lerp(a, (thick if t > 0 else thin)[:n], abs(t))
        if k == "rotation":
            c, s = np.cos(np.deg2rad(t)), np.sin(np.deg2rad(t))
            mat = [[c, s], [-s, c]]
        elif k == "scale":
            mat = [[1 / (1 + t), 0], [0, 1 / (1 + t)]]
        elif k == "shear":
            mat = [[1, -t], [0, 1]]
        else:
            assert k == "translation"
            mat = [[1, 0], [0, 1]]
        # Inverse map around each digit's intensity centroid.
        mat = torch.tensor(mat, dtype=torch.float32)
        offset = center[:n] @ (torch.eye(2) - mat.T)
        if k == "translation":
            offset[..., 0] -= t
        grid = (xy @ mat.T + offset - 15.5) / 16
        return F.grid_sample(a, grid, align_corners=False, mode="bilinear", padding_mode="zeros")

    return x, encode, base, pc, transform


@torch.inference_mode()
def run(images=RAW, checkpoint=CHECKPOINT):
    OUT.mkdir(exist_ok=True, parents=True)
    x, encode, base, pc, transform = prepare(images, checkpoint)

    def rms(a):
        return (a - x[: len(a)]).square().mean().sqrt().item()

    def match(k, sign, upper, target):
        # Bracket on a subset, then refine against all 10,000 paired inputs.
        lo, hi = 0.0, upper
        assert rms(transform(k, sign * hi, 512)) > target, k
        for _ in range(15):
            mid = (lo + hi) / 2
            if rms(transform(k, sign * mid, 512)) < target:
                lo = mid
            else:
                hi = mid
        t = (lo + hi) / 2
        for _ in range(14):
            a = transform(k, sign * t, len(x))
            r = rms(a)
            if abs(r - target) < 0.00005:
                return sign * t, a
            t *= (target / r) ** (0.25 if k == "blur" else 1)
        raise ValueError((k, t, r))

    records, coords, examples = [], [], {}
    for k, levels in LEVELS.items():

        def evaluate(t, a, matched=False):
            assert a.min() >= 0 and a.max() <= 1
            d = encode(a)[1] - base if t else np.zeros_like(base)
            delta = d.mean(0)
            r = rms(a)
            avg = d.mean(1)
            m = avg.mean()
            se = avg.std(ddof=1) / np.sqrt(len(x))
            records.append(
                dict(
                    parameter=k,
                    step=t,
                    matched=int(matched),
                    rms=r,
                    delta=m,
                    lo=m - 1.96 * se,
                    hi=m + 1.96 * se,
                    geom_var_ratio=np.exp(m),
                    mean_var_ratio=np.exp(base + d).mean() / np.exp(base).mean(),
                    positive_dims=sum(delta > 0),
                    ink_ratio=a.mean().item() / x.mean().item(),
                    coherence=abs(m) / np.sqrt(np.mean(delta**2)) if t else None,
                    cosine=delta @ pc / np.linalg.norm(delta) if t else None,
                    pc1_energy=np.sum((d @ pc) ** 2) / np.sum(d * d) if t else None,
                )
            )
            coords.extend(
                dict(parameter=k, step=t, matched=int(matched), rms=r, index=j, delta=v)
                for j, v in enumerate(delta)
            )
            if not matched and abs(t) == max(levels):
                examples[k + str(int(np.sign(t)))] = a[0, 0].numpy()

        evaluate(0, x)
        for sign in [1] if k in ("blur", "noise") else [-1, 1]:
            for target in TARGETS:
                t, a = match(k, sign, max(levels), target)
                evaluate(t, a, True)
            print(k, t, rms(a), records[-1]["delta"], flush=True)
            for level in levels:
                evaluate(sign * level, transform(k, sign * level, len(x)))
    write("summary.csv", records)
    write("coordinates.csv", coords)
    np.savez(OUT / "examples.npz", original=x[0, 0].numpy(), **examples)

    from plot import plot_responses, plot_examples

    plot_responses()
    plot_examples(x[0, 0].numpy(), transform)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images", type=Path, default=RAW, help="MNIST test images in gzip-compressed IDX format"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=CHECKPOINT, help="Released z10_beta0.1 model.pt"
    )
    args = parser.parse_args()
    run(args.images, args.checkpoint)
