#!/usr/bin/env python3
"""Measure per-material linear lighting in an opt-in surface.bin capture."""
import argparse
from pathlib import Path
import struct

import numpy as np


HEADER = struct.Struct("<6I2f")
PIXEL = np.dtype([
    ("material", "u1", 4), ("base", "u1", 4), ("normal", "<f2", 2),
    ("depth", "<f4"), ("lighting", "<f2", 6), ("auxiliary", "u1", 4)
])


def load(folder):
    file = folder / "surface.bin"
    with file.open("rb") as src:
        grid_w, grid_h, mode, frame, w, h, exposure, far = HEADER.unpack(src.read(HEADER.size))
    if (grid_w, grid_h) != (min(w, 1920), min(h, 1080)) or not grid_w * grid_h:
        raise ValueError(f"Bad sample grid in {file}")
    if file.stat().st_size != HEADER.size + grid_w * grid_h * PIXEL.itemsize:
        raise ValueError(f"Bad record count in {file}")
    if not (np.isfinite(exposure) and np.isfinite(far) and exposure > 0 and far > 0):
        raise ValueError(f"Invalid exposure or depth in {file}")
    with (folder / "trace.txt").open() as trace:
        if trace.readline().strip() != f"frame {frame}":
            raise ValueError(f"Surface data does not belong to this capture in {folder}")
    data = np.memmap(file, dtype=PIXEL, mode="r", offset=HEADER.size, shape=(grid_h, grid_w))
    return data, (w, h), mode, frame, exposure, far


def facing_groups(encoded):
    """Split by the horizontal component of the view-space card normal."""
    # Mirror decodeNormal in shaders/view.hlsli. These are surface
    # normals, distinct from the strand axes in the auxiliary attachment.
    if not np.all(np.isfinite(encoded)):
        raise ValueError("Nonfinite surface normal")
    s = (2 * encoded.astype(np.float32) - 1) * 1.7777
    nx = 2 * s[:, 0] / (1 + np.sum(s * s, axis=1))
    return (("left", nx < -.25), ("middle", np.abs(nx) <= .25), ("right", nx > .25))


def report(folder, kind=5, bounds=None, light=False, scatter=None, by_facing=False):
    if scatter is not None and (kind != 5 or not 0 <= scatter <= 255):
        raise ValueError("Scatter must be a byte from a class 5 hair material")
    data, (w, h), mode, frame, exposure, far = load(folder)
    if bounds:
        x0, y0, x1, y1 = bounds
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Bounds must lie inside the source image")
        def select(n, full, a, b):
            centers = np.floor((np.arange(n) + .5) * full / n)
            return slice(*np.searchsorted(centers, [a, b]))
        data = data[select(data.shape[0], h, y0, y1), select(data.shape[1], w, x0, x1)]
    visible = (data["depth"] > 0) & (data["depth"] < 0.99999)
    tags = data["material"][..., 3] & 7
    mask = visible & (tags == kind)
    if light:
        mask &= data["base"][..., 0] > 161  # linear red > 0.4
    if scatter is not None:
        mask &= data["material"][..., 2] == scatter
    samples = data[mask]
    print(f"{folder.name} mode={mode} frame={frame} {w}x{h} exposure={exposure:.4g} "
          f"class={kind} samples={len(samples)}")
    if len(samples) == 0:
        return
    lighting = samples["lighting"].astype(np.float32)
    if not np.all(np.isfinite(lighting)) or np.min(lighting) < 0:
        raise ValueError("Lighting includes negative or nonfinite values")
    def stats(name, a):
        values = np.percentile(a, [10, 50, 90, 99])
        print(name, " ".join(f"{v:.4g}" for v in values))
    # Report the linear luminance before the tone mapper. Unpack the
    # square-root encoding only used for the material diagnostic.
    base = np.square(samples["base"][:, :3].astype(np.float32) / 255)
    luma = np.array([.2126, .7152, .0722], dtype=np.float32)
    d, s = lighting[:, :3] @ luma, lighting[:, 3:] @ luma
    print("Percentiles 10 50 90 99")
    stats("Depth", samples["depth"] * far)
    stats("Base", base @ luma)
    for i, name in enumerate(("Roughness", "Specular level", "Material B")):
        stats(name, samples["material"][:, i] / 255)
    stats("Auxiliary alpha", samples["auxiliary"][:, 3] / 255)
    stats("Diffuse", d)
    stats("Specular", s)
    stats("Total", d + s)
    stats("Total before pre-exposure", (d + s) / exposure)
    if by_facing:
        print("Means before pre-exposure")
        print("Facing samples diffuse specular total")
        for group, select in facing_groups(samples["normal"]):
            count = np.count_nonzero(select)
            if not count:
                print(group, 0)
                continue
            diffuse = np.mean(d[select], dtype=np.float64) / exposure
            specular = np.mean(s[select], dtype=np.float64) / exposure
            print(f"{group} {count} {diffuse:.5g} {specular:.5g} {diffuse + specular:.5g}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("--kind", type=int, choices=range(8), default=5)
    cli.add_argument("--rect", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    cli.add_argument("--light", action="store_true", help="Limit samples to linear red above 0.4")
    cli.add_argument("--scatter", type=int, metavar="BYTE",
                     help="Select a class 5 hair scatter byte (0 to 255)")
    cli.add_argument("--by-facing", action="store_true",
                     help="Group light by the camera-space surface normal")
    args = cli.parse_args()
    for path in args.folders:
        try:
            report(path, args.kind, args.rect, args.light, args.scatter, args.by_facing)
        except ValueError as error:
            cli.error(str(error))
