#!/usr/bin/env python3
"""Pair native 4K screenshots with a nearby frame audit and build a local slider."""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
import re
import statistics
import struct
import tempfile
import zlib
import warnings

import audit
import fog
import probes


SIZE = (3840, 2160)
PNG = b"\x89PNG\r\n\x1a\n"
MODES = {"stock": 0, "direct": 6, "indirect": 7, "off": 14}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_world(data, image):
    """Lighting probes run before the last HDR handoff. Check the presented world too."""
    try:
        from PIL import Image
    except ImportError:
        warnings.warn("Install Pillow to check the final image for blackouts", stacklevel=2)
        return
    with Image.open(io.BytesIO(data)) as frame:
        # Keep the minimap, portraits and action bar out of this check. A
        # missing scene can still have a perfectly intact HUD and white blocks.
        w, h = SIZE
        center = frame.crop((w // 5, h // 5, 4 * w // 5, 4 * h // 5))
        histogram = center.convert("L").histogram()
    clipped = sum(histogram[:4]) + sum(histogram[252:])
    require(clipped < .98 * sum(histogram),
            f"World view clipped to black or white in {image}. Check loading and the HDR scene copy")


def verify(image, evidence, mode):
    """Check both NGX extents. A 4K swapchain alone also admits an upscaled image."""
    require(not image.is_symlink() and image.is_file(), f"Missing or linked image {image}")
    data = image.read_bytes()
    require(len(data) > 40 and data.startswith(PNG) and data[12:16] == b"IHDR"
            and data[-8:] == b"IEND\xaeB\x60\x82", f"Incomplete PNG {image}")
    require(struct.unpack_from(">II", data, 16) == SIZE, f"Wrong image resolution in {image}")
    # Wait for complete, uncorrupted image data before recording a digest.
    pos, payload = 8, 0
    view = memoryview(data)
    while pos + 12 <= len(data):
        size = struct.unpack_from(">I", data, pos)[0]
        end = pos + 8 + size
        require(end + 4 <= len(data) and zlib.crc32(view[pos+4:end]) == struct.unpack_from(">I", data, end)[0],
                f"Damaged PNG chunk in {image}")
        kind = data[pos+4:pos+8]
        if kind == b"IDAT":
            payload += size
        pos = end + 4
        if kind == b"IEND":
            break
    require(payload and pos == len(data), f"Invalid PNG data in {image}")
    if mode in (0, 8):
        check_world(data, image)
    trace = (evidence / "trace.txt").read_text()
    log = (evidence / "bg3pt.log").read_text().splitlines()
    hdr = re.match(r"frame (\d+)\n", trace)
    require(hdr, f"Missing frame number in {evidence}")
    frame = int(hdr[1])
    submissions = set(re.findall(r"^submit .*? frame (\d+) ", trace, re.M))
    require(submissions == {hdr[1]}, f"Wrong submission frame in {evidence}")
    lighting = probes.read(evidence)
    m, w, h, flags = lighting[3]
    require((m, w, h) == (mode, *SIZE), f"Wrong mode or internal extent for {image}")
    require(len(lighting) >= probes.INSTANCES, f"No full-frame lighting proof for {image}")
    with contextlib.redirect_stdout(io.StringIO()):
        probes.check_energy(lighting, mode == 14)
        probes.check_instances(lighting, trace)
        probes.peak_summary(lighting)
    match = f"NGX eval frame={frame} "
    samples = [line for line in log if match in line]
    require(len(samples) == 1 and re.search(r" src=\d+ 3840x2160 \S+ out=\d+ 3840x2160 ", samples[0]),
            f"Missing native input and output in {evidence}")
    require(trace.count(" NGX-RR ") == bool(mode) and trace.count(" NGX-SR ") == (not mode),
            f"Unexpected reconstruction path for {image}")
    if mode:
        require(int(flags) & 1 and f" pt-di-resolve 0 mode={mode}\n" in trace,
                f"Missing RR guides or wrong resolve mode in {evidence}")
        before = log[:log.index(samples[0])]
        creation = next((line for line in reversed(before) if "NGX RR creation" in line), "")
        require("0x1 3840x2160 -> 3840x2160 quality=5 " in creation, f"Wrong RR configuration for {image}")
        require(any(f"NGX RR evaluate 0x1 frame={frame} " in line for line in log),
                f"Missing successful RR evaluation for {image}")
        with contextlib.redirect_stdout(io.StringIO()):
            problems = audit.audit(evidence)
        require(not problems, f"Render audit failed for {image} " + ", ".join(problems))
    else:
        require(" pt-di-resolve " not in trace, f"Unexpected replacement lighting for {image}")
    return dict(file=image.name, native=list(SIZE), aa="DLAA", rr=bool(mode), mode=mode,
                nearby_frame=frame, sha256=hashlib.sha256(data).hexdigest())


def check(image, evidence, mode, record=False):
    proof = verify(image, evidence, mode)
    receipt = evidence / "check.json"
    if record:
        with receipt.open("x") as f:
            json.dump(proof, f, indent=2)
            f.write("\n")
    else:
        saved = json.loads(receipt.read_text())
        require(all(saved.get(k) == v for k, v in proof.items()), f"Capture changed since recording {image}")


def request_held(marker, log, begin, png, env, deadline):
    """Ask the layer to hold the audited image until Gamescope reads it."""
    hold = marker.with_name("capture-hold")
    hold.touch(exist_ok=False)
    try:
        marker.touch(exist_ok=False)
        with log.open("rb") as f:
            while time.monotonic() < deadline:
                f.seek(begin)
                data = f.read()
                held = re.search(rb"capture holding frame=(\d+)\b", data)
                if held:
                    break
                require(b"capture complete frame=" not in data,
                        "Capture finished without a hold. Check the layer and BG3PT_STAGE_TIMESTAMPS=1.")
                time.sleep(.025)
            else:
                raise TimeoutError("Missing presentation hold")
        # Give the compositor time to display the last queued image.
        time.sleep(.32)
        subprocess.run(["gamescopectl", "screenshot", str(png)], check=True, timeout=4, env=env)
        while time.monotonic() < deadline:
            if png.is_file() and png.stat().st_size >= 40:
                return held[1]
            time.sleep(.025)
        raise TimeoutError("Missing screenshot while holding the frame")
    finally:
        hold.unlink(missing_ok=True)


def capture(session, images, evidence, stem, mode, timeout=90, sections=False, hold=False):
    """Ask the private Gamescope compositor and the layer for one paired capture."""
    import fcntl

    run = session / "run"
    log = run / "bg3pt.log"
    marker = run / "capture"
    proof = evidence / stem
    output = images / (stem + ".png")
    require(re.fullmatch("[a-z0-9][a-z0-9-]*", stem), "Invalid capture name")
    require(not any(p.exists() or p.is_symlink() for p in (proof, output)), "Capture already exists")
    with (session / "session.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass  # The harness holds the exclusive lock for the life of BG3.
        else:
            raise ValueError("No active test-linux session")
    images.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    with (session / "displays").open() as displays, \
            tempfile.TemporaryDirectory(dir=images) as pending, \
            tempfile.TemporaryDirectory(dir=evidence) as traces:
        fcntl.flock(displays, fcntl.LOCK_EX | fcntl.LOCK_NB)
        x11, wayland = displays.read().splitlines()
        require(re.fullmatch(r":\d+", x11) and re.fullmatch(r"gamescope-\d+", wayland),
                "Missing private Gamescope display")
        require(not any((run / name).exists() for name in ("capture", "capture-hold", "benchmark", "fog-series")),
                "Another capture is pending")
        png = Path(pending).resolve() / output.name
        dest = Path(traces)
        watched = [run / name for name in ("trace.txt", "lighting.bin")]
        if sections:
            watched.extend((run / "volume.bin", run / "medium.bin"))
        prior = {p: p.stat().st_mtime_ns if p.exists() else None for p in watched}
        begin = log.stat().st_size
        deadline = time.monotonic() + timeout
        env = dict(os.environ, DISPLAY=x11, WAYLAND_DISPLAY=wayland)
        if hold:
            held = request_held(marker, log, begin, png, env, deadline)
        else:
            subprocess.run(["gamescopectl", "screenshot", str(png)], check=True, timeout=10, env=env)
            marker.touch(exist_ok=False)
        while time.monotonic() < deadline:
            time.sleep(.15)
            if marker.exists() or not png.is_file() or png.stat().st_size < 40:
                continue
            with png.open("rb") as f:
                f.seek(-8, 2)
                if f.read() != b"IEND\xaeB\x60\x82":
                    continue
            with log.open("rb") as f:
                f.seek(begin)
                complete = re.search(rb"capture complete frame=(\d+)\b", f.read())
            if complete and all(p.is_file() and p.stat().st_mtime_ns != prior[p] for p in watched):
                break
        else:
            missing = [p.name for p in watched if not p.is_file() or p.stat().st_mtime_ns == prior[p]]
            hint = " Check BG3PT_PROBE_VOLUME=1." if sections else ""
            raise TimeoutError(f"Missing new PNG or frame evidence {missing}. Check BG3PT_PROBE and its log.{hint}")
        if hold:
            with log.open("rb") as f:
                f.seek(begin)
                released = re.search(rb"capture released frame=(\d+)\b", f.read())
            require(released and released[1] == held == complete[1],
                    "Frame hold expired or does not match the capture")
        for path in [*watched, log]:
            shutil.copyfile(path, dest / path.name)
        require((dest / "trace.txt").read_bytes().startswith(b"frame " + complete[1] + b"\n"),
                "Capture completion and trace disagree")
        check(png, dest, mode, record=True)
        if sections:
            fog.sections(dest)
        proof.mkdir()
        try:
            for file in dest.iterdir():
                file.rename(proof / file.name)
            os.link(png, output)
        except Exception:
            for name in (*(p.name for p in watched), "bg3pt.log", "check.json"):
                (proof / name).unlink(missing_ok=True)
            proof.rmdir()
            raise
        timing = "held" if hold else "nearby"
        print(f"Verified {output} at 3840 × 2160, mode {mode}, {timing} frame {int(complete[1])}")


def check_view(reference, candidate, name):
    """Catch camera cuts between modes without comparing the lighting itself."""
    surfaces = aligned = matching = 0
    for a, b in zip(probes.pixels(reference), probes.pixels(candidate)):
        if a[0][3] == b[0][3] == 1:  # sky
            continue
        surfaces += 1
        if a[0][3] == 1 or b[0][3] == 1:
            continue
        x, y = a[0][:3], b[0][:3]
        u, v = math.hypot(*x), math.hypot(*y)
        if not (math.isfinite(u + v) and min(u, v) > .01):
            continue
        # Camera-relative positions encode both the viewing ray and the
        # first surface. Allow projection jitter and moving silhouettes.
        if math.dist([c/u for c in x], [c/v for c in y]) < .003:
            aligned += 1
            if math.dist(x, y) < max(.08, .012 * u) and a[0][3] == b[0][3]:
                matching += 1
    require(surfaces >= 64 and aligned >= .85 * surfaces and matching >= .35 * surfaces,
            f"Camera mismatch for {name}. Of {surfaces} locations, {aligned} viewing rays "
            f"and {matching} surfaces match. Retake the pair with the same camera.")


def patch_colors(path, indices):
    """Average a 15 × 15 display-space neighbourhood around each probe pixel."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("Install Pillow to compare the displayed images") from exc
    colors = {}
    with Image.open(path) as image:
        require(image.size == SIZE, f"Wrong image resolution in {path}")
        rgb = image.convert("RGB")
        for i in indices:
            v, u = divmod(i, probes.WIDTH)
            x = (2*u+1)*SIZE[0] // (2*probes.WIDTH)
            y = (2*v+1)*SIZE[1] // (2*probes.HEIGHT)
            patch = rgb.crop((x-7, y-7, x+8, y+8))
            colors[i] = patch.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
    return colors


def compare_display(stock_path, stock, traced_path, traced):
    """Compare final SDR images only around the same camera-visible surfaces."""
    check_view(stock, traced, traced_path.name)
    labels = {i: (kind, groups) for i, kind, groups, _ in probes.receiver_groups(traced, stock)}
    require(labels, "No matched surfaces for display comparison")
    reference = patch_colors(stock_path, labels)
    candidate = patch_colors(traced_path, labels)

    def luma(rgb):
        r, g, b = rgb
        return .2126*r + .7152*g + .0722*b

    groups = {}
    for i, (kind, names) in labels.items():
        if kind == 5:
            names.append("hair")
        a, b = reference[i], candidate[i]
        value = (luma(a), luma(b), *(y-x for x, y in zip(a, b)))
        for key in ("all", *names):
            groups.setdefault(key, []).append(value)
    report = {}
    for key, values in groups.items():
        stock_y, traced_y, *rgb = zip(*values)
        absolute = sorted(abs(x-y) for x, y in zip(stock_y, traced_y))
        report[key] = dict(samples=len(values), stock_luma=round(statistics.fmean(stock_y), 2),
                           traced_luma=round(statistics.fmean(traced_y), 2),
                           mean_absolute=round(statistics.fmean(absolute), 2),
                           p90_absolute=round(absolute[math.ceil(.9*len(values))-1], 2),
                           rgb_change=[round(statistics.fmean(channel), 2) for channel in rgb])
    return report


def compare(images, evidence, reference, candidate):
    def load(stem, mode):
        require(re.fullmatch("[a-z0-9][a-z0-9-]*", stem), "Invalid capture name")
        path = images / (stem + ".png")
        check(path, evidence / stem, mode)
        return path, probes.read(evidence / stem)

    return compare_display(*load(reference, 0), *load(candidate, 8))


def build(scenes, folder, evidence):
    """Only publish a complete set. Never remove unrelated output files."""
    result = []
    expected = {}
    links = set()
    for scene in scenes:
        key, title, note = scene["key"], scene["title"], scene["note"]
        require(re.fullmatch("[a-z0-9][a-z0-9-]*", key), "Invalid scene key")
        base = key + "-dlaa"
        expected[base] = 8
        pairs = []
        for variant, name in [("stock", "Stock"), *scene.get("variants", {}).items()]:
            require(re.fullmatch("[a-z0-9][a-z0-9-]*", variant), "Invalid variant key")
            link = key if variant == "stock" else key + "-" + variant
            require(link not in links, f"Duplicate comparison key {link}")
            links.add(link)
            stem = base + "-" + variant
            mode = MODES.get(variant, 8)
            expected[stem] = mode
            pairs.append(dict(key=link, name=name, file=stem,
                              label=name + (" · RR" if mode else " · DLAA")))
        result.append(dict(title=title, file=base, pairs=pairs, note=note))
    require(result, "No scenes supplied")
    images = {p.name for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")}
    delta = images ^ {name + ".png" for name in expected}
    require(not delta, f"Missing or unlisted screenshots {sorted(delta)}")
    for stem, mode in expected.items():
        check(folder / (stem + ".png"), evidence / stem, mode)
    for scene in result:
        reference = probes.read(evidence / scene["file"])
        for pair in scene["pairs"]:
            check_view(reference, probes.read(evidence / pair["file"]), pair["file"])
    template = Path(__file__).with_name("compare.html").read_text(encoding="utf-8")
    payload = json.dumps(result, indent=2).replace("<", r"\u003c")
    html = template.replace("/* SCENES */[]", payload)
    with tempfile.NamedTemporaryFile("w", dir=folder, delete=False, encoding="utf-8") as temp:
        temp.write(html)
    Path(temp.name).replace(folder / "index.html")
    print(f"Verified {len(expected)} native DLAA screenshots in {len(scenes)} scenes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--images", type=Path, default=Path("out/screenshots"))
    cli.add_argument("--evidence", type=Path, default=Path(".local"))
    commands = cli.add_subparsers(dest="action", required=True)
    for command in ("record", "capture"):
        save = commands.add_parser(command)
        save.add_argument("stem")
        save.add_argument("mode", choices=(0, 6, 7, 8, 14), type=int)
        if command == "capture":
            save.add_argument("--session", type=Path, default=Path(".local/test"))
            save.add_argument("--hold", action="store_true",
                              help="Hold the frame for the screenshot with BG3PT_STAGE_TIMESTAMPS=1")
            save.add_argument("--sections", action="store_true",
                              help="Save and verify fog depth profiles from BG3PT_PROBE_VOLUME=1")
    commands.add_parser("build").add_argument("scenes", type=Path)
    report = commands.add_parser("compare", help="Compare final 4K DLAA images at matched surfaces")
    report.add_argument("stock")
    report.add_argument("traced")
    args = cli.parse_args()
    if args.action == "capture":
        capture(args.session, args.images, args.evidence, args.stem, args.mode, sections=args.sections,
                hold=args.hold)
    elif args.action == "compare":
        print(json.dumps(compare(args.images, args.evidence, args.stock, args.traced), indent=2))
    elif args.action == "record":
        require(re.fullmatch("[a-z0-9][a-z0-9-]*", args.stem), "Invalid capture name")
        check(args.images / (args.stem + ".png"), args.evidence / args.stem, args.mode, True)
    else:
        build(json.loads(args.scenes.read_text(encoding="utf-8")), args.images, args.evidence)
