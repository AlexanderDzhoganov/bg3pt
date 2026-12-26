#!/usr/bin/env python3
"""Inspect opt-in BG3PT lighting samples from a single frame capture."""
import argparse
import collections
import math
from pathlib import Path
import re
import statistics
import struct

WIDTH = 64
HEIGHT = 36
LIGHTS = 128
OFFSET = 4 + LIGHTS * 4
EXTRA = OFFSET + WIDTH * HEIGHT * 6
ENERGY = EXTRA + LIGHTS + WIDTH * HEIGHT
INSTANCES = ENERGY + WIDTH * HEIGHT
BOUNCES = INSTANCES + 1
TERRAIN = BOUNCES + WIDTH * HEIGHT
OWNERS = TERRAIN + WIDTH * HEIGHT
CELLS = OWNERS + WIDTH * HEIGHT
TRANSPORT = CELLS + WIDTH * HEIGHT
VOLUME = TRANSPORT + 4 * WIDTH * HEIGHT
PEAKS = VOLUME + 2 * WIDTH * HEIGHT
SOLAR = PEAKS + 7 * WIDTH * HEIGHT
BLOCKERS = SOLAR + 12
RECOVERY = BLOCKERS + WIDTH * HEIGHT
CARDS = RECOVERY + WIDTH * HEIGHT
FACES = CARDS + WIDTH * HEIGHT


def read(directory):
    raw = (directory / "lighting.bin").read_bytes()
    if len(raw) not in (EXTRA * 16, ENERGY * 16, INSTANCES * 16, BOUNCES * 16,
                        TERRAIN * 16, OWNERS * 16, CELLS * 16, TRANSPORT * 16,
                        VOLUME * 16, PEAKS * 16, SOLAR * 16, BLOCKERS * 16,
                        CARDS * 16, FACES * 16, (FACES + WIDTH * HEIGHT) * 16):
        raise ValueError("Incomplete lighting capture")
    return list(struct.iter_unpack("<4f", raw))


def label(record):
    typ, index = divmod(int(record[3]), 65536)
    return ("sun", "point", "spot", "projector")[typ] + str(index)


def sources(samples):
    for i in range(min(LIGHTS, int(samples[1][2]))):
        a = 4 + i * 4
        yield samples[a:a + 4]


def pixels(samples):
    for i in range(WIDTH * HEIGHT):
        a = OFFSET + 6 * i
        yield samples[a:a + 6]


def show(v):
    return " ".join(f"{f:.4g}" for f in v)


def draw_ranges(directory):
    """Match captured BLAS primitive indices to the owning material."""
    begin = [0, 0]
    source = [{}, {}]
    ordered = None
    trace = directory / "trace.txt"
    if not trace.exists():
        return
    for line in trace.read_text().splitlines():
        if " pt-unpack " in line and " ordered=1 " in line:
            order = re.search(r" order=([-0-9,]*)\|([-0-9,]*)(?: |$)", line)
            if not order:
                # The first traces using sorted feedback lack its permutation.
                # An input offset alone cannot identify the owner's material.
                return
            ordered = [[int(n) for n in group.split(",") if n] for group in order.groups()]
        if " geom=wind " in line:
            # Persistent wind BLAS offsets are relative to the same alpha
            # base as the main cutout stream and bypass its permutation.
            draw = re.search(r"DrawIndexed (\d+) (\d+) .* wind_base=(\d+) ", line)
            if not draw:
                raise ValueError("Incomplete wind draw")
            vertices, instances, start = map(int, draw.groups())
            name = line.split(" vs=")[1].split(" vb=")[0]
            yield 1, start, start + vertices // 3 * instances, name
        if " geom=stream " not in line:
            continue
        end = [int(x) for x in re.search(r"ends=(\d+):(\d+)", line).groups()]
        kind = int(end[1] > begin[1])
        if end[kind] > begin[kind]:
            name = line.split(" vs=")[1].split(" vb=")[0]
            source[kind][begin[kind]] = end[kind] - begin[kind], name
        begin = end
    for kind, draws in enumerate(source):
        offsets = ordered[kind] if ordered is not None else list(draws)
        live = [i for i in offsets if i >= 0]
        if len(set(live)) != len(live) or not draws.keys() <= set(live):
            raise ValueError("Incomplete triangle ownership table")
        # A mapped instanced draw can now be sorted one instance at a
        # time. Recover its original material before applying the order.
        if len(live) > len(draws):
            pieces = {}
            end = step = 0
            limits = sorted(live) + [begin[kind]]
            for a, b in zip(limits, limits[1:]):
                if a in draws:
                    total, name = draws[a]
                    end, step = a + total, b - a
                if b > end or b - a != step or step <= 0:
                    raise ValueError("Invalid instance boundary")
                pieces[a] = (step, name)
            draws = pieces
        start = 0
        for offset in offsets:
            if offset < 0:
                start -= offset  # A culled draw still occupies these BLAS slots.
                continue
            size, name = draws[offset]
            yield kind, start, start + size, name
            start += size


def feedback_count(directory, data):
    """Count the camera BLASes that use unpacked feedback before the rigid instances."""
    trace = directory / "trace.txt"
    if trace.exists():
        text = trace.read_text()
        # The opaque and masked tails are optional. Cloud and material
        # flags in recent captures no longer indicate their presence.
        build = re.search(r" pt-(?:build|refit) .* newMasked=(\d+) newOpaque=(\d+)", text)
        if build:
            return 1 + sum(int(n) > 0 for n in build.groups()) + text.count(" geom=wind ")
    # Legacy captures predate the separate geometry counts in the trace.
    return 1 + (int(data[3][3]) & 192).bit_count()


def missing_streams(data, ranges, count=3):
    """Count fallback samples by the draw that supplied the deformed triangle."""
    missing = collections.Counter()
    for hit, (stream, triangle, instance, tile) in zip(data[BOUNCES:TERRAIN], data[OWNERS:CELLS]):
        if hit[0] != 4 or not int(hit[3]) & 8:
            continue
        if (stream not in (1, 2) or not 0 <= triangle < 2 ** 24 or int(triangle) != triangle
                or not 0 <= instance < count or int(instance) != instance or not 0 <= tile < 4096 or int(tile) != tile):
            raise ValueError("Invalid secondary triangle ownership")
        name = next((name for kind, a, b, name in ranges
                     if kind == stream - 1 and a <= triangle < b), "unmapped")
        missing[name] += 1
    return missing


def check_materials(data):
    names = ("invalid", "sky", "camera", "atlas", "fallback", "black", "procedural")
    counts = collections.Counter()
    weights = collections.Counter()
    ground = collections.Counter()
    missing = collections.Counter()
    for kind, weight, distance, flags in data[BOUNCES:TERRAIN]:
        if (kind not in range(len(names)) or not (0 <= flags < 2 ** 24 and flags.is_integer())
                or not math.isfinite(weight) or weight < 0
                or not math.isfinite(distance) or not 0 <= distance <= 350.01):
            raise ValueError("Invalid secondary material sample")
        if kind == 0:
            continue
        label = names[int(kind)]
        counts[label] += 1
        weights[label] += weight
        bits = int(flags)
        if bits & 1:
            ground[label] += 1
        if label == "fallback":
            source = "hidden" if bits & 2 else "feedback" if bits & 8 else "view"
            material = "terrain" if bits & 1 else "unavailable" if bits & 4 else "unknown"
            missing[f"{source}/{material}"] += 1
    if missing:
        print(f"Unresolved samples {dict(missing)}")
    finite = sum(counts.values()) - counts["sky"]
    total = sum(v for k, v in weights.items() if k != "sky")
    ratio = weights["fallback"] / total if total else 0
    print(f"Bounce probes {dict(counts)}, terrain {dict(ground)}, fallback "
          f"{counts['fallback']}/{finite} surface hits ({ratio:.2%} weighted by throughput)")
    ground = [p for p in data[TERRAIN:OWNERS] if p[3] >= 0]
    if ground:
        pairs = [(r * .2126 + g * .7152 + b * .0722, y) for r, g, b, y in ground if r >= 0]
        if pairs:
            cached, reference = zip(*pairs)
            print(f"Terrain comparison {len(pairs)}/{len(ground)} resolved, "
                  f"mean luminance cache {statistics.mean(cached):.4f}, "
                  f"G-buffer {statistics.mean(reference):.4f}, "
                  f"MAE {statistics.mean(abs(a - b) for a, b in pairs):.4f}")
        else:
            print(f"Terrain comparison 0/{len(ground)} resolved")


def transport_samples(data):
    """Same-exposure lighting estimates before reconstruction and tone mapping."""
    n = WIDTH * HEIGHT
    if len(data) <= TRANSPORT or data[3][0] not in (6, 7, 8):
        return
    for i in range(n):
        actual, reference, sky, material = (data[TRANSPORT + j * n + i] for j in range(4))
        if not material[3]:
            continue
        if not all(map(math.isfinite, actual + reference + sky + material)) or material[3] < 1:
            raise ValueError("Nonfinite lighting reference")
        sample = data[OFFSET + 6*i:OFFSET + 6*i + 6]
        yield i, actual, reference, sky, material, sample


def transport_summary(data):
    records = list(transport_samples(data))
    if not records:
        return
    paths = sum(int(p[4][3]) for p in records)
    print(f"Transport reference {paths} paths at {len(records)} receivers")
    for name, group in (("all", records),
                        ("sun visible", [r for r in records if r[3][3] > 0 and not r[5][5][3]]),
                        ("in shade", [r for r in records if r[3][3] <= 0 or r[5][5][3]])):
        if len(group) < 10:
            continue
        mean = lambda k: tuple(map(statistics.fmean, zip(*(r[k] for r in group))))
        di, gd, gs, air = mean(1)
        ds, df, ss, sf = mean(2)
        open_sky, visible_sky, fraction, _ = mean(3)
        print(f"Transport {name} n={len(group)} DI={di:.5g} GI={gd+gs:.5g} air={air:.5g} "
              f"diffuse GI={gd:.5g}/{ds+df:.5g} specular GI={gs:.5g}/{ss+sf:.5g} "
              f"(live/reference) sky={ds+ss:.5g} finite={df+sf:.5g} "
              f"sky radiance visible/open={visible_sky:.5g}/{open_sky:.5g} visibility={fraction:.2%}")


def check_solar(data):
    if len(data) <= SOLAR or data[3][0] < 6:
        return
    *clear, transmission = data[SOLAR]
    if not 0 <= transmission <= 1 or any(
            not math.isfinite(c) or c < 0 or
            not math.isclose(s, c * transmission, rel_tol=1e-4, abs_tol=1e-6)
            for s, c in zip(data[0], clear)):
        raise ValueError("Invalid clear sunlight or cloud transmission")


def check_instances(data, trace):
    """Match the probe to the instance ranges recorded for this build."""
    if data[3][0] == 0:
        return
    if len(data) > FACES:
        count = sum(data[INSTANCES][:2])
        for sun, bounce, camera, distance in data[FACES:FACES + WIDTH * HEIGHT]:
            if (sun not in (-1, 0, 1) or bounce not in (-1, 0, 1)
                    or not 0 <= camera <= count or camera != int(camera)
                    or not math.isfinite(distance) or distance < 0 or bool(camera) != bool(distance)):
                raise ValueError("Invalid triangle side or camera blocker")
    for match in re.finditer(r" pt-tlas \d+ (\d+) [^\n]*?camera=(\d+) hidden=(\d+)\b", trace):
        if len(data) <= INSTANCES:
            raise ValueError("Missing probe for ray-tracing instances")
        camera, submitted = data[INSTANCES][:2]
        total, visible, extra = map(int, match.groups())
        if visible + extra != total or (camera, submitted) != (visible, extra):
            raise ValueError("Lighting probe and frame trace disagree on the ray-tracing instances")


def check_energy(data, require_dark=False):
    if len(data) <= ENERGY:
        if require_dark:
            raise ValueError("This capture has no full-frame measurements")
        return
    mode, w, h, flags = map(int, data[3])
    diff, spec, bad, count = zip(*data[ENERGY:INSTANCES])
    print(f"mode {mode} at {w}x{h}, measured {sum(count):.0f} pixels, "
          f"peak diffuse {max(diff):.6g}, peak specular {max(spec):.6g}, nonfinite {sum(bad):.0f}")
    if w < 1 or h < 1 or sum(count) != w*h or sum(bad):
        raise ValueError("Incomplete or nonfinite lighting targets")
    if mode >= 6:
        check_solar(data)
        queued = int(data[EXTRA + LIGHTS - 1][3])
        if not 0 <= queued <= w*h or (mode in (6, 9, 10, 14) and queued):
            raise ValueError("Invalid fresh path count")
        detail = ""
        if data[EXTRA + LIGHTS - 2][3] == -1:
            glossy = int(sum(r[3] for r in data[EXTRA:EXTRA+LIGHTS-2]))
            if not 0 <= glossy <= queued:
                raise ValueError("Invalid split of fresh paths")
            detail = f", glossy only {glossy}, both lobes {queued-glossy}"
        print(f"Fresh paths {queued} ({queued/(w*h):.2%}){detail}")
        if len(data) > INSTANCES:
            camera, submitted, live, panels = map(int, data[INSTANCES])
            if not (camera >= 1 and submitted >= live >= panels >= 0):
                raise ValueError("Invalid ray-tracing instance counts")
            print(f"Instances {camera} camera including dynamic geometry, "
                  f"{live}/{submitted} additional after deduplication, {panels} sun-only")
    if len(data) > BOUNCES and mode >= 6:
        check_materials(data)
    if require_dark and (mode != 14 or max(diff) != 0 or max(spec) != 0):
        raise ValueError("Expected mode 14 and two fully dark lighting targets")


def peak_records(data, target):
    """One winning channel per interleaved set, in pre-exposed buffer units."""
    n = WIDTH * HEIGHT
    for i in range(n):
        peak = data[ENERGY+i][target]
        if not peak:
            continue
        x, y = data[PEAKS+i][2*target:2*target+2]
        offset = PEAKS + (1+3*target)*n + i
        di, gi, air, scale = data[offset]
        kind, rough, depth, channel = data[offset+n]
        if (not (0 <= x < data[3][1] and 0 <= y < data[3][2]) or int(x) != x or int(y) != y
                or (y % HEIGHT)*WIDTH+x % WIDTH != i or channel not in (0, 1, 2)
                or not math.isclose(di+gi+air, peak, rel_tol=1e-4, abs_tol=1e-5)):
            raise ValueError(f"Inconsistent target {target} peak at {x},{y}")
        yield peak, i, (di, gi, air)


def peak_summary(data, threshold=None):
    if len(data) <= PEAKS or data[3][0] not in (6, 7, 8):
        return
    if threshold is not None and not (math.isfinite(threshold) and threshold >= 0):
        raise ValueError("Expected a finite nonnegative peak threshold")
    n = WIDTH * HEIGHT
    for target, name in enumerate(("diffuse", "specular")):
        records = list(peak_records(data, target))
        if threshold is not None:
            # This gives a lower bound on hot pixels. Each set contains
            # many pixels and only the single largest component survives.
            parts = collections.Counter()
            for value, _, rgb in records:
                if value > threshold:
                    parts[max(range(3), key=rgb.__getitem__)] += 1
            print(f"Bright {name} > {threshold:g} in {sum(parts.values())}/{n} interleaved groups "
                  f"by dominant term DI={parts[0]} GI={parts[1]} air={parts[2]}")
        if not records:
            continue
        _, i, (di, gi, air) = max(records, key=lambda record: record[0])
        x, y = map(int, data[PEAKS+i][2*target:2*target+2])
        offset = PEAKS + (1+3*target)*n + i
        scale = data[offset][3]
        kind, rough, depth, channel = data[offset+n]
        pilot, age, weight, radiance = data[offset+2*n]
        detail = f" pilot age={int(age)} W={weight:.4g} radiance={radiance:.4g}" if pilot else ""
        print(f"Peak {name} at {x},{y} {'RGB'[int(channel)]} DI={di:.4g} GI={gi:.4g} "
              f"air={air:.4g} reflectance={scale:.3g} kind={int(kind)} "
              f"roughness={rough:.3g} depth={depth:.4g}{detail}")


def volume_summary(data):
    """Incident RGB along each probe column before integrating density."""
    if len(data) <= VOLUME:
        return
    n = WIDTH * HEIGHT
    columns = data[VOLUME:VOLUME+n]
    peaks = data[VOLUME+n:VOLUME+2*n]
    if not any(row[3] for row in columns):
        return
    if not all(math.isfinite(x) and x >= 0 for row in columns + peaks for x in row):
        raise ValueError("Invalid volume light probe")
    mean = [statistics.fmean(channel) for channel in zip(*columns)]
    peak = [max(channel) for channel in zip(*peaks)]
    print(f"Volume incident mean RGB={show(mean[:3])} peak={show(peak[:3])} "
          f"average slices={mean[3]:.1f}")


def _matched_receivers(data, baseline):
    """Match sparse samples across jitter, motion, and changes in pre-exposure."""
    def luma(values):
        return sum(c * w for c, w in zip(values, (.2126, .7152, .0722)))

    def diffuse(receiver, exposure):
        rgb = receiver[3][:3]
        if receiver[0][3] == 3:
            rgb = [c * max(.015, a) for c, a in zip(rgb, receiver[2])]
        return luma(rgb) / exposure

    scale, stock_scale = data[0][3], baseline[0][3]
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(stock_scale) and stock_scale > 0):
        raise ValueError("Invalid pre-exposure")
    for i, (ray, original) in enumerate(zip(pixels(data), pixels(baseline))):
        kind = ray[0][3]
        depth = original[5][2]
        if (kind == 1 or kind != original[0][3] or depth <= 0 or
                math.dist(ray[0][:3], original[0][:3]) > max(.08, depth * .012) or
                math.dist(ray[1], original[1]) > .25 or luma(ray[2]) < .02 or
                math.dist(ray[2], original[2]) > .09):
            continue
        reference = diffuse(original, stock_scale)
        if reference <= .1:
            continue
        lit = diffuse(ray, scale)
        stock_total = reference + luma(original[4]) / stock_scale
        total = lit + luma(ray[4]) / scale
        if stock_total <= 0 or not all(map(math.isfinite, (reference, lit, stock_total, total))):
            continue
        yield i, ray, original, lit, reference, total, stock_total


def lighting_regions(data, baseline):
    """Find coherent differences that averages over the scene can obscure.

    Group 4x4 positions on the 64x36 probe grid. Compare accumulated energy,
    not the number of dark stochastic paths. Rank by absolute difference so
    a large ratio on a nearly black surface doesn't dominate the list.
    """
    cells = collections.defaultdict(list)
    for i, _, _, _, _, total, stock in _matched_receivers(data, baseline):
        y, x = divmod(i, WIDTH)
        cells[x//4, y//4].append((total, stock))
    result = []
    for (x, y), values in cells.items():
        if len(values) < 8:
            continue
        traced, stock = map(statistics.fmean, zip(*values))
        ratio = traced / stock
        if ratio < .4 or ratio > 2.5:
            # Centers in image coordinates, relative to the upper left.
            px = (x*4+2) * int(data[3][1]) // WIDTH
            py = (y*4+2) * int(data[3][2]) // HEIGHT
            result.append((px, py, len(values), ratio, traced-stock))
    return sorted(result, key=lambda item: abs(item[-1]), reverse=True)


def has_sun(data):
    # A full capture includes power above the clouds. A passing cloud
    # should not turn a daylight scene into the no-sun comparison group.
    return any(c > 0 for c in data[SOLAR if len(data) > SOLAR else 0][:3])


def short_shadows(data, baseline):
    """Find dark contact shadows on receivers in direct stock sunlight."""
    if not has_sun(data):
        return []
    result = []
    for i, ray, original, lit, reference, *_ in _matched_receivers(data, baseline):
        visibility, cosine = original[5][:2]
        distance = ray[5][3]
        if (visibility > .95 and cosine > .2 and 0 < distance <= .025 and
                lit < .25 * reference):
            result.append((i % WIDTH, i // WIDTH, distance, lit / reference))
    return sorted(result, key=lambda row: row[3])


def receiver_groups(data, baseline):
    """Classify matched surfaces using visibility in both captures."""
    daylight = has_sun(data)
    for i, ray, original, lit, reference, total, stock_total in _matched_receivers(data, baseline):
        kind = ray[0][3]
        visibility, ndotl, _, _ = original[5]
        labels = []
        # The exact sun direction can fall on either side of a moving
        # shadow boundary. Require both captures to agree in each group.
        if not daylight:
            labels.append("no_sun")
        elif visibility < 0:
            labels.append("no_sun_mask")
        elif visibility > .95 and ndotl > .2 and not ray[5][3]:
            labels.append("sunlit")
        elif (visibility < .05 and ray[5][3]) or (ndotl <= 0 and kind not in (4, 5)):
            labels.append("shade")
        if kind == 3:
            labels.append("skin")
        elif kind in (4, 5):
            labels.append("thin")
        yield i, kind, labels, (lit, reference, total, stock_total)


def matched_lighting(data, baseline, *, aggregate=False):
    """Compare linear diffuse and total radiance on the same receivers.

    Both captures carry pre-exposed HDR. Skin diffuse is demodulated at
    this point. Restore its albedo before adding the specular contribution.
    Exclude albedo mismatches, including metallic receivers where the live
    capture has already removed the metallic fraction.

    Median ratios describe typical raw samples. Use the ratio of sums
    for energy comparisons, since many valid stochastic paths contribute
    little or nothing while the surviving paths carry extra weight.
    """
    groups = collections.defaultdict(list)
    for _, _, names, values in receiver_groups(data, baseline):
        lit, reference, total, stock_total = values
        ratio = values if aggregate else (lit / reference, total / stock_total)
        for name in names:
            groups[name].append(ratio)
    if aggregate:
        result = {}
        for name, values in groups.items():
            diffuse_sum, reference_sum, total_sum, stock_sum = map(math.fsum, zip(*values))
            result[name] = len(values), diffuse_sum / reference_sum, total_sum / stock_sum
        return result
    return {name: (len(values), *map(statistics.median, zip(*values))) for name, values in groups.items()}


def matched_diffuse(data, baseline):
    return {name: (n, diffuse) for name, (n, diffuse, _) in matched_lighting(data, baseline).items()}


def compare_visibility(data, baseline):
    """Compare corresponding receivers without assuming exact frame lock."""
    if data[3][0] < 6 or baseline[3][0] or data[3][1:3] != baseline[3][1:3]:
        raise ValueError("Provide a ray capture and a mode 0 baseline at the same extent")
    # Distinct captures have jitter and may have character or camera motion.
    # Ignore mismatched materials, moving silhouettes and grazing normals.
    count = collections.Counter()
    sums = [0., 0.]
    daylight = has_sun(data)
    for ray, original in zip(pixels(data), pixels(baseline)):
        if (ray[0][3] == 1 or ray[0][3] != original[0][3] or
                math.dist(ray[0][:3], original[0][:3]) > max(.08, original[5][2] * .012) or
                math.dist(ray[1], original[1]) > .25):
            continue
        if not daylight:
            count["no_sun"] += 1
            continue
        if original[5][0] < 0:
            count["no_sun_mask"] += 1
            continue
        if original[5][1] < .05:
            continue
        visible = ray[5][3] == 0
        trans = original[5][0]
        count["matched"] += 1
        sums[0] += visible
        sums[1] += trans
        if .2 < trans < .8:
            count["penumbra"] += 1
        elif visible and trans <= .2:
            count["open_only_in_rays"] += 1
        elif not visible and trans >= .8:
            count["blocked_only_in_rays"] += 1
        else:
            count["agree"] += 1
    if count["matched"]:
        print("sun visibility, ray and stock", show(v / count["matched"] for v in sums), dict(count))
    elif count["no_sun"]:
        print("No directional light in the traced scene, skipping sun visibility comparison")
    elif count["no_sun_mask"]:
        print("Stock directional shadow mask absent, skipping sun visibility comparison")
    else:
        raise ValueError("No matching receivers")
    if data[3][0] == 8:
        regions = lighting_regions(data, baseline)
        if regions:
            print(f"Matched regions outside 0.4–2.5× stock = {len(regions)} (largest absolute differences first)")
            for x, y, n, ratio, delta in regions[:3]:
                print(f"  near ({x}, {y}) n={n} summed ReSTIR/stock={ratio:.3f} "
                      f"mean linear difference={delta:+.3g}")
        contacts = short_shadows(data, baseline)
        if contacts:
            print(f"Dark contact samples in stock sunlight = {len(contacts)}")
            for x, y, distance, ratio in contacts[:3]:
                print(f"  --cell {x} {y} blocker={1000*distance:.2f} mm diffuse ReSTIR/stock={ratio:.3f}")
        energy = matched_lighting(data, baseline, aggregate=True)
        for name, (n, diffuse, total) in matched_lighting(data, baseline).items():
            _, mean_diffuse, mean_total = energy[name]
            print(f"Matched {name} n={n} median diffuse ReSTIR/stock={diffuse:.3f} "
                  f"diffuse+specular ReSTIR/stock={total:.3f} "
                  f"summed diffuse ReSTIR/stock={mean_diffuse:.3f} "
                  f"summed diffuse+specular ReSTIR/stock={mean_total:.3f}")


def summarize(directory, emitters, sample, require_dark=False, baseline=None, peak_threshold=None):
    data = read(directory)
    check_energy(data, require_dark)
    trace = directory / "trace.txt"
    if trace.is_file():
        check_instances(data, trace.read_text())
    transport_summary(data)
    peak_summary(data, peak_threshold)
    volume_summary(data)
    if baseline:
        compare_visibility(data, read(baseline))
    if data[3][0] == 0:
        print("baseline pre-exposure", data[0][3])
        print("solar direction", show(data[2][:3]))
        if sample:
            x, y = sample
            if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
                raise ValueError("Use a probe cell in 0..63 by 0..35")
            i = OFFSET + 6 * (y * WIDTH + x)
            for name, row in zip(("position, type", "normal, channel", "base, roughness", "diffuse", "specular",
                                  "sun visibility, N.L, distance"), data[i:i+6]):
                print(name, show(row))
            if data[1][3] and len(data) >= ENERGY:
                print("caster distances by cascade", show(data[EXTRA+LIGHTS+y*WIDTH+x]))
        else:
            if data[1][3] and len(data) >= ENERGY:
                blockers = [next((a for a in record if a > -1e4), None)
                            for record, p in zip(data[EXTRA+LIGHTS:ENERGY], pixels(data))
                            if p[5][0] <= .2 and p[0][3] != 1 and p[5][1] > .05]
                matches = sorted(x for x in blockers if x is not None)
                if matches:
                    print("blocked receivers in cascades", len(matches), "of", len(blockers),
                          "p10/50/90 distances", show(matches[int(p*(len(matches)-1))] for p in (.1,.5,.9)))
            front = [p for p in pixels(data) if p[5][1] > 0.05 and p[0][3] != 1]
            if front:
                print("sun-facing samples", len(front), "average visibility",
                      round(statistics.mean(p[5][0] for p in front), 4))
                print("mean diffuse red", statistics.mean(p[3][0] for p in front))
        return
    print("sun RGB and pre-exposure", show(data[0]))
    if len(data) > SOLAR:
        print("clear sun RGB and cloud transmission", show(data[SOLAR]))
        print("direct and atmospheric directions", show(data[SOLAR+1][:3]), show(data[SOLAR+6][:3]))
        print("atmosphere and cloud controls", show(data[SOLAR+4]))
        print("cloud transmission before projection", show([data[SOLAR+11][3]]))
        print("solar tint and override", show(data[SOLAR+5]))
    print("zenith RGB and history flag", show(data[2]))
    print("point, spot, total, frame", show(data[1]))
    if emitters:
        for j, record in enumerate(sources(data)):
            print(label(record[0]), "RGB", show(record[0][:3]), "direction or position, medium",
                  show(record[1]), "properties", show(record[2]), show(record[3]),
                  "shadow flags/weight/fill " + show(data[EXTRA + j][:3]) if len(data) > EXTRA else "")
    if sample:
        x, y = sample
        if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
            raise ValueError("Use a probe cell in 0..63 by 0..35")
        i = OFFSET + 6 * (y * WIDTH + x)
        for key, row in zip(("pos, type", "normal, channel", "base, roughness", "diffuse, local",
                             "specular, GI age", "blocker, base, triangle, distance"), data[i:i+6]):
            print(key, show(row))
        if len(data) > FACES:
            sun, bounce, camera, distance = data[FACES + y * WIDTH + x]
            side = {-1: "back", 0: "miss", 1: "front"}
            print("triangle side at sun and bounce hits", side[sun], side[bounce])
            if camera > 0:
                print(f"camera hits instance {int(camera)-1} at {distance:.3g} m in front of the surface")
        if len(data) > EXTRA:
            print("local open/rays/linked/fill", show(data[EXTRA + LIGHTS + y * WIDTH + x]))
        if len(data) > RECOVERY:
            index = y * WIDTH + x
            lamp, lost, distance, cosine = data[BLOCKERS + index]
            if lost > 0:
                print("strongest blocked light", label((0, 0, 0, lamp)),
                      "lost, first hit distance, N.L", show((lost, distance, cosine)))
                print("recovered near 2/8/25 cm, far 25 cm", show(data[RECOVERY + index]))
                if len(data) > CARDS:
                    print("cutouts only near 2/8/25 cm, any distance", show(data[CARDS + index]))
        if len(data) > CELLS:
            print("local count/positive/mass/weight", show(data[CELLS + y * WIDTH + x]))
        return
    if len(data) > EXTRA:
        print("local open/rays/linked/fill", show(statistics.mean(v) for v in zip(*data[EXTRA+LIGHTS:ENERGY])))
    if len(data) > CELLS:
        cells = [r for r in data[CELLS:TRANSPORT] if r[0] >= 0]
        counts = collections.Counter(int(r[0]) for r in cells)
        print("Local light counts", dict(sorted(counts.items())))
        print("Local sampling", len(cells), "receivers,", sum(r[1] > 0 for r in cells),
              "with positive targets,", sum(r[2] > 1 for r in cells), "with reused samples")
    q = list(pixels(data))
    print("material classes", dict(collections.Counter(int(p[0][3]) for p in q)))
    print("mean diffuse red", statistics.mean(p[3][0] for p in q))
    print("mean specular red", statistics.mean(p[4][0] for p in q))
    print("sun occluder by instance", collections.Counter(int(p[5][0]) for p in q if p[5][3]).most_common(10))
    ranges = list(draw_ranges(directory))
    blockers = collections.Counter()
    feedback = feedback_count(directory, data)
    missing = missing_streams(data, ranges, feedback)
    if missing:
        print("Unresolved stream materials", missing.most_common(12))
    for pos, norm, base, diff, spec, hit in q:
        if hit[0] >= feedback or not hit[3]:
            continue
        for kind, a, b, name in ranges:
            if kind == bool(hit[1]) and a <= hit[2] < b:
                blockers[name] += 1
                break
    print("stream blockers", blockers.most_common(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(".local/test/run"))
    parser.add_argument("--emitters", action="store_true")
    parser.add_argument("--require-dark", action="store_true",
                        help="Require mode 14 and zero diffuse and specular in the full linear targets")
    parser.add_argument("--cell", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--baseline", type=Path, help="Compare visibility and linear lighting against a matching mode 0 capture")
    parser.add_argument("--peak-threshold", type=float, metavar="LEVEL",
                        help="Count interleaved groups with peaks above LEVEL and report the dominant term")
    args = parser.parse_args()
    summarize(args.folder, args.emitters, args.cell, args.require_dark, args.baseline, args.peak_threshold)
