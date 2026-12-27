#!/usr/bin/env python3
"""Compare incident fog light at a fixed camera across opt-in frame captures."""
import argparse
import json
import math
from pathlib import Path
import statistics
import struct

import probes


def sample(folder):
    with (folder / "trace.txt").open() as trace:
        header = trace.readline().split()
    if len(header) != 2 or header[0] != "frame":
        raise ValueError(f"Missing frame number in {folder}")
    data = probes.read(folder)
    if len(data) < probes.PEAKS:
        raise ValueError(f"Missing volume data in {folder}")
    field = data[probes.VOLUME:probes.VOLUME + probes.WIDTH * probes.HEIGHT]
    return int(header[1]), tuple(data[3][:3]), columns(field, folder)


def series(file):
    """Read consecutive, exposure-independent columns from the GPU sequence."""
    header = struct.Struct("<IIIIQ")
    with file.open("rb") as stream:
        w, h, count, mode, first = header.unpack(stream.read(header.size))
        if (w, h, count) != (probes.WIDTH, probes.HEIGHT, 64) or mode not in (0, 6, 7, 8, 14):
            raise ValueError(f"Unknown fog series in {file}")
        if file.stat().st_size not in (header.size + count*w*h*n for n in (32, 48)):
            raise ValueError(f"Incomplete fog series in {file}")
        frames = []
        for i in range(count):
            values = list(struct.iter_unpack("<4f", stream.read(w*h*32)))
            frames.append((first+i, (mode, w, h), columns(values[:w*h], file)))
    return frames


def motion(columns, floor=0, minimum_motion=0, column_light=None):
    """Compare integrated incident light on the same visible part of each ray."""
    if not all(math.isfinite(v) and v >= 0 for v in (floor, minimum_motion)):
        raise ValueError("Invalid light or motion threshold")
    differences, displacements = [], []
    # Only the shared segment is measurable. Keep weak matches separate
    # so a sliver of history cannot dominate the main stability metric.
    partial = {"under_5_percent": [], "5_to_20_percent": [], "20_to_80_percent": []}
    dark = bright = low_overlap = no_overlap = total = 0
    for index, (new, old, fraction, displacement) in enumerate(columns):
        if not (all(math.isfinite(v) and v >= 0 for v in (new, old, fraction, displacement))
                and fraction <= 1.0001):
            raise ValueError("Invalid reprojected fog sample")
        total += 1
        low_overlap += fraction < .8
        no_overlap += fraction == 0
        if fraction == 0 or displacement < minimum_motion or max(old, new) <= floor:
            continue
        difference = abs(new-old) / (.5*(old+new))
        if fraction < .8:
            key = ("under_5_percent" if fraction < .05 else
                   "5_to_20_percent" if fraction < .2 else "20_to_80_percent")
            partial[key].append((difference, index, fraction, new, old))
            continue
        displacements.append(displacement)
        differences.append(difference)
        dark += new < .4*old
        bright += old < .4*new
    if not differences:
        raise ValueError("No lit columns with sufficient overlap and motion")
    edges = {}
    for key, values in partial.items():
        if not values:
            continue
        change, index, fraction, new, old = max(values)
        edges[key] = dict(matched=len(values), symmetric_relative_change=percentiles(v[0] for v in values),
                          below_40_percent_of_prior=sum(a < .4*b for _, _, _, a, b in values),
                          above_250_percent_of_prior=sum(b < .4*a for _, _, _, a, b in values),
                          worst=dict(index=index, overlap=fraction, current=new, previous=old, change=change))
        if column_light is not None:
            # Convert the change in mean radiance over the shared segment to
            # a change in the column mean. The rest of the ray is unknown.
            fractions = []
            for _, i, shared, a, b in values:
                whole = column_light(i)
                if not math.isfinite(whole) or whole < 0:
                    raise ValueError("Invalid column light")
                ratio = shared * abs(a-b) / whole if whole > floor else None
                if i == index:
                    edges[key]["worst"]["column_fraction"] = ratio
                if ratio is not None:
                    fractions.append(ratio)
            edges[key]["column_fraction"] = dict(
                measured=len(fractions), at_or_below_floor=len(values)-len(fractions),
                **(percentiles(fractions) if fractions else {}))
    return dict(column_pairs=total, low_overlap=low_overlap, no_overlap=no_overlap, partial_overlap=edges,
                matched=len(differences),
                minimum_light=floor, minimum_motion=minimum_motion,
                displacement_in_grid_cells=percentiles(displacements),
                symmetric_relative_change=percentiles(differences),
                below_40_percent_of_prior=dark, above_250_percent_of_prior=bright)


def reprojected(file, floor=0, minimum_motion=0):
    """The first recorded frame has no predecessor within the series."""
    header = struct.Struct("<IIIIQ")
    with file.open("rb") as stream:
        w, h, count, mode, first = header.unpack(stream.read(header.size))
        if (w, h, count) != (probes.WIDTH, probes.HEIGHT, 64) or mode not in (0, 6, 7, 8, 14):
            raise ValueError(f"Unknown fog series in {file}")
        size = w*h*16
        if file.stat().st_size != header.size + count * size * 3:
            raise ValueError(f"Missing reprojected samples in {file}")
        # Each frame stores means followed by peaks, then a separate
        # array holds the reprojected samples for the whole sequence.
        stream.seek(2*size, 1)
        means = stream.read((count-1)*2*size)
        stream.seek(size, 1)

        def column_light(index):
            frame, pixel = divmod(index, w*h)
            offset = frame*2*size + pixel*16
            r, g, b = struct.unpack_from("<3f", means, offset)
            if min(r, g, b) < 0:
                raise ValueError("Negative incident light")
            return .2126*r + .7152*g + .0722*b

        report = motion(struct.iter_unpack("<4f", stream.read()), floor, minimum_motion, column_light)
        for group in report["partial_overlap"].values():
            worst = group["worst"]
            offset, pixel = divmod(worst.pop("index"), w*h)
            worst.update(frame=first + 1 + offset, x=pixel % w, y=pixel // w)
        return dict(first=first, last=first+count-1, mode=mode, **report)


def settling(file, floor=0):
    """Measure residual changes after a camera turn in a 64-frame capture."""
    if not math.isfinite(floor) or floor < 0:
        raise ValueError("Invalid light threshold")
    frames = series(file)
    first, (mode, w, h), _ = frames[0]
    count, lanes = len(frames), w*h
    size = lanes * 16
    header = struct.calcsize("<IIIIQ")
    if file.stat().st_size != header + count*size*3:
        raise ValueError(f"Missing reprojected samples in {file}")

    # Ignore the first delta. A brief gap in coverage must not count
    # as a stationary frame, even when the remaining matches are still.
    moving = 0
    start = 1
    lost = [0]*lanes
    with file.open("rb") as stream:
        stream.seek(header + (2*count+1)*size)
        for i in range(1, count):
            motion = []
            for j, (_, _, overlap, shift) in enumerate(struct.iter_unpack("<4f", stream.read(size))):
                if not 0 <= overlap <= 1.0001 or not math.isfinite(shift) or shift < 0:
                    raise ValueError("Invalid fog displacement")
                if overlap < .8:
                    lost[j] = i
                else:
                    motion.append(shift)
            if motion and statistics.median(motion) > .5:
                moving += 1
                start = i+1
            elif len(motion) < .95*lanes:
                start = i+1
    if moving < 3 or count-start < 40:
        raise ValueError("Need a turn followed by at least 40 stationary frames")

    # Use the final half-second at 24 FPS as a reference. Exclude columns
    # that lost coverage or crossed a depth edge after the camera stopped.
    changes = {i: [] for i in (0, 4, 8, 16, 24)}
    steps = []
    for j, ray in enumerate(zip(*(row for _, _, row in frames[start:]))):
        light, end = zip(*ray)
        reference = statistics.fmean(light[-12:])
        if lost[j] >= start or max(end)-min(end) > 1 or reference <= floor:
            continue
        for offset, values in changes.items():
            value = statistics.fmean(light[offset:offset+4])
            values.append(2*abs(value-reference)/(value+reference))
        steps.extend(2*abs(a-b)/(a+b) for a, b in zip(light[:16], light[1:17]) if max(a, b) > floor)
    if not steps:
        raise ValueError("No lit columns with stable depth after the turn")
    return dict(first=first, last=first+count-1, mode=mode, first_still=first+start,
                moving_frames=moving, matched=len(changes[0]), minimum_light=floor,
                change_from_final={i: percentiles(v) for i, v in changes.items()},
                consecutive_change=percentiles(steps))


def columns(data, source):
    if not all(math.isfinite(x) and x >= 0 for row in data for x in row):
        raise ValueError(f"Invalid volume data in {source}")
    if not all(0 < row[3] <= 255 and row[3].is_integer() for row in data):
        raise ValueError(f"Missing or invalid fog depth in {source}")
    # volume_probe removes the 32x encoding and the pre-exposure already.
    return [(.2126*r + .7152*g + .0722*b, z) for r, g, b, z in data]


def percentiles(values, points=(50, 90, 99)):
    ordered = sorted(values)
    def value(p):
        t = p*(len(ordered)-1)
        low, high = math.floor(t), math.ceil(t)
        return ordered[low] + (ordered[high]-ordered[low])*(t-low)
    return {f"p{p}": value(p*.01) for p in points}


_DISTANCES = (5, 15, 25, 35, 50, 90)


def sections(folder, measured=None, profiles=None):
    """Integrate material and incident light using the recorded path lengths."""
    field = folder / "volume.bin"
    material = folder / "medium.bin"
    with field.open("rb") as light, material.open("rb") as mist:
        header, props = light.read(32), mist.read(32)
        if len(header) != 32 or len(props) != 32 or header[:20] != props[:20]:
            raise ValueError(f"Unmatched volume and medium in {folder}")
        w, h, depth, rows, frame, exposure, g, start = struct.unpack("<5I3f", header)
        if (min(w, h, depth, rows) < 1 or rows != 16 or w*depth > 512*128
                or struct.unpack_from("<3I", props, 20) not in ((1, 0, 0), (2, 0, 0))
                or not all(map(math.isfinite, (exposure, g, start))) or exposure <= 0):
            raise ValueError(f"Unknown cross-section format in {folder}")
        trace = folder / "trace.txt"
        if trace.is_file():
            with trace.open() as file:
                if file.readline().split() != ["frame", str(frame)]:
                    raise ValueError(f"Fog frame disagrees with trace in {folder}")
        count = w*rows*depth
        if field.stat().st_size != 32+count*16 or material.stat().st_size != 32+count*8:
            raise ValueError(f"Incomplete cross sections in {folder}")
        transmitted, scattered, received = [], [], []
        empty = clipped = dark = 0
        for row in range(rows):
            # The lighting kernel writes depth first. Image copies store X first.
            sources = light.read(w*depth*16)
            coefficients = mist.read(w*depth*8)
            for x in range(w):
                near, trans, weight = start, 1., 0.
                red_light = green_light = blue_light = 0.
                layers = 0
                profile = [] if profiles is not None and props[20] == 2 else None
                for z in range(depth):
                    r, green, b, far = struct.unpack_from("<4f", sources, (x*depth+z)*16)
                    # The material outside the visible column is undefined.
                    if far == 0:
                        break
                    sr, sg, sb, sigma = struct.unpack_from("<4e", coefficients, (z*w+x)*8)
                    if (not all(math.isfinite(v) and v >= 0 for v in (r, green, b, sr, sg, sb, sigma))
                            or not math.isfinite(far) or far < near):
                        raise ValueError(f"Invalid volume interval at {x}, row {row}, depth {z}")
                    # Integrate Beer–Lambert attenuation analytically. The stored
                    # coefficients use 8192 units per inverse scene length.
                    dt = far-near
                    sigma /= 8192
                    segment = -math.expm1(-sigma*dt)/sigma if sigma else dt
                    amount = trans*segment/8192
                    density = .2126*sr+.7152*sg+.0722*sb
                    # Record cumulative integrals at exact distances. A single
                    # slice may span several boundaries. Its attenuation must
                    # start at the near end of the slice for every partial sum.
                    if profile is not None:
                        while len(profile) < len(_DISTANCES) and _DISTANCES[len(profile)] <= far:
                            length = max(0., _DISTANCES[len(profile)]-near)
                            part = -math.expm1(-sigma*length)/sigma if sigma else length
                            scale = trans*part/8192
                            total = (.2126*(red_light+scale*sr*r)+.7152*(green_light+scale*sg*green)
                                     +.0722*(blue_light+scale*sb*b))
                            profile.append((weight+scale*density, total))
                    weight += amount*density
                    red_light += amount*sr*r
                    green_light += amount*sg*green
                    blue_light += amount*sb*b
                    trans *= math.exp(-sigma*dt)
                    near = far
                    layers += 1
                if near == start:
                    clipped += 1
                elif weight <= 0:
                    empty += 1
                else:
                    energy = .2126*red_light+.7152*green_light+.0722*blue_light
                    transmitted.append(trans)
                    scattered.append(energy)
                    received.append(energy/weight)
                    dark += energy == 0
                    if profile is not None:
                        profile.append((weight, energy))
                        profiles[(row, x)] = profile
                    if measured is not None:
                        measured[(row, x)] = layers, weight, energy, near, (red_light, green_light, blue_light)
    units = "path length" if props[20] == 2 else "legacy grid depth"
    return dict(frame=frame, grid=[w, h, depth, rows], intervals=units, exposure=exposure,
                measured=len(received), clipped=clipped, empty=empty,
                dark=dark, transmission=percentiles(transmitted) if received else {},
                incident=percentiles(received) if received else {},
                scattered=percentiles(scattered) if received else {})


def _scattered_rgb(pairs, exposure_ratio):
    """Compare integrated RGB energy before and after the camera's pre-exposure."""
    ratios = []
    for channel in range(3):
        reference = math.fsum(a[channel] for a, _ in pairs)
        traced = math.fsum(b[channel] for _, b in pairs)
        ratios.append(traced/reference if reference > 1e-7 else None)
    return dict(columns=len(pairs), scene=ratios,
                pre_exposed=[r*exposure_ratio if r is not None else None for r in ratios])


def _path_bands(profiles, matched):
    """Split every matched ray into intervals, preserving foreground extinction."""
    bands = {}
    rays = [[profile[k] for k in matched] for profile in profiles]
    totals = [math.fsum(p[-1][1] for p in group) for group in rays]
    for i, lo in enumerate((0, *_DISTANCES)):
        # When a ray ends inside a band its last entry is the partial integral.
        # Subsequent bands get zero from that ray, including at a clipped edge.
        def interval(group, channel):
            return math.fsum(p[i][channel]-(p[i-1][channel] if i else 0.)
                             for p in group if len(p) > i)

        weights = [interval(group, 0) for group in rays]
        energy = [interval(group, 1) for group in rays]
        if max(weights) <= 0 and max(energy) <= 0:
            continue
        name = f"{lo}_to_{_DISTANCES[i]}m" if i < len(_DISTANCES) else f"{lo}m_and_over"
        incident = [e/w if w > 1e-7 else None for w, e in zip(weights, energy)]
        bands[name] = dict(weight=weights, scattered=energy, incident=incident,
                           share=[e/t if t > 1e-7 else None for e, t in zip(energy, totals)])
    return bands


def compare_sections(reference, candidate):
    """Separate changes in illumination from changes in density at a fixed camera."""
    columns = [{}, {}]
    profiles = [{}, {}]
    reports = [sections(folder, subset, profile)
               for folder, subset, profile in zip((reference, candidate), columns, profiles)]
    stock, replacement = reports
    if stock["grid"] != replacement["grid"] or stock["intervals"] != replacement["intervals"]:
        raise ValueError("Mismatched fog grid or depth units")
    ratios = {"weight": [], "incident": [], "scattered": []}
    bands = {"all": []}
    matched = []
    for key in columns[0].keys() & columns[1].keys():
        depth, weight, energy, distance, rgb = columns[0][key]
        other_depth, other_weight, other_energy, _, other_rgb = columns[1][key]
        if abs(depth-other_depth) > 1 or min(weight, other_weight, energy) <= 1e-7:
            continue
        # A long view can acquire a colour cast that is nearly invisible
        # in the median over the whole scene. Group by the reference
        # column's end distance, keeping the complete integral in each.
        matched.append(key)
        bands["all"].append((rgb, other_rgb))
        if stock["intervals"] == "path length":
            band = ("under_15m" if distance < 15 else "15_to_40m" if distance < 40 else
                    "40_to_90m" if distance < 90 else "90m_and_over")
            bands.setdefault(band, []).append((rgb, other_rgb))
        ratios["weight"].append(other_weight/weight)
        ratios["scattered"].append(other_energy/energy)
        ratios["incident"].append((other_energy/other_weight)/(energy/weight))
    if not ratios["incident"]:
        raise ValueError("No lit reference columns matched the candidate")
    exposure_ratio = replacement["exposure"]/stock["exposure"]
    return dict(reference=stock, candidate=replacement, matched=len(matched),
                path_bands=_path_bands(profiles, matched) if profiles[0] else {},
                scattered_rgb={k: _scattered_rgb(v, exposure_ratio) for k, v in sorted(bands.items())},
                dark=sum(v < .25 for v in ratios["incident"]),
                ratios={k: percentiles(v, (1, 10, 50, 90, 99)) for k, v in ratios.items()})


def summarize(frames, floor=0):
    """Exclude changing depth and unlit columns. Inputs must use the same camera."""
    if len(frames) < 3 or not (math.isfinite(floor) and floor >= 0):
        raise ValueError("Supply at least three frames and a nonnegative light threshold")
    ids, formats, samples = zip(*frames)
    if any(b <= a for a, b in zip(ids, ids[1:])) or len(set(formats)) != 1:
        raise ValueError("Use increasing frame numbers in one mode and resolution")
    variation, steps = [], []
    dark = 0
    for column in zip(*samples, strict=True):
        light, end = zip(*column)
        mean = statistics.fmean(light)
        if max(end)-min(end) > 1 or mean <= floor:
            continue
        variation.append(statistics.pstdev(light, mu=mean)/mean)
        steps.extend(abs(b-a)/mean for a, b in zip(light, light[1:]))
        threshold = .4*statistics.median(light)
        dark += sum(v < threshold for v in light)
    if not variation:
        raise ValueError("No lit columns with stable depth")
    return dict(frames=ids, mode=int(formats[0][0]), sample_grid=[probes.WIDTH, probes.HEIGHT],
                minimum_mean=floor, stable_columns=len(variation),
                sample_count=len(variation)*len(ids), below_40_percent_of_median=dark,
                relative_standard_deviation=percentiles(variation),
                relative_change=percentiles(steps))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("captures", nargs="+", type=Path, help="A fog.bin or capture directories in frame order")
    cli.add_argument("--floor", type=float, default=0, help="Minimum mean scene-linear luminance")
    cli.add_argument("--motion", action="store_true", help="Compare overlapping ray segments in fog.bin")
    cli.add_argument("--settling", action="store_true", help="Measure the stationary frames after a turn")
    cli.add_argument("--min-motion", type=float, default=0, help="Minimum displacement in fog cells")
    cli.add_argument("--sections", action="store_true", help="Compare light and fog density in matching volume.bin and medium.bin files")
    cli.add_argument("--compare-sections", action="store_true",
                     help="Compare column ratios at a fixed camera, reference directory first")
    args = cli.parse_args()
    if args.settling:
        if (len(args.captures) != 1 or not args.captures[0].is_file() or args.motion or
                args.min_motion or args.sections or args.compare_sections):
            cli.error("--settling needs one fog.bin and accepts only --floor")
        try:
            print(json.dumps(settling(args.captures[0], args.floor), indent=2))
        except (OSError, ValueError, struct.error) as error:
            cli.error(str(error))
        raise SystemExit
    if args.compare_sections and (args.sections or len(args.captures) != 2):
        cli.error("--compare-sections needs exactly two capture directories")
    if args.sections or args.compare_sections:
        if args.motion or args.floor or args.min_motion or not all(f.is_dir() for f in args.captures):
            cli.error("Cross sections need capture directories without motion or floor options")
        try:
            result = (compare_sections(*args.captures) if args.compare_sections
                      else {str(f): sections(f) for f in args.captures})
            print(json.dumps(result, indent=2))
        except (OSError, ValueError, struct.error) as error:
            cli.error(str(error))
        raise SystemExit
    if args.motion:
        if len(args.captures) != 1 or not args.captures[0].is_file():
            cli.error("--motion needs one fog.bin")
        print(json.dumps(reprojected(args.captures[0], args.floor, args.min_motion), indent=2))
        raise SystemExit
    if args.min_motion:
        cli.error("--min-motion needs --motion")
    if len(args.captures) == 1 and args.captures[0].is_file():
        frames = series(args.captures[0])
    else:
        frames = [sample(folder) for folder in args.captures]
    print(json.dumps(summarize(frames, args.floor), indent=2))
