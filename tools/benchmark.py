#!/usr/bin/env python3
"""Measure a bounded run of the native game and audit submitted frame counts."""
import argparse
import bisect
import csv
import json
import math
import os
import tempfile
from pathlib import Path
import statistics
import time

# Version 7854485 at DLSS Quality. Check pass counters before reading fps.
EXPECTED = {
    "mode": 8, "lighting": 1, "clusters_skipped": 14, "emitter_lists": 1,
    "missed_draws": 0, "stock_programs": 0, "rr": 1, "sr": 0,
    "input_w": 2560, "input_h": 1440, "output_w": 3840, "output_h": 2160,
    "quality": 2,
}


def record(directory, seconds):
    if not 1 <= seconds <= 180:
        raise ValueError("Choose 1 to 180 seconds")
    dest = directory / "timings.tsv"
    prior = dest.stat().st_mtime_ns if dest.is_file() else 0
    flag = directory / "benchmark"
    # The game polls this file and interprets an empty one as 60 seconds.
    # Publish a closed file atomically, retaining exclusive creation semantics.
    with tempfile.TemporaryDirectory(dir=directory, prefix=".benchmark-") as name:
        request = Path(name) / "seconds"
        request.write_text(f"{seconds}\n", encoding="ascii")
        os.link(request, flag)
        start = time.monotonic()
        while time.monotonic() - start < seconds + 20:
            if not flag.exists() and dest.is_file() and dest.stat().st_mtime_ns != prior:
                time.sleep(0.25)
                return dest
            time.sleep(0.2)
        try:
            if request.samefile(flag):
                flag.unlink()
        except FileNotFoundError:
            pass
    raise TimeoutError("No completed run. Check the game, BG3PT_DATA and bg3pt.log")


def read(path):
    with path.open(encoding="ascii") as f:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f, delimiter="\t")]


# Same order as RebuildCause in src/state.hpp.
REBUILD_CAUSES = ("none", "initial", "layout", "displacement", "age", "mask", "refresh",
                  "opaque_space", "masked_space", "visibility", "intervals")


def gpu_interval_groups(rows, spans, *, by_cause=False):
    """Match each RR completion interval to the work in its ending frame."""
    buckets = {}
    for row, ns in zip(rows[1:], spans):
        if row.get("rebuilds") == 1 and not row.get("refits"):
            operation = "rebuild"
        elif row.get("refits") == 1 and not row.get("rebuilds"):
            operation = "refit"
        else:
            operation = "unknown"
        if by_cause:
            if operation != "rebuild":
                continue
            code = row.get("rebuild_cause", 0)
            operation = REBUILD_CAUSES[code] if 0 < code < len(REBUILD_CAUSES) else "unknown"
        elif "caster_jobs" in row and "view_jobs" in row:
            extra = row["caster_jobs"] or row["view_jobs"]
            operation += "_with_uploads" if extra else "_no_uploads"
        buckets.setdefault(operation, []).append(ns)
    result = {}
    for group, values in sorted(buckets.items()):
        values.sort()
        result[group] = {
            "intervals": len(values),
            "over_16_67ms": sum(n > 16_670_000 for n in values),
            "median_ms": statistics.median(values) / 1e6,
            "p99_ms": values[math.ceil(0.99 * len(values)) - 1] / 1e6,
            "worst_ms": values[-1] / 1e6,
        }
    return result


def gpu_intervals(rows):
    # Timestamps follow NGX on the GPU. They show the spacing between
    # completed reconstructions, which may differ from host present calls.
    # Neither is a measurement of physical monitor scanout.
    ends = [r.get("gpu_end_ns", 0) for r in rows]
    elapsed = [r.get("ngx_ns", 0) for r in rows]
    metrics = {"available_frames": sum(bool(t and e) for t, e in zip(ends, elapsed))}
    if metrics["available_frames"] != len(rows):
        return metrics
    spans = [b-a for a, b in zip(ends, ends[1:])]
    if min(spans) <= 0 or min(elapsed) <= 0:
        metrics["nonmonotonic"] = True
        return metrics
    second = 1_000_000_000
    windows = [bisect.bisect_right(ends, t+second) - i - 1
               for i, t in enumerate(ends) if t+second <= ends[-1]]

    def p99(times):
        return sorted(times)[math.ceil(.99*len(times))-1]/1e6

    metrics.update({
        "fps": round(len(spans)*second/(ends[-1]-ends[0]), 3),
        "meets_intervals": (len(spans)*second >= 60*(ends[-1]-ends[0]) and
                            min(windows, default=0) >= 60 and p99(spans) <= 16.67),
        "minimum_rolling_1s": min(windows, default=0),
        "median_ms": statistics.median(spans)/1e6,
        "p99_ms": p99(spans),
        "over_16_67ms": sum(n > 16_670_000 for n in spans),
        "geometry_groups": gpu_interval_groups(rows, spans),
        "rebuild_groups": gpu_interval_groups(rows, spans, by_cause=True),
        "worst_ms": max(spans)/1e6,
        "ngx_median_ms": statistics.median(elapsed)/1e6,
        "ngx_p99_ms": p99(elapsed),
    })
    return metrics


STAGES = ("geometry", "gi", "resolve", "refine", "volume", "sky", "aerial", "emitters")


def time_stats(values):
    times = sorted(values)
    if not times:
        return {"samples": 0}
    return {
        "samples": len(times),
        "median_ms": statistics.median(times)/1e6,
        "p99_ms": times[math.ceil(0.99*len(times))-1]/1e6,
        "worst_ms": times[-1]/1e6,
    }


def frame_gaps(rows):
    """Measure gaps in the timestamp coverage, including work outside the layer."""
    if "geometry_begin_ns" not in rows[0]:
        return {}
    totals, gaps = [], {}
    for previous, row in zip(rows, rows[1:]):
        start, end = previous.get("gpu_end_ns", 0), row.get("gpu_end_ns", 0)
        if not 0 < start < end:
            continue
        spans = [(row.get(k + "_begin_ns", 0), row.get(k + "_ns", 0), k) for k in STAGES]
        ngx = row.get("ngx_ns", 0)
        spans.append((end - ngx, ngx, "ngx"))
        # Partial recordings would charge an unmeasured pass to the gap.
        # The dispatch order is allowed to change. Count overlapping spans once.
        if any(t < start or ns <= 0 or t+ns > end for t, ns, _ in spans):
            continue
        cursor, last, total = start, "previous_ngx", 0
        for t, ns, name in sorted(spans):
            wait = max(0, t - cursor)
            gaps.setdefault(last + "_to_" + name, []).append(wait)
            total += wait
            if t + ns > cursor:
                cursor, last = t + ns, name
        totals.append(total)
    # Queue calls time the CPU and can overlap GPU work. The first call
    # to present follows the first sample, so skip the incomplete interval.
    return {
        "intervals": len(rows)-1,
        "unmeasured_gpu_interval": time_stats(totals),
        "between_stages": {k: time_stats(v) for k, v in sorted(gaps.items())},
        "host_calls": {k: time_stats(r[k + "_ns"] for r in rows[1:] if k + "_ns" in r)
                       for k in ("submit_time", "last_present")},
    }


def stage_timings(rows):
    """Report each timestamped GPU span independently, including incomplete frames."""
    def stats(values):
        return time_stats(n for n in values if n > 0)

    result = {k: stats(r[k + "_ns"] for r in rows) for k in STAGES if k + "_ns" in rows[0]}
    if "geometry" in result:
        for label in ("refits", "rebuilds"):
            result[label] = stats(r["geometry_ns"] for r in rows if r.get(label, 0) > 0)
    return result


def mesh_builds(rows):
    if not all("caster_jobs" in row for row in rows):
        return {}
    totals = {key: sum(row[key] for row in rows) for key in
              ("view_jobs", "caster_jobs", "view_build_tris", "caster_build_tris",
               "terrain_build_tris", "caster_declined")}
    triangles = sorted(r["view_build_tris"] + r["caster_build_tris"] for r in rows)
    return dict(totals, frames=sum(n > 0 for n in triangles),
                peak_triangles=triangles[-1], p99_triangles=triangles[math.ceil(.99*len(triangles))-1])


def analyze(rows):
    if len(rows) < 2:
        raise ValueError("Insufficient presents")
    times = [0] + [r["us"] for r in rows]
    intervals = [b-a for a, b in zip(times, times[1:])]
    if min(intervals) <= 0 or any(b["frame"] != a["frame"]+1 for a, b in zip(rows, rows[1:])):
        raise ValueError("Nonmonotonic timestamps or missing presents")
    n = len(rows)
    elapsed = times[-1]
    # The worst complete one-second window starts just after a present.
    windows = [bisect.bisect_right(times, t+1000000) - i - 1
               for i, t in enumerate(times) if t+1000000 <= elapsed]
    duration_order = sorted(intervals)
    late = [t > 16670 for t in intervals]
    streak = worst = 0
    for missed in late:
        streak = streak+1 if missed else 0
        worst = max(streak, worst)
    mismatches = {field: sum(row[field] != expected for row in rows)
                  for field, expected in EXPECTED.items()}
    # The opacity counter was added after the initial capture format.
    if any("missing_masks" in row for row in rows):
        mismatches["missing_masks"] = sum(row.get("missing_masks") != 0 for row in rows)
    if any("overflow_triangles" in row for row in rows):
        mismatches["overflow_triangles"] = sum(row.get("overflow_triangles") != 0 for row in rows)
    if any("rebuilds" in row or "refits" in row for row in rows):
        mismatches["camera_geometry"] = sum(row.get("rebuilds",0) + row.get("refits",0) != 1 for row in rows)
    # The cloud and aerial passes are recorded by separate workers. A
    # cloud write without camera scattering means a visibly different frame.
    if any("aerial" in row for row in rows):
        mismatches["aerial"] = sum(row.get("aerial") != row.get("cloud", 0) for row in rows)
    avg = n*1e6/elapsed
    p99 = duration_order[math.ceil(0.99*n)-1]/1000
    low = min(windows, default=0)
    gpu = gpu_intervals(rows)
    complete = elapsed >= 60_000_000 and not any(mismatches.values())
    return {
        "frames": n,
        "duration_s": round(elapsed / 1e6, 6),
        "fps": round(avg, 3),
        "minimum_rolling_1s": low,
        "median_ms": statistics.median(intervals)/1000,
        "p99_ms": p99,
        "worst_ms": max(intervals)/1000,
        "frame_limits": sorted({row.get("limit_fps", 0) for row in rows}),
        "pacing_wait_mean_ms": statistics.mean(row.get("pace_us", 0) for row in rows)/1000,
        "over_16_67ms": sum(late),
        "longest_late_streak": worst,
        "frames_with_clouds": sum(row.get("cloud", 0) > 0 for row in rows),
        "frames_with_volumes": sum(row["volume"] > 0 for row in rows),
        "frames_with_aerial": sum(row.get("aerial", 0) > 0 for row in rows) if "aerial" in rows[0] else None,
        "late_cloud_records": sum(row.get("late_cloud", 0) for row in rows) if "late_cloud" in rows[0] else None,
        "frames_with_volume_history": (sum(row.get("volume_history", 0) > 0 for row in rows)
                                       if "volume_history" in rows[0] else None),
        "rr_resets": sum(row.get("rr_reset", 0) for row in rows) if "rr_reset" in rows[0] else None,
        "rr_early_camera": sum(row["rr_early"] for row in rows) if "rr_early" in rows[0] else None,
        "rr_previous_camera": sum(row["rr_previous"] for row in rows) if "rr_previous" in rows[0] else None,
        "gpu_reconstruction": gpu,
        "recovered_masks": sum(r.get("recovered_masks", 0) for r in rows),
        "frames_with_recovered_masks": sum(r.get("recovered_masks", 0) > 0 for r in rows),
        "geometry_rebuilds": sum(r.get("rebuilds", 0) for r in rows),
        "geometry_refits": sum(r.get("refits", 0) for r in rows),
        "displacement_rebuilds": sum(r.get("displacements", 0) for r in rows),
        "rebuild_causes": {name: n for code, name in enumerate(REBUILD_CAUSES)
            if code and (n := sum(row.get("rebuild_cause") == code for row in rows))},
        "camera_triangles_peak": max(r.get("camera_triangles", 0) for r in rows),
        "opaque_triangles_peak": max(r.get("opaque_triangles", 0) for r in rows),
        "masked_triangles_peak": max(r.get("masked_triangles", 0) for r in rows),
        "requested_masked_peak": max(r.get("masked_triangles", 0) + r.get("overflow_triangles", 0)
                                     for r in rows),
        "masked_overflow_frames": sum(bool(r.get("overflow_triangles")) for r in rows),
        "visibility_refits": sum(r.get("entered_triangles", 0) + r.get("hidden_triangles", 0) > 0 for r in rows),
        "entered_triangles_peak": max(r.get("entered_triangles", 0) for r in rows),
        "hidden_triangles_peak": max(r.get("hidden_triangles", 0) for r in rows),
        "particle_builds": sum(r.get("transient_triangles", 0) > 0 for r in rows),
        "particle_triangles_peak": max(r.get("transient_triangles", 0) for r in rows),
        "gpu_stages": stage_timings(rows),
        "frame_gaps": frame_gaps(rows),
        "static_mesh_builds": mesh_builds(rows),
        "passes_gpu_check": complete and gpu.get("meets_intervals", False),
        "forward_draws": sum(row["forward"] for row in rows),
        "unexpected_frames_by_field": {k:v for k,v in mismatches.items() if v},
        "passes_timing_check": complete and avg >= 60 and low >= 60 and p99 <= 16.67,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(".local/test/run"))
    parser.add_argument("--seconds", type=int, help="Record a new measurement in the active game")
    parser.add_argument("--require-pass", action="store_true", help="Fail unless the 60 s timing check passes")
    parser.add_argument("--require-gpu", action="store_true",
                        help="Also test consecutive GPU completions and require all hardware timestamps")
    args = parser.parse_args()
    file = record(args.directory, args.seconds) if args.seconds else args.directory / "timings.tsv"
    summary = analyze(read(file))
    print(json.dumps(summary, indent=2))
    if ((args.require_pass and not summary["passes_timing_check"]) or
            (args.require_gpu and not summary["passes_gpu_check"])):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
