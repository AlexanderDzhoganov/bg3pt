"""Check the qualification script with constructed presentation times."""
import contextlib
import io
import math
import os
import struct
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark import analyze, EXPECTED, record
import probes
import fog
from probes import BOUNCES, EXTRA, OFFSET, OWNERS, draw_ranges, matched_diffuse, matched_lighting, missing_streams


def frames(fps, duration):
    return [dict(EXPECTED, us=round(frame * 1_000_000 / fps), frame=frame, volume=1, forward=7)
            for frame in range(1, fps*duration+1)]


class Benchmark(unittest.TestCase):
    def test_duration_available_on_first_poll(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            flag, timings = folder / "benchmark", folder / "timings.tsv"
            link = os.link

            def render(request, target):
                link(request, target)
                self.assertEqual(flag.read_bytes().strip(), b"37")
                flag.unlink()
                timings.touch()

            with patch("benchmark.os.link", render), patch("benchmark.time.sleep"):
                self.assertEqual(record(folder, 37), timings)
            self.assertEqual(list(folder.iterdir()), [timings])

    def test_busy_or_replaced_request_survives(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            flag = folder / "benchmark"
            flag.write_bytes(b"9\n")
            with self.assertRaises(FileExistsError):
                record(folder, 37)
            self.assertEqual(flag.read_bytes(), b"9\n")
            flag.unlink()

            def replace(_):
                flag.unlink()
                flag.write_bytes(b"37\n")

            with patch("benchmark.time.monotonic", side_effect=[0, 1, 100]), patch("benchmark.time.sleep", replace):
                with self.assertRaises(TimeoutError):
                    record(folder, 37)
            self.assertEqual(list(folder.iterdir()), [flag])
            flag.unlink()
            with patch("benchmark.time.monotonic", side_effect=[0, 100]), self.assertRaises(TimeoutError):
                record(folder, 37)
            self.assertEqual(list(folder.iterdir()), [])

    def test_fog_rgb_by_distance(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            stock, pt = folder/"stock", folder/"pt"
            dims = (4, 16, 1, 16, 381)
            for root, exposure in ((stock, .01), (pt, .02)):
                root.mkdir()
                # No light in the reference red channel. Only the
                # farthest columns change blue intensity.
                cells = [struct.pack("<4f", 0, 1, 2 if root == pt and d >= 90 else 1, d)
                         for d in (4, 15, 40, 90)]
                (root/"volume.bin").write_bytes(struct.pack("<5I3f", *dims, exposure, 0, 0)
                                                 + b"".join(cells)*16)
                (root/"medium.bin").write_bytes(struct.pack("<8I", *dims, 2, 0, 0)
                                                 + struct.pack("<4e", 8192, 8192, 8192, 0)*64)
            colors = fog.compare_sections(stock, pt)["scattered_rgb"]
            self.assertEqual(colors["all"]["columns"], 64)
            self.assertAlmostEqual(colors["all"]["scene"][2], 1+90/149)
            for band in ("under_15m", "15_to_40m", "40_to_90m"):
                self.assertEqual(colors[band]["columns"], 16)
                self.assertEqual(colors[band]["pre_exposed"], [None, 2, 2])
            self.assertEqual(colors["90m_and_over"]["scene"], [None, 1, 2])
            self.assertEqual(colors["90m_and_over"]["pre_exposed"], [None, 2, 4])
            for root in (stock, pt):
                path = root/"medium.bin"
                path.write_bytes(struct.pack("<8I", *dims, 1, 0, 0)+path.read_bytes()[32:])
            legacy = fog.compare_sections(stock, pt)
            self.assertEqual(list(legacy["scattered_rgb"]), ["all"])
            self.assertEqual(legacy["path_bands"], {})

    def test_energy_along_ray(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            stock, pt = folder/"stock", folder/"pt"
            dims = (1, 16, 2, 16, 1001)
            for root, values in ((stock, (2., 2.)), (pt, (1., 3.))):
                root.mkdir()
                # Both views have the same integrated light and endpoint.
                # The second slice starts on one boundary and crosses another.
                cells = [struct.pack("<4f", value, value, value, distance)
                         for value, distance in zip(values, (15., 30.))]
                (root/"volume.bin").write_bytes(struct.pack("<5I3f", *dims, 1, 0, 0)+b"".join(cells)*16)
                (root/"medium.bin").write_bytes(struct.pack("<8I", *dims, 2, 0, 0)
                                                 + struct.pack("<4e", 8192, 8192, 8192, 0)*32)
            report = fog.compare_sections(stock, pt)
            bands = report["path_bands"]
            self.assertEqual(list(bands), ["0_to_5m", "5_to_15m", "15_to_25m", "25_to_35m"])
            for i in range(2):
                self.assertAlmostEqual(sum(b["scattered"][i] for b in bands.values()), 16*60)
                self.assertAlmostEqual(sum(b["share"][i] for b in bands.values()), 1)
            self.assertAlmostEqual(bands["0_to_5m"]["incident"][1], 1)
            self.assertAlmostEqual(bands["25_to_35m"]["incident"][1], 3)
            self.assertAlmostEqual(bands["25_to_35m"]["weight"][1], 5*16)

            # A single absorbing slice spans three boundaries. Each part
            # inherits the transmission from all the fog in front of it.
            for root in (stock, pt):
                cells = struct.pack("<4f", 1, 1, 1, 30) + bytes(16)
                (root/"volume.bin").write_bytes(struct.pack("<5I3f", *dims, 1, 0, 0)+cells*16)
                (root/"medium.bin").write_bytes(struct.pack("<8I", *dims, 2, 0, 0)
                                                 + struct.pack("<4e", 512, 512, 512, 512)*32)
            bands = fog.compare_sections(stock, pt)["path_bands"]
            for band, lo, hi in zip(bands.values(), (0, 5, 15, 25), (5, 15, 25, 30)):
                self.assertAlmostEqual(band["scattered"][0], 16*(math.exp(-lo/16)-math.exp(-hi/16)))
            self.assertAlmostEqual(sum(b["share"][0] for b in bands.values()), 1)

            # A dark candidate still has a measured density. Its share
            # of the total is undefined, even with lit reference samples.
            cells = struct.pack("<4f", 0, 0, 0, 30) + bytes(16)
            (pt/"volume.bin").write_bytes(struct.pack("<5I3f", *dims, 1, 0, 0)+cells*16)
            dark = fog.compare_sections(stock, pt)["path_bands"]
            self.assertEqual(list(dark), list(bands))
            self.assertEqual(dark["5_to_15m"]["incident"][1], 0)
            self.assertIsNone(dark["5_to_15m"]["share"][1])

    def test_medium_sections(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            # Two columns. Only the second depth sample of the first column
            # has density. Undefined material after the depth limit is ignored.
            dims = (2, 16, 2, 16, 741)
            header = struct.pack("<5I3f", *dims, .01, 0, 0)
            a = struct.pack("<4f", 1, 1, 1, 1)
            b = struct.pack("<4f", 3, 3, 3, 3)
            field = folder / "volume.bin"
            field.write_bytes(header + (a+b+a+bytes(16))*16)
            medium = folder / "medium.bin"
            pattern = (bytes(16) + struct.pack("<4e", 4096, 4096, 4096, 8192)
                       + struct.pack("<4e", math.nan, 0, 0, 0))
            data = struct.pack("<8I", *dims, 1, 0, 0) + pattern*16
            medium.write_bytes(data)
            result = fog.sections(folder)
            self.assertEqual((result["measured"], result["empty"], result["dark"]), (16, 16, 0))
            self.assertAlmostEqual(result["incident"]["p50"], 3)
            self.assertAlmostEqual(result["transmission"]["p50"], math.exp(-2))
            self.assertAlmostEqual(result["scattered"]["p50"], 1.5*(1-math.exp(-2)))
            self.assertEqual(result["intervals"], "legacy grid depth")
            data = struct.pack("<8I", *dims, 2, 0, 0) + pattern*16
            medium.write_bytes(data)
            self.assertEqual(fog.sections(folder)["intervals"], "path length")
            reference = folder / "reference"
            reference.mkdir()
            (reference / "volume.bin").write_bytes(field.read_bytes())
            with self.assertRaisesRegex(ValueError, "units"):
                (reference / "medium.bin").write_bytes(struct.pack("<8I", *dims, 1, 0, 0)+pattern*16)
                fog.compare_sections(reference, folder)
            (reference / "medium.bin").write_bytes(data)
            # Same medium and depth, with half the incident light.
            half = struct.pack("<4f", 1.5, 1.5, 1.5, 3)
            field.write_bytes(header + (a+half+a+bytes(16))*16)
            matched = fog.compare_sections(reference, folder)
            self.assertEqual((matched["matched"], matched["dark"]), (16, 0))
            self.assertEqual(matched["ratios"]["weight"]["p50"], 1.)
            self.assertEqual(matched["ratios"]["incident"]["p10"], .5)
            self.assertEqual(matched["ratios"]["scattered"]["p90"], .5)
            # Lighting held fixed while reducing the scattering coefficient.
            field.write_bytes((reference / "volume.bin").read_bytes())
            medium.write_bytes(data[:32] + (bytes(16) + struct.pack("<4e", 2048, 2048, 2048, 8192) + pattern[-8:])*16)
            matched = fog.compare_sections(reference, folder)
            self.assertEqual(matched["ratios"]["weight"]["p1"], .5)
            self.assertEqual(matched["ratios"]["incident"]["p99"], 1.)
            self.assertEqual(matched["ratios"]["scattered"]["p50"], .5)
            trace = folder / "trace.txt"
            trace.write_text("frame 740\n")
            with self.assertRaisesRegex(ValueError, "disagrees"):
                fog.sections(folder)
            trace.write_text("frame 741\n")
            for invalid in (data[:-1], data[:16]+bytes(4)+data[20:], data[:20]+bytes(12)+data[32:],
                            data[:48]+struct.pack("<e", math.inf)+data[50:]):
                medium.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    fog.sections(folder)

    def test_direct_sun_probe(self):
        with TemporaryDirectory() as name:
            path = Path(name)
            raw = path / "lighting.bin"
            raw.write_bytes(bytes(16 * probes.SOLAR))
            probes.check_solar(probes.read(path))  # Earlier captures have no appendix.
            raw.write_bytes(bytes(16 * (probes.SOLAR + 1)))
            with self.assertRaisesRegex(ValueError, "Incomplete lighting"):
                probes.read(path)
            raw.write_bytes(bytes(16 * (probes.SOLAR + 12)))
            data = probes.read(path)
        data[3] = 8, 3840, 2160, 1
        data[0] = 3, 2, 1, .001
        data[probes.SOLAR] = 12, 8, 4, .25
        probes.check_solar(data)
        for t in (0., .5, 1.1, float("nan")):
            data[probes.SOLAR] = 12, 8, 4, t
            with self.assertRaisesRegex(ValueError, "cloud transmission"):
                probes.check_solar(data)

    def test_interleaved_peaks(self):
        n = probes.WIDTH * probes.HEIGHT
        data = [(0.,) * 4] * (probes.PEAKS + 7 * n)
        data[3] = 8, 3840, 2160, 1
        data[probes.ENERGY+5] = 6, 20, 0, 3600
        data[probes.PEAKS+5] = 5, 36, 133, 72
        data[probes.PEAKS+n+5] = 1, 4, 1, .2
        data[probes.PEAKS+4*n+5] = 16, 4, 0, 1
        self.assertEqual(list(probes.peak_records(data, 0)), [(6, 5, (1, 4, 1))])
        self.assertEqual(list(probes.peak_records(data, 1)), [(20, 5, (16, 4, 0))])
        data[probes.PEAKS+5] = 5, 36, 134, 72
        with self.assertRaises(ValueError):
            list(probes.peak_records(data, 1))
        data[probes.PEAKS+n+5] = 1, 3, 1, .2
        with self.assertRaises(ValueError):
            list(probes.peak_records(data, 0))

    def test_fog_temporal_variation(self):
        # Exclude changing depth and dark columns from the relative metric.
        samples = [(i, (8, 3840, 2160), [(value, 12), (1, 7), (15, 2*i)])
                   for i, value in enumerate((10, 2, 10), 1)]
        stats = fog.summarize(samples, 2)
        self.assertEqual(stats["stable_columns"], 1)
        self.assertEqual(stats["below_40_percent_of_median"], 1)
        self.assertAlmostEqual(stats["relative_change"]["p90"], 24/22)
        self.assertAlmostEqual(stats["relative_standard_deviation"]["p50"], 8*2**.5/22)
        for bad in (samples[:2], samples[::-1], samples + [(4, (7, 3840, 2160), samples[-1][2])]):
            with self.assertRaises(ValueError):
                fog.summarize(bad)
        with self.assertRaises(ValueError):
            fog.summarize(samples, 100)

    def test_reprojected_light(self):
        samples = [(6, 10, 1, 2), (1, 8, .91, 4), (8, 1, .95, 4), (0, 10, .45, 70),
                   (0, 0, 1, 7), (0, 8, .8, .03)]
        report = fog.motion(samples, 2, .5)
        self.assertEqual(report["matched"], 3)
        self.assertEqual(report["low_overlap"], 1)
        self.assertEqual(report["below_40_percent_of_prior"], 1)
        self.assertEqual(report["above_250_percent_of_prior"], 1)
        self.assertAlmostEqual(report["symmetric_relative_change"]["p50"], 14/9)
        for bad in [(0, 0, 1.1, 4), (1, 1, .7, float("nan")), (-1, 1, .7, 4)]:
            with self.assertRaises(ValueError):
                fog.motion(samples + [bad])
        with self.assertRaises(ValueError):
            fog.motion(samples, minimum_motion=5)

    def test_turn_settling(self):
        with TemporaryDirectory() as name:
            path = Path(name) / "fog.bin"
            w, h, count, first = 64, 36, 64, 700
            def record(turn):
                with path.open("wb") as file:
                    file.write(struct.pack("<IIIIQ", w, h, count, 8, first))
                    for i in range(count):
                        v = 12 if i < 12 else 4
                        file.write(struct.pack("<4f", v, v, v, 5))
                        # One moving edge, one column with a hole, the rest dark.
                        file.write(struct.pack("<4f", 8, 8, 8, 2 if i == 22 else 6))
                        file.write(struct.pack("<4f", 8, 8, 8, 6))
                        file.write(struct.pack("<4f", 0, 0, 0, 1)*(w*h-3))
                        file.write(bytes(w*h*16))
                    for i in range(count):
                        # A stale delta at the start has no predecessor.
                        if not i:
                            file.write(bytes([255])*(w*h*16))
                            continue
                        delta = struct.pack("<4f", 1, 1, 1, 4 if i < turn else .08)
                        file.write(delta*2)
                        file.write(delta if i != 20 else bytes(16))
                        file.write(delta*(w*h-3))

            record(8)
            report = fog.settling(path, 1)
            self.assertEqual((report["first_still"], report["matched"]), (708, 1))
            self.assertAlmostEqual(report["change_from_final"][0]["p99"], 1.)
            self.assertAlmostEqual(report["change_from_final"][4]["p99"], 0.)
            self.assertAlmostEqual(report["consecutive_change"]["p99"], .85)
            for floor in (6, -1, float("nan")):
                with self.assertRaises(ValueError):
                    fog.settling(path, floor)
            start = struct.calcsize("<IIIIQ") + w*h*16*(2*count+1)
            with path.open("r+b") as output:
                output.seek(start)
                output.write(struct.pack("<4f", 0, 0, 1, float("nan")))
            with self.assertRaises(ValueError):
                fog.settling(path)
            with path.open("r+b") as output:
                output.truncate(start-w*h*16)
            with self.assertRaises(ValueError):
                fog.settling(path)
            for turn in (1, 26):
                record(turn)
                with self.assertRaises(ValueError):
                    fog.settling(path)

    def test_partial_coordinates(self):
        with TemporaryDirectory() as name:
            path = Path(name) / "fog.bin"
            w, h, count, first = 64, 36, 64, 700
            with path.open("wb") as file:
                file.write(struct.pack("<IIIIQ", w, h, count, 8, first))
                start = file.tell() + 2 * count * w * h * 16
                file.truncate(start + count * w * h * 16)
                # The first block has no predecessor. Skip it even if stale.
                file.seek(start)
                file.write(struct.pack("<4f", 0, 100, .1, 1))
                file.seek(start + w * h * 16)
                file.write(struct.pack("<4f", 10, 10, 1, 1))
                file.seek(start + ((6*h + 11)*w + 17)*16)
                file.write(struct.pack("<4f", 6, 8, .15, 1))
                # Only this column has nonzero light. Peak and previous
                # frame records must not contribute to the denominator.
                file.seek(struct.calcsize("<IIIIQ") + ((2*6*h + 11)*w + 17)*16)
                file.write(struct.pack("<4f", 75, 75, 75, 12))
            report = fog.reprojected(path)
            edge = report["partial_overlap"]["5_to_20_percent"]
            worst = edge["worst"]
            self.assertAlmostEqual(worst["column_fraction"], .004)
            self.assertAlmostEqual(edge["column_fraction"]["p99"], .004)
            self.assertEqual(edge["column_fraction"]["measured"], 1)
            self.assertEqual((worst["frame"], worst["x"], worst["y"]), (first+6, 17, 11))

    def test_dim_column_excluded_from_fraction(self):
        samples = [(6, 6, 1, 1), (10, 0, .04, 1), (10, 8, .04, 1)]
        values = [6, 0, 4]
        report = fog.motion(samples, floor=4, column_light=values.__getitem__)
        edge = report["partial_overlap"]["under_5_percent"]
        self.assertEqual(edge["matched"], 2)
        self.assertIsNone(edge["worst"]["column_fraction"])
        self.assertEqual(edge["column_fraction"], dict(measured=0, at_or_below_floor=2))
        for bad in (-1, float("inf"), float("nan")):
            values[1] = bad
            with self.assertRaises(ValueError):
                fog.motion(samples, column_light=values.__getitem__)

    def test_partial_overlap(self):
        # The origin and end of the grid can become visible in a turn.
        # Only the segment common to both frames has a prior value.
        samples = [(20, 20, .8, 1), (10, 0, 0, 4), (0, 10, .05, .5),
                   (20, 2, .04, 1), (5, 5, .2, .5), (2, 0, .03, 1), (0, 4, .25, .1)]
        report = fog.motion(samples, 2, .5)
        self.assertEqual((report["matched"], report["low_overlap"], report["no_overlap"]), (1, 6, 1))
        self.assertEqual(report["symmetric_relative_change"]["p99"], 0)
        edges = report["partial_overlap"]
        self.assertEqual(edges["under_5_percent"]["above_250_percent_of_prior"], 1)
        self.assertEqual(edges["under_5_percent"]["worst"]["index"], 3)
        self.assertEqual(edges["5_to_20_percent"]["below_40_percent_of_prior"], 1)
        self.assertEqual(edges["20_to_80_percent"]["matched"], 1)

    def test_stochastic_energy_without_sun_mask(self):
        ray = [(0.,) * 4] * EXTRA
        stock = ray.copy()
        ray[0], stock[0] = (1, 1, 1, .25), (1, 1, 1, .5)
        ray[3], stock[3] = (8, 320, 180, 0), (0, 320, 180, 0)
        for i in range(3):
            k = OFFSET + 6 * i
            ray[k] = stock[k] = (1, 2, 3, 0)
            ray[k+1] = stock[k+1] = (0, 1, 0, 1)
            ray[k+2] = stock[k+2] = (.5, .5, .5, .6)
            stock[k+3] = (2, 2, 2, 0)
            stock[k+5] = (-1, -.4, 8, 0)
        ray[OFFSET+15] = (3, 3, 3, 0)
        self.assertEqual(matched_lighting(ray, stock), {"no_sun_mask": (3, 0., 0.)})
        n, diffuse, total = matched_lighting(ray, stock, aggregate=True)["no_sun_mask"]
        self.assertEqual(n, 3)
        self.assertAlmostEqual(diffuse, 1)
        self.assertAlmostEqual(total, 1)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            probes.compare_visibility(ray, stock)
        self.assertIn("mask absent", output.getvalue())
        self.assertNotIn("blocked_only", output.getvalue())

    def test_indoor_receivers(self):
        ray = [(0.,) * 4] * (probes.SOLAR + 1)
        stock = ray.copy()
        ray[0] = stock[0] = (0, 0, 0, 1)
        ray[3], stock[3] = (8, 320, 180, 0), (0, 320, 180, 0)
        for i in range(2):
            k = OFFSET + 6 * i
            ray[k] = stock[k] = (1, 2, 3, 0)
            ray[k+1] = stock[k+1] = (0, 1, 0, 1)
            ray[k+2] = stock[k+2] = (.5, .5, .5, .6)
            ray[k+3] = stock[k+3] = (2, 2, 2, 0)
            stock[k+5] = (1, 1, 8, 0)
        ray[OFFSET+5] = (0, 0, 0, 3)
        self.assertEqual(matched_lighting(ray, stock), {"no_sun": (2, 1., 1.)})
        with contextlib.redirect_stdout(io.StringIO()) as output:
            probes.compare_visibility(ray, stock)
        self.assertIn("No directional light", output.getvalue())
        self.assertNotIn("blocked_only", output.getvalue())
        # A cloud masks the beam at the camera only.
        ray[probes.SOLAR] = (1, 1, 1, 0)
        self.assertEqual(matched_lighting(ray, stock), {"sunlit": (1, 1., 1.)})

    def test_short_shadows(self):
        ray = [(0.,) * 4] * EXTRA
        stock = ray.copy()
        ray[0], stock[0] = (1, 1, 1, .25), (1, 1, 1, .5)
        for i in range(6):
            k = OFFSET + 6 * (probes.WIDTH + i)
            ray[k] = stock[k] = (1, 2, 3, 0)
            ray[k+1] = stock[k+1] = (0, 1, 0, 1)
            ray[k+2] = stock[k+2] = (.5, .5, .5, .6)
            ray[k+3] = (.75 if i == 2 else .125,) * 3 + (0,)
            stock[k+3] = (2, 2, 2, 0)
            stock[k+5] = (0 if i == 0 else 1, 0 if i == 1 else 1, 8, 0)
            ray[k+5] = (0, 0, 0, [0.01, 0.01, 0.01, 0., 0.03, .006][i])
        self.assertEqual(probes.short_shadows(ray, stock), [(5, 1, .006, .125)])
        ray[0] = (0, 0, 0, 1)
        self.assertEqual(probes.short_shadows(ray, stock), [])

    def test_lighting_regions(self):
        ray = [(0.,) * 4] * EXTRA
        stock = ray.copy()
        ray[0], stock[0] = (1, 1, 1, .25), (1, 1, 1, .5)
        ray[3], stock[3] = (8, 3840, 2160, 0), (0, 3840, 2160, 0)
        for x, y, ratio, count in [(0, 0, 1., 16), (4, 0, .1, 8), (0, 4, 4., 16), (8, 0, .05, 7)]:
            for i in range(count):
                k = OFFSET + 6 * ((y + i//4)*probes.WIDTH + x + i%4)
                ray[k] = stock[k] = (1, 2, 3, 0)
                ray[k+1] = stock[k+1] = (0, 1, 0, 1)
                ray[k+2] = stock[k+2] = (.5, .5, .5, .6)
                ray[k+3] = (ratio, ratio, ratio, 0)
                stock[k+3] = (2, 2, 2, 0)
                stock[k+5] = (-1, -.4, 8, 0)
        cells = probes.lighting_regions(ray, stock)
        self.assertEqual([cell[:3] for cell in cells], [(120, 360, 16), (360, 120, 8)])
        self.assertAlmostEqual(cells[0][3], 4)
        self.assertAlmostEqual(cells[0][4], 12)
        self.assertAlmostEqual(cells[1][3], .1)

    def test_matched_diffuse(self):
        ray = [(0.,) * 4] * EXTRA
        stock = ray.copy()
        ray[0], stock[0] = (1, 1, 1, .25), (1, 1, 1, .5)
        for i, kind in enumerate([0, 3, 4, 4, 0, 0]):
            k = OFFSET + 6 * i
            ray[k] = stock[k] = (1, 2, 3, kind)
            ray[k+1] = stock[k+1] = (0, 1, 0, 1)
            ray[k+2] = stock[k+2] = (.75, .25, .1, .6)
            ray[k+3], stock[k+3] = (1, 1, 1, 0), (2, 2, 2, 0)
            stock[k+5] = (1, .9, 8, 0)
        ray[OFFSET+9] = (.5, .5, .5, 0)
        ray[OFFSET+11], stock[OFFSET+11] = (2, 0, 1, 1), (0, .9, 8, 0)
        stock[OFFSET+17] = (1, -.6, 8, 0)  # Thin backface can transmit sunlight.
        stock[OFFSET+18] = (2, 3, 4, 4)  # Moved.
        stock[OFFSET+26] = (.15, .12, .9, .7)  # Material change.
        ray[OFFSET+35] = (0, 0, 0, 2)  # Shadow disagreement.
        self.assertEqual(matched_diffuse(ray, stock), {
            "sunlit": (1, 1.), "shade": (1, .5), "skin": (1, .5), "thin": (1, 1.)})
        # Diffuse and specular share pre-exposure. Specular on skin is
        # independent of its subsurface albedo, even for strongly tinted skin.
        ray[OFFSET+4] = stock[OFFSET+4] = (1, 1, 1, 1)
        ray[OFFSET+10] = (1, 1, 1, 1)
        ratios = matched_lighting(ray, stock)
        self.assertAlmostEqual(ratios["sunlit"][2], 4/3)
        skin_luma = .75 * .2126 + .25 * .7152 + .1 * .0722
        self.assertAlmostEqual(ratios["skin"][2], .5 + 1/skin_luma)
        self.assertEqual(ratios["thin"], (1, 1., 1.))
        ray[OFFSET+10] = (float("nan"), 1, 1, 1)
        self.assertNotIn("skin", matched_lighting(ray, stock))
        ray[0] = (0.,) * 4
        with self.assertRaises(ValueError):
            matched_diffuse(ray, stock)

    def test_probe_ownership(self):
        draws = ("  Draw vs=a fs=1 vb=1 geom=stream ends=4:0 mask=0\n"
                 "  Draw vs=b fs=2 vb=2 geom=stream ends=4:1 mask=1\n"
                 "  Draw vs=c fs=3 vb=3 geom=stream ends=4:7 mask=1\n")
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            trace = directory / "trace.txt"
            line = "99 pt-unpack 0 4 ordered=1 intervals=3"
            trace.write_text(draws + line + " order=0|1,0\n")
            self.assertEqual(list(draw_ranges(directory)),
                             [(0, 0, 4, "a fs=1"), (1, 0, 6, "c fs=3"), (1, 6, 7, "b fs=2")])
            trace.write_text(draws + line + " order=-16,0,-12|1,-20,0\n")
            self.assertEqual(list(draw_ranges(directory)),
                             [(0, 16, 20, "a fs=1"), (1, 0, 6, "c fs=3"), (1, 26, 27, "b fs=2")])
            trace.write_text(draws + line + " order=0|5,1,0,3\n")
            self.assertEqual(list(draw_ranges(directory)),
                             [(0, 0, 4, "a fs=1"), (1, 0, 2, "c fs=3"), (1, 2, 4, "c fs=3"),
                              (1, 4, 5, "b fs=2"), (1, 5, 7, "c fs=3")])
            trace.write_text(draws + line + " order=0|4,1,0,3\n")
            with self.assertRaises(ValueError):
                list(draw_ranges(directory))
            trace.write_text(draws + line + "\n")
            self.assertEqual(list(draw_ranges(directory)), [])
            trace.write_text(draws + line + " order=0|0,0\n")
            with self.assertRaises(ValueError):
                list(draw_ranges(directory))
            trace.write_text(draws)
            self.assertEqual(list(draw_ranges(directory))[-1], (1, 1, 7, "c fs=3"))

    def test_bounce_ownership(self):
        ordered = [(0, 0, 9, "first"), (1, 0, 9, "leaves"), (0, 15, 22, "last")]
        data = [(0., 0., 0., 0.)] * OWNERS
        self.assertFalse(missing_streams(data, ordered))
        data[BOUNCES:BOUNCES+4] = [(4, .2, .5, 24), (4, .5, 1., 40),
                                  (4, .3, 5., 18), (3, .7, 3., 24)]
        data.extend([(2, 4, 1, 0), (1, 15, 2, 0), (0, 0, 0, 0), (1, 0, 0, 7)])
        self.assertEqual(missing_streams(data, ordered), {"leaves": 1, "last": 1})
        data[OWNERS] = (1, 12, 0, 0)
        self.assertEqual(missing_streams(data, ordered), {"unmapped": 1, "last": 1})
        data[OWNERS] = (2, 4, 13, 0)
        self.assertEqual(missing_streams(data, ordered, 14), {"leaves": 1, "last": 1})
        for instance in (14, 1.5, -1):
            data[OWNERS] = (2, 4, instance, 0)
            with self.assertRaises(ValueError):
                missing_streams(data, ordered, 14)
        data[OWNERS] = (2, -1, 1, 0)
        with self.assertRaises(ValueError):
            missing_streams(data, ordered)

    def test_exact_target(self):
        result = analyze(frames(60, 60))
        self.assertTrue(result["passes_timing_check"])
        self.assertEqual(result["minimum_rolling_1s"], 60)

    def test_pause(self):
        rows = frames(100, 60)
        for i in range(3000, len(rows)):
            rows[i]["us"] += 500_000
        result = analyze(rows)
        self.assertGreater(result["fps"], 90)
        self.assertEqual(result["minimum_rolling_1s"], 50)
        self.assertFalse(result["passes_timing_check"])

    def test_dlaa_is_not_a_quality_benchmark(self):
        rows = frames(66, 60)
        for row in rows:
            row.update(input_w=3840, input_h=2160, quality=5)
        result = analyze(rows)
        self.assertFalse(result["passes_timing_check"])
        self.assertEqual(result["unexpected_frames_by_field"],
                         {"input_w": len(rows), "input_h": len(rows), "quality": len(rows)})

    def test_air_submission(self):
        rows = frames(66, 60)
        for i, row in enumerate(rows):
            row.update(cloud=1, aerial=1, late_cloud=i % 5 == 0, volume_history=i > 0, rr_reset=i == 0)
        result = analyze(rows)
        self.assertTrue(result["passes_timing_check"])
        self.assertEqual(result["frames_with_aerial"], len(rows))
        self.assertEqual(result["late_cloud_records"], len(rows)//5)
        self.assertEqual(result["frames_with_volume_history"], len(rows)-1)
        self.assertEqual(result["rr_resets"], 1)
        self.assertIsNone(result["rr_early_camera"])
        self.assertIsNone(result["rr_previous_camera"])
        for i, row in enumerate(rows):
            row.update(rr_early=int(i in (246, 880)), rr_previous=int(i == 1124))
        result = analyze(rows)
        self.assertEqual(result["rr_early_camera"], 2)
        self.assertEqual(result["rr_previous_camera"], 1)
        self.assertEqual(result["rr_resets"], 1)
        rows[500].update(aerial=0)
        result = analyze(rows)
        self.assertEqual(result["unexpected_frames_by_field"], {"aerial": 1})
        self.assertFalse(result["passes_timing_check"])

    def test_mixed_sr(self):
        rows = frames(120, 60)
        rows[500].update(rr=0, sr=1)
        result = analyze(rows)
        self.assertEqual(result["unexpected_frames_by_field"], {"rr": 1, "sr": 1})
        self.assertFalse(result["passes_timing_check"])

    def test_camera_updates(self):
        rows = frames(100, 60)
        for i, row in enumerate(rows):
            row.update(rebuilds=i % 2, refits=1 - i % 2, recovered_masks=2 if i in (0, 3) else 0)
        result = analyze(rows)
        self.assertEqual(result["recovered_masks"], 4)
        self.assertFalse(result["rebuild_causes"])
        rows[1].update(rebuild_cause=3, camera_triangles=37000)
        rows[3].update(rebuild_cause=9, camera_triangles=37001)
        rows[5].update(rebuild_cause=9)
        result = analyze(rows)
        self.assertEqual(result["rebuild_causes"], {"displacement": 1, "visibility": 2})
        self.assertEqual(result["camera_triangles_peak"], 37001)
        self.assertEqual(result["frames_with_recovered_masks"], 2)
        self.assertTrue(result["passes_timing_check"])
        rows[500].update(rebuilds=0, refits=0)
        rows[501].update(rebuilds=1, refits=1)
        result = analyze(rows)
        self.assertEqual(result["unexpected_frames_by_field"], {"camera_geometry": 2})
        self.assertFalse(result["passes_timing_check"])

    def test_mesh_builds(self):
        rows = frames(60, 2)
        self.assertEqual(analyze(rows)["static_mesh_builds"], {})
        for row in rows:
            row.update(view_jobs=0, caster_jobs=0, view_build_tris=0, caster_build_tris=0,
                       terrain_build_tris=0, caster_declined=0)
        rows[1].update(caster_jobs=3, caster_build_tris=384, caster_declined=9)
        rows[7].update(view_jobs=2, view_build_tris=190, caster_jobs=2, caster_build_tris=80)
        self.assertEqual(analyze(rows)["static_mesh_builds"], dict(
            view_jobs=2, caster_jobs=5, view_build_tris=190, caster_build_tris=464,
            terrain_build_tris=0, caster_declined=9, peak_triangles=384, p99_triangles=270, frames=2))

    def test_missing_masks(self):
        rows = frames(100, 60)
        for row in rows:
            row["missing_masks"] = 0
        self.assertTrue(analyze(rows)["passes_timing_check"])
        rows[500]["missing_masks"] = 3
        result = analyze(rows)
        self.assertEqual(result["unexpected_frames_by_field"], {"missing_masks": 1})
        self.assertFalse(result["passes_timing_check"])

    def test_masked_capacity(self):
        rows = frames(100, 60)
        for row in rows:
            row.update(opaque_triangles=110, masked_triangles=195, overflow_triangles=0)
        rows[500].update(opaque_triangles=120, masked_triangles=200)
        result = analyze(rows)
        self.assertTrue(result["passes_timing_check"])
        self.assertEqual(result["opaque_triangles_peak"], 120)
        self.assertEqual(result["masked_triangles_peak"], 200)
        self.assertEqual(result["masked_overflow_frames"], 0)
        rows[501]["overflow_triangles"] = 15
        result = analyze(rows)
        self.assertEqual(result["requested_masked_peak"], 210)
        self.assertEqual(result["masked_overflow_frames"], 1)
        self.assertEqual(result["unexpected_frames_by_field"], {"overflow_triangles": 1})
        self.assertFalse(result["passes_timing_check"])

    def test_rebuild_interval_causes(self):
        rows = frames(100, 1)
        end = 0
        for i, row in enumerate(rows):
            end += 17_000_000 if i in (0, 1, 4) else 10_000_000
            row.update(gpu_end_ns=end, ngx_ns=4_000_000, rebuilds=int(i < 7), refits=int(i >= 7))
        for i, cause in enumerate((1, 9, 6, 9, -1, 45)):
            rows[i]["rebuild_cause"] = cause
        rows[7]["rebuild_cause"] = 9  # A refit cannot supply a rebuild interval.
        stats = analyze(rows)["gpu_reconstruction"]
        groups = stats["rebuild_groups"]
        self.assertEqual(set(groups), {"visibility", "refresh", "unknown"})
        self.assertEqual(groups["visibility"]["intervals"], 2)
        self.assertEqual(groups["visibility"]["over_16_67ms"], 1)
        self.assertEqual(groups["visibility"]["median_ms"], 13.5)
        self.assertEqual(groups["refresh"]["p99_ms"], 10)
        self.assertEqual(groups["unknown"]["intervals"], 3)
        self.assertEqual(groups["unknown"]["over_16_67ms"], 1)
        self.assertEqual(stats["geometry_groups"]["rebuild"]["intervals"], 6)
        rows[1]["gpu_end_ns"] = 0
        self.assertNotIn("rebuild_groups", analyze(rows)["gpu_reconstruction"])

    def test_completion_interval_groups(self):
        rows = frames(100, 1)
        end = 0
        for i, row in enumerate(rows):
            end += 17_000_000 if i in (0, 1, 3) else 10_000_000
            row.update(gpu_end_ns=end, ngx_ns=4_000_000, rebuilds=0, refits=1,
                       view_jobs=0, caster_jobs=0, view_build_tris=0, caster_build_tris=0,
                       terrain_build_tris=0, caster_declined=0)
        rows[0].update(rebuilds=1, refits=0)  # No preceding GPU completion.
        rows[1].update(rebuilds=1, refits=0, view_jobs=2)
        rows[2].update(rebuilds=1, refits=0)
        rows[3].update(caster_jobs=2, view_jobs=1)
        rows[4].update(refits=0)
        metrics = analyze(rows)["gpu_reconstruction"]
        groups = metrics["geometry_groups"]
        self.assertEqual(sum(r["intervals"] for r in groups.values()), 99)
        self.assertEqual(sum(r["over_16_67ms"] for r in groups.values()), 2)
        self.assertEqual(metrics["over_16_67ms"], 2)
        self.assertEqual(groups["rebuild_with_uploads"]["median_ms"], 17)
        self.assertEqual(groups["rebuild_no_uploads"]["p99_ms"], 10)
        self.assertEqual(groups["refit_with_uploads"]["over_16_67ms"], 1)
        self.assertEqual(groups["refit_no_uploads"]["intervals"], 95)
        self.assertEqual(groups["unknown_no_uploads"]["intervals"], 1)
        rows[8]["gpu_end_ns"] = 0
        self.assertNotIn("geometry_groups", analyze(rows)["gpu_reconstruction"])

    def test_gpu_timing(self):
        rows = frames(100, 60)
        for row in rows:
            row.update(gpu_end_ns=8_000_000_000_000 + row["frame"]*10_000_000,
                       ngx_ns=4_000_000)
        self.assertTrue(analyze(rows)["passes_gpu_check"])
        rows[10]["mode"] = 6
        self.assertFalse(analyze(rows)["passes_gpu_check"])
        rows[10]["mode"] = 8
        timing = analyze(rows)["gpu_reconstruction"]
        self.assertEqual(timing["fps"], 100)
        self.assertEqual(timing["minimum_rolling_1s"], 100)
        self.assertEqual(timing["ngx_p99_ms"], 4)
        self.assertEqual(timing["p99_ms"], 10)
        rows[10]["gpu_end_ns"] = rows[11]["gpu_end_ns"]
        self.assertTrue(analyze(rows)["gpu_reconstruction"]["nonmonotonic"])
        rows[10]["gpu_end_ns"] = 0
        self.assertEqual(analyze(rows)["gpu_reconstruction"], {"available_frames":5999})

        self.assertFalse(analyze(rows)["passes_gpu_check"])

    def test_slow_gpu(self):
        rows = frames(100, 60)
        for row in rows:
            row.update(gpu_end_ns=row["frame"]*10_000_000, ngx_ns=4_000_000)
        for row in rows[3000:]:
            row["gpu_end_ns"] += 500_000_000
        result = analyze(rows)
        self.assertTrue(result["passes_timing_check"])
        self.assertFalse(result["passes_gpu_check"])
        self.assertEqual(result["gpu_reconstruction"]["minimum_rolling_1s"], 50)

    def test_frame_gaps(self):
        rows = frames(10, 1)
        self.assertEqual(analyze(rows)["frame_gaps"], {})
        # Emitters precede geometry. Sky timestamps are nested within
        # geometry, with aerial starting at the same time as geometry ends.
        for r in rows:
            start = r["us"] * 1000
            r.update(gpu_end_ns=start + 20_000_000, ngx_ns=4_000_000,
                     last_present_ns=0, submit_time_ns=230_000)
            for name, begin, length in [
                ("emitters", 0, 1), ("geometry", 2, 4), ("sky", 3, 1),
                ("aerial", 6, 1), ("gi", 8, 2), ("resolve", 10, 1),
                ("refine", 11, 1), ("volume", 12, 1),
            ]:
                r[name + "_begin_ns"] = start + begin * 1_000_000
                r[name + "_ns"] = length * 1_000_000
        # The first sample has no previous present. Missing or straddling
        # timestamps must not look like long pauses.
        rows[0]["submit_time_ns"] = 2_000_000
        rows[4]["sky_ns"] = 0
        rows[5]["aerial_begin_ns"] = rows[4]["gpu_end_ns"] - 1
        rows[7]["refine_begin_ns"] = rows[7]["gpu_end_ns"]
        gaps = analyze(rows)["frame_gaps"]
        self.assertEqual(gaps["intervals"], 9)
        self.assertEqual(gaps["unmeasured_gpu_interval"]["samples"], 6)
        self.assertEqual(gaps["unmeasured_gpu_interval"]["median_ms"], 85)
        stages = gaps["between_stages"]
        self.assertEqual(stages["previous_ngx_to_emitters"]["p99_ms"], 80)
        self.assertEqual(stages["geometry_to_aerial"]["median_ms"], 0)
        self.assertEqual(stages["volume_to_ngx"]["median_ms"], 3)
        self.assertEqual(gaps["host_calls"]["last_present"]["samples"], 9)
        self.assertEqual(gaps["host_calls"]["submit_time"]["worst_ms"], .23)

    def test_stages(self):
        rows = frames(100, 1)
        self.assertEqual(analyze(rows)["gpu_stages"], {})
        for row in rows:
            row.update(geometry_ns=210_000, refits=1, rebuilds=0, refine_ns=1_000_000,
                       volume_ns=0, sky_ns=0, aerial_ns=0, emitters_ns=0)
        rows[0].update(geometry_ns=900_000, refits=0, rebuilds=1, refine_ns=0)
        rows[1].update(geometry_ns=450_000, sky_ns=120_000, aerial_ns=400_000, emitters_ns=20_000)
        result = analyze(rows)
        stages = result["gpu_stages"]
        self.assertEqual(result["geometry_refits"], 99)
        self.assertEqual(result["geometry_rebuilds"], 1)
        self.assertEqual(stages["geometry"]["p99_ms"], 0.45)
        self.assertEqual(stages["refits"]["median_ms"], 0.21)
        self.assertEqual(stages["rebuilds"]["median_ms"], 0.9)
        self.assertEqual(stages["refine"]["samples"], 99)
        self.assertEqual(stages["volume"], {"samples":0})
        self.assertEqual(stages["sky"]["samples"], 1)
        self.assertEqual(stages["aerial"]["median_ms"], 0.4)
        self.assertEqual(stages["emitters"]["median_ms"], 0.02)

    def test_short(self):
        self.assertFalse(analyze(frames(120, 3))["passes_timing_check"])

    def test_skipped_rows(self):
        with self.assertRaises(ValueError):
            analyze(frames(120, 3)[::2])


if __name__ == "__main__":
    unittest.main()
