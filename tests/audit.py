"""Exercise trace validation with synthetic submissions and shader tags."""
from contextlib import redirect_stdout
import io
import importlib.util
from pathlib import Path
import struct
import sys
import zlib
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from audit import audit
import gallery


FRAME = """submit 5 cmd 17 frame 44 stock=0 missed=0 missing_masks=0 rr=0 sr=0 replaced=0 skipped=0
1 pt-unpack 0
2 pt-refit 0
3 pt-tlas 0
4 pt-motion 0
5 pt-emitters 0
  Draw 2 3 fs=df48afcce01db487 geom=stream ends=3:4 mask=1 uv=1 tile=2048
submit 5 cmd 20 frame 44 stock=0 missed=0 missing_masks=0 rr=1 sr=0 replaced=1 skipped=14
6 pt-gi 0
7 pt-di-resolve 0 mode=8
8 pt-refine 0
9 NGX-RR 0
"""


class TestAudit(unittest.TestCase):
    def test_instance_ranges_belong_to_captured_frame(self):
        probes = gallery.probes
        data = [(0,) * 4] * (probes.INSTANCES + 1)
        data[3] = (8, 3840, 2160, 0)
        data[probes.INSTANCES] = (657, 4814, 3707, 52)
        trace = "2878 pt-tlas 0 5471 bottomCommands=1 camera=657 hidden=4814\n"
        probes.check_instances(data, trace)
        probes.check_instances(data, "2878 pt-tlas 0 5471 bottomCommands=1\n")
        with self.assertRaisesRegex(ValueError, "instances"):
            probes.check_instances(data, trace.replace("5471", "5470"))
        for counts in ((953, 4769), (658, 4813)):
            data[probes.INSTANCES] = (*counts, 3707, 52)
            with self.assertRaisesRegex(ValueError, "instances"):
                probes.check_instances(data, trace)

    def test_camera_blocker_indices(self):
        probes = gallery.probes
        data = [(0,) * 4] * (probes.FACES + probes.WIDTH * probes.HEIGHT)
        data[3] = (8, 3840, 2160, 0)
        data[probes.INSTANCES] = (1, 3, 2, 0)
        data[-1] = (1, -1, 4, .75)
        probes.check_instances(data, "")
        for record in ((2, 1, 1, 1), (-1, 1, 5, 1), (-1, 0, 0, .5), (0, 0, 1, 0)):
            data[-1] = record
            with self.assertRaisesRegex(ValueError, "blocker"):
                probes.check_instances(data, "")

    def test_wind_feedback_ownership(self):
        # The reused draw writes no new main feedback. Its ray hits must
        # still resolve to the original shader, on refresh and in between.
        ordinary = ("  DrawIndexed 6 1 0 vs=001 fs=002 vb=4 geom=stream"
                    " ends=0:2 mask=1 uv=1 tile=4\n")
        wind = ("  DrawIndexed 987 42 0 vs=003 fs=004 vb=5 geom=wind"
                " ends=0:2 mask=1 uv=1 tile=8 wind_base=4096 wind_update={update}\n")
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for update in (0, 1):
                (folder / "trace.txt").write_text(
                    ordinary + wind.format(update=update) + "3 pt-unpack 0 ordered=1 order=|0\n"
                    "4 pt-refit 0 0 newMasked=1200 newOpaque=36\n")
                self.assertEqual(gallery.probes.feedback_count(folder, []), 4)
                self.assertCountEqual(gallery.probes.draw_ranges(folder),
                                      [(1, 0, 2, "001 fs=002"),
                                       (1, 4096, 4096 + 329 * 42, "003 fs=004")])

    def problems(self, text):
        with tempfile.TemporaryDirectory() as name, redirect_stdout(io.StringIO()):
            path = Path(name)
            (path / "trace.txt").write_text(text)
            return audit(path)

    def test_complete_replacement(self):
        self.assertEqual(self.problems(FRAME), [])
        self.assertEqual(self.problems(FRAME.replace("pt-refit", "pt-build")), [])
        self.assertEqual(self.problems(FRAME.replace("mode=8\n8 pt-refine 0", "mode=14")), [])

    def test_camera_fade_requires_paired_depth(self):
        depth = "  DrawIndexed 9 1 0 vs=059ed414fd3b35c7 fs=e76935edb1ee5412 vb=12+0 ib=13+0\n"
        draw = ("  DrawIndexed 9 1 0 vs=48c0323ce1a0241a fs=7778b9d0631350c9 vb=12+0 ib=13+0"
                " geom=stream ends=9:0 mask=0 uv=0 tile=0 camera_fade=1\n")
        self.assertEqual(self.problems(FRAME + depth + draw), [])
        for other in ("", depth.replace("12+0", "12+4"), depth.replace("e76935edb1ee5412", "235b414c67412f63")):
            self.assertIn("1 masked draws missing opacity", self.problems(FRAME + other + draw))

    def test_hdr_shaft_handoff(self):
        suppressed = FRAME + "10 pass 0 1920x1080 scene suppressed=9\n"
        draw = "  Draw 3 1 0 vs=3dd6920422176467 fs=63f153b41c683df4"
        self.assertIn("missing HDR scene copy after shaft suppression", self.problems(suppressed))
        self.assertIn("GodRaysCombine ran 1 times", self.problems(suppressed + draw + "\n"))
        self.assertEqual(self.problems(suppressed + draw + " scene=copy\n"), [])

    def test_direct_only_skips_gi(self):
        direct = FRAME.replace("mode=8\n8 pt-refine 0", "mode=6")
        self.assertTrue(self.problems(direct))
        self.assertEqual(self.problems(direct.replace("6 pt-gi 0\n", "")), [])
        self.assertTrue(self.problems(FRAME.replace("6 pt-gi 0\n", "")))

    def test_dropped_geometry_and_submissions(self):
        for old, new in (("pt-refit", "other"), ("pt-tlas", "other"), ("pt-unpack", "other"),
                         ("mask=1", "mask=0"), ("uv=1", "uv=0"), ("tile=2048", "tile=0"),
                         ("skipped=14", "skipped=13"), ("stock=0", "stock=1"),
                         ("missed=0", "missed=1"), ("missing_masks=0", "missing_masks=1"),
                         ("rr=1", "rr=0"), ("sr=0", "sr=1"), ("replaced=1", "replaced=2")):
            with self.subTest(field=old):
                self.assertTrue(self.problems(FRAME.replace(old, new, 1)))

    def test_submissions_belong_to_one_frame(self):
        self.assertTrue(self.problems(FRAME.replace("frame 44", "frame 43", 1)))

    def test_known_secondary_colours(self):
        for pair in ("vs=9382fd324ef459c8 fs=5a560242e2b39426",
                     "vs=4cc5556fb7b129ea fs=89af35e5269a0b91"):
            frame = FRAME + f"  DrawIndexed 33 1 0 {pair} vb=2 geom=stream mask=0 uv=1 tile=500\n"
            self.assertFalse(self.problems(frame))
            self.assertTrue(self.problems(frame.replace("uv=1 tile=500", "uv=0 tile=500")))
            for tile in (0, 21, 1281, 2047):
                self.assertTrue(self.problems(frame.replace("tile=500", f"tile={tile}")))

    def test_counter_cannot_hide_shader(self):
        for line in ("10 indirect 0 0,0,0 cs=098e768fe932bd73",
                     "11 dispatch 0 0,0,0 cs=25d8e972c9009132",
                     "12 dispatch 0 1,1,1 cs=d726296b0db31cfb",
                     "13 dispatch 0 1,1,1 cs=de4eadbb38ddccf8",
                     "  Draw 3 1 fs=cb19a50635e9d46c",
                     "  Draw 3 1 fs=667dea7f88c328ec", "  Draw 3 1 forward=stock",
                     "  Draw 3 1 fs=184fc24b42baae08 sky=stock"):
            with self.subTest(line=line):
                self.assertTrue(self.problems(FRAME + line))


class TestGallery(unittest.TestCase):
    def setUp(self):
        session = tempfile.TemporaryDirectory()
        self.addCleanup(session.cleanup)
        self.directory = Path(session.name)
        self.image = self.directory / "fixture-dlaa.png"
        self.trace = self.directory / "trace.txt"
        self.trace.write_text("frame 44\n" + FRAME)
        self.log = self.directory / "bg3pt.log"
        self.log.write_text("NGX RR creation 0x1 3840x2160 -> 3840x2160 quality=5 flags=0x4b\n"
                            "NGX eval frame=44 src=2 3840x2160 f122 out=3 3840x2160 f122\n"
                            "NGX RR evaluate 0x1 frame=44 reset=0\n")
        self.probe(8)
        self.png()

    def probe(self, mode, width=3840):
        data = bytearray(gallery.probes.INSTANCES * 16)
        struct.pack_into("<4f", data, 48, mode, width, 2160, int(mode != 0))
        for i in range(gallery.probes.ENERGY, gallery.probes.INSTANCES):
            struct.pack_into("<4f", data, 16*i, 1, 2, 0, 3600)
        (self.directory / "lighting.bin").write_bytes(data)

    def png(self, shade=64):
        def chunk(name, body=b""):
            return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))
        header = struct.pack(">IIBBBBB", 3840, 2160, 8, 0, 0, 0, 0)
        data = (b"\0" + bytes([shade]) * 3840) * 2160
        self.image.write_bytes(gallery.PNG + chunk(b"IHDR", header) +
                               chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND"))

    @unittest.skipUnless(sys.platform == "linux", "Gamescope runs on Linux")
    def test_isolated_capture(self):
        import fcntl
        from unittest.mock import patch
        session = self.directory / "session"
        run = session / "run"
        run.mkdir(parents=True)
        (session / "displays").write_text(":3\ngamescope-2\n")
        lock = session / "session.lock"
        lock.touch()
        (run / "bg3pt.log").write_bytes(self.log.read_bytes())
        images = self.directory / "images"
        proof = self.directory / "proof"
        args = session, images, proof, "forest-dlaa", 8

        def screenshot(cmd, **kwargs):
            self.assertEqual(kwargs["env"]["WAYLAND_DISPLAY"], "gamescope-2")
            self.assertEqual(cmd[:2], ["gamescopectl", "screenshot"])
            Path(cmd[2]).write_bytes(self.image.read_bytes())

        section_frame = 44
        hold = run / "capture-hold"
        release = "released"
        pending = False
        released_frame = 44

        def finish(_):
            nonlocal pending
            if hold.exists():
                if not pending:
                    (run / "capture").unlink()
                    with (run / "bg3pt.log").open("a") as log:
                        log.write("capture holding frame=44\n")
                    pending = True
                return
            if pending:
                with (run / "bg3pt.log").open("a") as log:
                    log.write(f"capture {release} frame={released_frame}\n")
                pending = False
            else:
                (run / "capture").unlink()
            dims = (1, 16, 1, 16, section_frame)
            (run / "volume.bin").write_bytes(struct.pack("<5I3f", *dims, 1, 0, 0)+bytes(16*16))
            (run / "medium.bin").write_bytes(struct.pack("<8I", *dims, 2, 0, 0)+bytes(16*8))
            (run / "trace.txt").write_bytes(self.trace.read_bytes())
            (run / "lighting.bin").write_bytes((self.directory / "lighting.bin").read_bytes())
            with (run / "bg3pt.log").open("a") as log:
                log.write("capture complete frame=44\n")

        with self.assertRaisesRegex(ValueError, "No active"):
            gallery.capture(*args)
        with lock.open("w") as harness, patch.object(gallery.subprocess, "run", screenshot), \
                patch.object(gallery.time, "sleep", finish):
            fcntl.flock(harness, fcntl.LOCK_EX)
            gallery.capture(*args)
            gallery.check(images / "forest-dlaa.png", proof / "forest-dlaa", 8)
            with self.assertRaisesRegex(ValueError, "exists"):
                gallery.capture(*args)
            self.assertFalse((proof / "forest-dlaa" / "volume.bin").exists())
            gallery.capture(session, images, proof, "held-dlaa", 8, hold=True)
            self.assertFalse(hold.exists())
            self.assertTrue((proof / "held-dlaa" / "check.json").is_file())
            release = "expired"
            with self.assertRaisesRegex(ValueError, "hold expired"):
                gallery.capture(session, images, proof, "expired-dlaa", 8, hold=True)
            self.assertFalse(hold.exists())
            self.assertFalse((images / "expired-dlaa.png").exists())
            release = "released"
            released_frame = 45
            with self.assertRaisesRegex(ValueError, "does not match"):
                gallery.capture(session, images, proof, "wrong-dlaa", 8, hold=True)
            self.assertFalse(hold.exists())
            self.assertFalse((proof / "wrong-dlaa").exists())
            hold.touch()
            with self.assertRaisesRegex(ValueError, "pending"):
                gallery.capture(session, images, proof, "occupied-dlaa", 8)
            self.assertTrue(hold.is_file())
            hold.unlink()
            gallery.capture(session, images, proof, "fog-dlaa", 8, sections=True)
            for name in ("volume.bin", "medium.bin"):
                self.assertEqual((proof / "fog-dlaa" / name).read_bytes(), (run / name).read_bytes())
            section_frame = 43
            with self.assertRaisesRegex(ValueError, "disagrees"):
                gallery.capture(session, images, proof, "stale-dlaa", 8, sections=True)
            self.assertFalse((images / "stale-dlaa.png").exists())
            self.assertFalse((proof / "stale-dlaa").exists())
            self.probe(8, 2560)
            with self.assertRaisesRegex(ValueError, "extent"):
                gallery.capture(session, images, proof, "second-dlaa", 8)
            self.assertFalse((images / "second-dlaa.png").exists())
            self.assertFalse((proof / "second-dlaa").exists())

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow checks the presented frame")
    def test_postprocess_blackout(self):
        for shade in (0, 255):
            self.png(shade)
            with self.assertRaisesRegex(ValueError, "World view clipped"):
                gallery.verify(self.image, self.directory, 8)

    def test_receipt_requires_same_capture(self):
        gallery.check(self.image, self.directory, 8, record=True)
        gallery.check(self.image, self.directory, 8)
        self.png(192)
        with self.assertRaisesRegex(ValueError, "changed since recording"):
            gallery.check(self.image, self.directory, 8)
        data = bytearray(self.image.read_bytes())
        data[-20] ^= 1
        self.image.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "Damaged PNG"):
            gallery.verify(self.image, self.directory, 8)

    def test_invalid_light_target(self):
        probe = self.directory / "lighting.bin"
        data = bytearray(probe.read_bytes())
        struct.pack_into("<f", data, 16*gallery.probes.ENERGY + 8, 1)
        probe.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            gallery.verify(self.image, self.directory, 8)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow compares displayed images")
    def test_compare_after_reconstruction(self):
        from PIL import Image

        p = gallery.probes
        baseline = [(0.,) * 4] * p.OFFSET + [
            (0., 0., 10., 0.), (0., 1., 0., 1.), (.5, .2, .25, .6),
            (1., 1., 1., 0.), (0.,) * 4, (1., .9, 10., 0.)
        ] * (p.WIDTH * p.HEIGHT)
        baseline[0] = (1, 1, 1, .5)
        traced = baseline.copy()
        # One matched sunlit surface and a matched shadow at opposite corners.
        # Exclude every other sample via the material comparison alone.
        for i in range(1, p.WIDTH * p.HEIGHT - 1):
            traced[p.OFFSET + 6*i + 2] = (1.,) * 4
        traced[p.OFFSET + 5] = (0.,) * 4
        traced[-1] = (1., 0., 0., 2.)
        baseline[-1] = (0., .9, 10., 0.)
        baseline[-6] = traced[-6] = (0., 0., 10., 5.)
        path = self.directory / "result.png"
        patch = Image.new("RGB", gallery.SIZE)
        patch.paste((74, 74, 74), (23, 23, 38, 38))
        patch.paste((44, 44, 44), (3803, 2123, 3818, 2138))
        patch.save(path)
        result = gallery.compare_display(self.image, baseline, path, traced)
        self.assertEqual(result["all"], dict(samples=2, stock_luma=64, traced_luma=59,
                                            mean_absolute=15, p90_absolute=20, rgb_change=[-5]*3))
        self.assertEqual(result["sunlit"]["rgb_change"], [10]*3)
        self.assertEqual(result["shade"]["rgb_change"], [-20]*3)
        self.assertEqual(result["hair"], result["thin"])
        patch.paste((50, 64, 86), (3803, 2123, 3818, 2138))
        patch.save(path)
        colored = gallery.compare_display(self.image, baseline, path, traced)
        self.assertEqual(colored["hair"]["rgb_change"], [-14, 0, 22])
        traced[p.OFFSET+2] = traced[-4] = (1.,) * 4
        with self.assertRaisesRegex(ValueError, "No matched surfaces"):
            gallery.compare_display(self.image, baseline, path, traced)

    def test_compare_camera(self):
        def samples(x, z, kind=0):
            n = gallery.probes.WIDTH * gallery.probes.HEIGHT
            return [(0,) * 4] * gallery.probes.OFFSET + ([(x, 0, z, kind)] + [(0,) * 4] * 5) * n

        base = samples(0, 10)
        # Jitter and movement of actors in a third of the frame are fine.
        altered = samples(.004, 10)
        for i in range(gallery.probes.OFFSET, len(altered), 6 * 3):
            altered[i] = (.004, 0, 8, 3)
        gallery.check_view(base, altered, "party")
        sky = samples(0, 120, 1)
        for other in (samples(.1, 10), samples(0, 12), samples(0, 10, 4),
                      samples(float("nan"), 10), sky):
            with self.assertRaisesRegex(ValueError, "Camera mismatch for party"):
                gallery.check_view(base, other, "party")
        with self.assertRaisesRegex(ValueError, "Camera mismatch"):
            gallery.check_view(sky, sky, "sky")

    def test_native_aa_and_frame(self):
        self.probe(8, 2560)
        with self.assertRaisesRegex(ValueError, "internal extent"):
            gallery.verify(self.image, self.directory, 8)
        self.probe(8)
        original = self.log.read_text()
        for old, new in (("quality=5", "quality=2"), ("src=2 3840x2160", "src=2 2560x1440"),
                         ("out=3 3840x2160", "out=3 2560x1440"), ("evaluate 0x1", "evaluate 0x0")):
            self.log.write_text(original.replace(old, new))
            with self.subTest(field=old), self.assertRaises(ValueError):
                gallery.verify(self.image, self.directory, 8)
        self.log.write_text(original)
        self.trace.write_text("frame 44\n" + FRAME.replace("frame 44", "frame 43"))
        with self.assertRaisesRegex(ValueError, "submission frame"):
            gallery.verify(self.image, self.directory, 8)

    def test_stock_requires_native_game_renderer(self):
        self.probe(0)
        with self.assertRaisesRegex(ValueError, "reconstruction path"):
            gallery.verify(self.image, self.directory, 0)
        self.trace.write_text("frame 44\nsubmit 5 cmd 17 frame 44 stock=16 sr=1 rr=0\n1 NGX-SR 0\n")
        self.assertFalse(gallery.verify(self.image, self.directory, 0)["rr"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy reads the surface grid")
class TestSurface(unittest.TestCase):
    def test_sides(self):
        import numpy as np
        import surface

        # Right-facing on the left of the screen and vice versa. Two
        # samples face left, with unequal light, to check the mean.
        data = np.zeros(8, dtype=surface.PIXEL)
        data["depth"] = .5
        data["material"] = (120, 88, 102, 85)
        data["normal"] = .5
        data["normal"][:, 0] = [.75, .5, .25, .375, .75, .25, .25, .25]
        data["lighting"][:, :3] = np.array([4, 1, 2, 1, 9, 9, 9, 9])[:, None]
        data["lighting"][:, 3:] = .25
        data["material"][4, 2] = 13
        data["material"][5, 3] = 84
        data["depth"][6] = 1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "trace.txt").write_text("frame 64\n")
            header = surface.HEADER.pack(8, 1, 8, 64, 8, 1, .5, 1000)
            (root / "surface.bin").write_bytes(header + data.tobytes())
            out = io.StringIO()
            with redirect_stdout(out):
                surface.report(root, bounds=(0, 0, 7, 1), scatter=102, by_facing=True)
            self.assertIn("class=5 samples=4", out.getvalue())
            self.assertEqual(out.getvalue().splitlines()[-3:],
                             ["left 2 3 0.5 3.5", "middle 1 2 0.5 2.5", "right 1 8 0.5 8.5"])
            with self.assertRaises(ValueError):
                surface.report(root, kind=4, scatter=13)
            with self.assertRaises(ValueError):
                surface.report(root, scatter=256)

    def test_missing_direction(self):
        import numpy as np
        import surface

        groups = dict(surface.facing_groups(np.full((4, 2), .5, dtype=np.float16)))
        self.assertTrue(groups["middle"].all())
        self.assertFalse(groups["left"].any() or groups["right"].any())
        with self.assertRaises(ValueError):
            surface.facing_groups(np.array([[np.nan, 0.]]))


if __name__ == "__main__":
    unittest.main()
