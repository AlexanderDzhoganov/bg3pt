"""Exercise the area inventory using a synthetic, data-only save."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import areas
import waypoint


def example(*, pointer=40, method=1, expanded=None):
    info = {"Current Level": "Test", "Game Version": "1",
            "Active Party": {"Characters": [{"Position": [10, 4, -7], "Subregion": "Test_SUB"}]}}
    data = json.dumps(info).encode()
    body = zlib.compress(data) if method == 1 else data
    entry = struct.pack("<256sIHBBII", b"SaveInfo.json", pointer, 0, 0, method,
                        len(body), len(data) if expanded is None else expanded)
    # One LZ4 literal run, so constructing test packages has no dependencies.
    packed = bytes((0xf0, 255, len(entry)-270)) + entry
    header = struct.pack("<4sIQI20x", b"LSPK", 18, len(body)+40, len(packed)+8)
    return header + body + struct.pack("<II", 1, len(packed)) + packed


class Inventory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name)/"example.lsv"
        self.file.write_bytes(example())

    @unittest.skipUnless(importlib.util.find_spec("lz4"), "install lz4 for save metadata")
    def test_destination_from_save(self):
        before = self.file.read_bytes()
        dest = areas.destination(self.file)
        self.assertEqual(dest, "Test:10.000000:4.000000:-7.000000")
        self.assertIn("TeleportToPosition(_Avatar, 10.000000, 4.000000, -7.000000,",
                      waypoint.route(dest, {}))
        self.assertEqual(self.file.read_bytes(), before)
        self.file.write_bytes(example(pointer=99999))
        with self.assertRaises(ValueError):
            areas.destination(self.file)

    def test_isolated_copy_name(self):
        name = areas.stage_name(self.file)
        self.assertRegex(name, r"^Area-[0-9a-f]{16}$")
        other = self.file.with_name("another story.lsv")
        other.write_bytes(self.file.read_bytes())
        self.assertEqual(name, areas.stage_name(other))
        other.write_bytes(example(method=0))
        self.assertNotEqual(name, areas.stage_name(other))

    def test_isolated_staging_keeps_repeated_slots(self):
        story = self.file.parent / "test" / "Story"
        for label in ("one", "two"):
            slot = story / "QuickSave_1"
            slot.mkdir(parents=True)
            (slot / "slot.lsv").write_text(label)
            copy = areas.stage_save(story, self.file, "selected", "selected.lsv")
            self.assertEqual(copy.read_bytes(), example())
            self.assertEqual(list(story.iterdir()), [copy.parent])
            copy.write_text("changed")
        previous = story.parent / "stashed"
        self.assertEqual(sorted(x.read_text() for x in previous.rglob("slot.lsv")), ["one", "two"])
        self.assertEqual(self.file.read_bytes(), example())

    def test_stage_multiple_saves(self):
        story = self.file.parent / "test" / "Story"
        second = self.file.with_name("another area.lsv")
        second.write_bytes(example(method=0))
        duplicate = self.file.with_name("copy.lsv")
        duplicate.write_bytes(self.file.read_bytes())
        one, two = areas.stage_files(story, [self.file, second, duplicate])
        self.assertEqual(list(map(Path.read_bytes, [one, two])), [example(), example(method=0)])
        self.assertEqual(set(story.iterdir()), {one.parent, two.parent})
        one.write_bytes(b"edited")
        self.assertEqual(areas.stage_files(story, [second]), [two])
        self.assertFalse(one.exists())
        self.assertEqual(areas.stage_files(story, [second, self.file]), [two, one])
        self.assertEqual(one.read_bytes(), example())
        self.assertEqual(self.file.read_bytes(), example())

    def test_bad_batch_leaves_selection_untouched(self):
        story = self.file.parent / "test" / "Story"
        copy, = areas.stage_files(story, [self.file])
        bad = self.file.with_name("bad.lsv")
        bad.write_bytes(b"not a package")
        for group in ([], [self.file, bad], [copy]):
            with self.assertRaises(ValueError):
                areas.stage_files(story, group)
        self.assertEqual(list(story.iterdir()), [copy.parent])
        self.assertEqual(copy.read_bytes(), example())

    def test_invalid_staging(self):
        story = self.file.parent / "test" / "Story"
        story.mkdir(parents=True)
        for folder, name in (("..", "out.lsv"), ("ok", "../out.lsv"), ("ok", "not-a-save")):
            with self.assertRaises(ValueError):
                areas.stage_save(story, self.file, folder, name)
        inside = story / "test.lsv"
        inside.write_bytes(example())
        with self.assertRaises(ValueError):
            areas.stage_save(story, inside, "selected", "copy.lsv")
        if sys.platform != "win32":
            (story / "selected").symlink_to(self.file.parent, target_is_directory=True)
            with self.assertRaises(ValueError):
                areas.stage_save(story, self.file, "selected", self.file.name)

    def test_header_bounds(self):
        data = self.file.read_bytes()
        for bad in (data[:-1], data[:12], b"BIN!" + data[4:], data[:4]+bytes(4)+data[8:]):
            self.file.write_bytes(bad)
            with self.assertRaises(ValueError):
                areas.stage_name(self.file)

    def test_expanded_size(self):
        with self.assertRaises(ValueError):
            areas.unpack(zlib.compress(b"abcdefgh"), 1, 3)

    @unittest.skipUnless(importlib.util.find_spec("lz4"), "install lz4 for save metadata")
    def test_position(self):
        for method in (0, 1):
            self.file.write_bytes(example(method=method))
            self.assertEqual(areas.location(self.file),
                             dict(level="Test", version="1", region="Test_SUB", position=[10, 4, -7]))

    @unittest.skipUnless(importlib.util.find_spec("lz4"), "install lz4 for save metadata")
    def test_reject_out_of_bounds(self):
        for kw in (dict(pointer=0), dict(pointer=48), dict(expanded=2 << 20)):
            self.file.write_bytes(example(**kw))
            with self.assertRaises(ValueError):
                areas.metadata(self.file)


class Locator(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("lz4"), "install lz4 for waypoint lookup")
    def test_inventory(self):
        goals = {name: f'DB_WaypointInfo("Act2","WAYP_TST_{i}",_Object,_Waypoint);'
                 for i, name in enumerate(sorted(waypoint.GOALS))}
        goals["Unrelated.txt"] = 'DB_WaypointInfo("Act2","WAYP_TST_Hidden",_Object,_Waypoint);'
        with tempfile.TemporaryDirectory() as root:
            data = Path(root) / "Data"
            data.mkdir()
            (data / "Gustav.pak").write_bytes(waypoint.pack(goals))
            self.assertEqual(waypoint.destinations(Path(root)),
                             {"WAYP_TST_0": "Act2", "WAYP_TST_1": "Act2"})

    def test_lighting_scenes(self):
        ids = {"WAYP_UND_Myconid": "Act1", "WAYP_CRE_Monastery": "Act1b"}
        levels = set()
        for key, (title, target) in waypoint.SCENES.items():
            self.assertRegex(key, r"^[a-z][a-z0-9-]*$")
            self.assertTrue(title)
            self.assertEqual(waypoint.scene_destination(key), target)
            story = waypoint.route(target, ids)
            self.assertIn("GetHostCharacter(_Avatar)", story)
            levels.update(level for level in waypoint.LEVELS.values() if f'"{level}"' in story)
        self.assertEqual(levels, set(waypoint.LEVELS.values()))
        park = waypoint.route(waypoint.scene_destination("park"), ids)
        self.assertIn("TeleportToPosition(_Avatar, -99.200000, 29.900000, -48.800000", park)
        for key, xyz in (("nest", "-313.060000, -2.180000, -103.720000"),
                         ("healing", "-250.120000, 36.530000, 38.970000"),
                         ("elfsong", "-1580.520000, 3.680000, 793.430000"),
                         ("cellar", "-671.620000, 0.340000, -414.890000"),
                         ("stonecamp", "-976.060000, 13.890000, -375.470000"),
                         ("village", "18.090000, 31.560000, 390.940000"),
                         ("diabolist", "-40.560000, 43.830000, 5.530000"),
                         ("lodge", "-194.510000, 24.430000, -89.970000"),
                         ("wyrmcamp", "365.300000, 5.760000, -748.830000"),
                         ("plains", "-49.430000, 34.930000, 551.550000"),
                         ("camp", "-642.660000, 0.000000, -189.840000"),
                         ("softstep", "-779.930000, -6.500000, -753.040000"),
                         ("hall", "-152.580000, 23.880000, -196.650000"),
                         ("goblins", "-77.980000, 16.170000, 356.310000"),
                         ("emerald", "258.060000, 19.850000, 542.050000"),
                         ("sussur", "-11.720000, 34.450000, -111.890000"),
                         ("wharf", "-82.590000, 5.400000, -186.250000"),
                         ("tollhouse", "-130.870000, 21.860000, -76.430000"),
                         ("estate", "-248.810000, 21.060000, -75.540000"),
                         ("cargo", "-146.750000, 8.730000, -145.250000"),
                         ("curios", "-43.840000, 37.320000, 11.100000"),
                         ("stairs", "27.300000, 26.300000, -76.100000"),
                         ("pier", "-90.300000, -31.100000, 1160.500000")):
            story = waypoint.route(waypoint.scene_destination(key), ids)
            self.assertIn(f"TeleportToPosition(_Avatar, {xyz}", story)
        for key, level in (("sanctum", "WLD"), ("battlefield", "SCL"), ("cloister", "CRE"),
                           ("lookout", "INT"), ("crossing", "BGO"), ("fortress", "BGO")):
            story = waypoint.route(waypoint.scene_destination(key), ids)
            self.assertIn(f'LevelGameplayStarted("{level}_Main_A", 0)', story)
            self.assertIn("TeleportToPosition(_Avatar,", story)
        for key in ("", "park:", "../park", "CTY_Main_A:0:1:0"):
            with self.assertRaisesRegex(ValueError, "--list-scenes"):
                waypoint.scene_destination(key)

    def test_position(self):
        story = waypoint.route("TST_Level:200.125:32:-50", {})
        self.assertIn('TeleportPartiesToLevelWithMovie("TST_Level",', story)
        self.assertIn('TeleportToPosition(_Avatar, 200.125000, 32.000000, -50.000000,', story)
        self.assertIn("NOT DB_BG3PT_Locating(1)", story)

    def test_waypoint(self):
        story = waypoint.route("WAYP_TST_Example", {"WAYP_TST_Example": "Act2"})
        self.assertIn('LevelGameplayStarted("SCL_Main_A", 0)', story)
        self.assertIn('DB_WaypointInfo("Act2", "WAYP_TST_Example"', story)
        self.assertIn("TeleportTo(_Avatar, _Destination", story)

    def test_invalid_destination(self):
        for target in ("WAYP_Unknown", "TST:nan:0:1", "TST:1:0:inf", "TST:1:1",
                       'TST"):1:1:1', 'WAYP_TST_");', "TST:1:0:2e12"):
            with self.assertRaises(ValueError):
                waypoint.route(target, {'WAYP_TST_");': "Act2"})

    @unittest.skipUnless(importlib.util.find_spec("lz4"), "install lz4 to build the test add-on")
    def test_pack(self):
        meta, settings = waypoint.documents()
        self.assertIn(waypoint.MODULE, meta)
        self.assertIn(waypoint.MODULE, settings)
        content = {"Mods/Locator/meta.lsx": meta, "Mods/Locator/Story/RawFiles/Goals/Test.txt":
                   waypoint.route("Test:1:2:3", {})}
        pak = waypoint.pack(content)
        magic, version, offset, length, _, _, _, parts = waypoint.HEADER.unpack_from(pak)
        self.assertEqual((magic, version, parts), (b"LSPK", 18, 1))
        self.assertEqual(offset + length, len(pak))
        n, size = struct.unpack_from("<II", pak, offset)
        self.assertEqual(n, len(content))
        self.assertEqual(size + 8, length)
        entries = areas.lz4_block(pak[offset+8:], n * waypoint.ENTRY.size)
        for name, pos, hi, part, flags, stored, raw in waypoint.ENTRY.iter_unpack(entries):
            self.assertEqual((hi, part, flags & 15), (0, 0, 2))
            key = name.split(b"\0", 1)[0].decode("ascii")
            text = areas.lz4_block(pak[pos:pos+stored], raw).decode("utf-8")
            self.assertEqual(text.replace("\r\n", "\n"), content[key])


if __name__ == "__main__":
    unittest.main()
