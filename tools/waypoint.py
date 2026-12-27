"""Generate a private, disposable waypoint add-on for tools/test-linux."""
from pathlib import Path
import argparse
import math
import re
import struct
import xml.etree.ElementTree as ET


LEVELS = {"Act1": "WLD_Main_A", "Act1b": "CRE_Main_A", "Act2": "SCL_Main_A",
          "Act3": "BGO_Main_A", "Act3b": "CTY_Main_A"}
GOALS = {"Mods/GustavDev/Story/RawFiles/Goals/_Gustav_Waypoints.txt",
         "Mods/Gustav/Story/RawFiles/Goals/_Gustav_Waypoints_Act1.txt"}
ENTRY = struct.Struct("<256sIHBBII")
HEADER = struct.Struct("<4sIQIBB16sH")
FOLDER = "BG3PTLocator"
VERSION = "36028797018963968"
MODULE = "2451e408-0897-41e1-927f-f26ca4e63522"


# Locations in the lighting comparisons. Coordinates are level-space XYZ,
# independent of the party, save name and resolution. A waypoint is
# preferable where the arrival trigger itself is part of the test.
SCENES = {
    "wreck": ("Nautiloid wreck", "WLD_Main_A:179.4:11.9:320.0"),
    "camp": ("Wilderness camp", "WLD_Main_A:-642.66:0.00:-189.84"),
    "forest": ("Forest", "WLD_Main_A:50.5:11.1:321.0"),
    "wetlands": ("Sunlit Wetlands", "WLD_Main_A:46.7:7.2:304.4"),
    "cove": ("Secluded Cove", "WLD_Main_A:317.3:2.3:551.0"),
    "grove": ("Sacred Pool", "WLD_Main_A:234.8:14.3:517.3"),
    "emerald": ("Emerald Grove stairs", "WLD_Main_A:258.06:19.85:542.05"),
    "nest": ("Owlbear Nest", "WLD_Main_A:-313.06:-2.18:-103.72"),
    "village": ("Blighted Village", "WLD_Main_A:18.09:31.56:390.94"),
    "cellar": ("Risen Road Toll House basement", "WLD_Main_A:-671.62:0.34:-414.89"),
    "stonecamp": ("Underground stone campsite", "WLD_Main_A:-976.06:13.89:-375.47"),
    "plains": ("The Risen Road", "WLD_Main_A:-49.43:34.93:551.55"),
    "goblins": ("Goblin Camp", "WLD_Main_A:-77.98:16.17:356.31"),
    "crypt": ("Dank Crypt", "WLD_Main_A:-291.7:17.0:-299.4"),
    "sanctum": ("Shattered Sanctum", "WLD_Main_A:317.6:40.91:-24.41"),
    "myconid": ("Myconid Colony", "WAYP_UND_Myconid"),
    "tower": ("Arcane Tower", "WLD_Main_A:-39.4:32.0:-275.9"),
    "grymforge": ("Grymforge", "WLD_Main_A:-625.4:14.8:345.3"),
    "sussur": ("Sussur Tree", "WLD_Main_A:-11.72:34.45:-111.89"),
    "monastery": ("Rosymorn Monastery", "WAYP_CRE_Monastery"),
    "cloister": ("Monastery courtyard", "CRE_Main_A:73.90:8.74:29.78"),
    "pass": ("Mountain Pass", "CRE_Main_A:-54.4:56.7:-125.0"),
    "astral": ("Astral Plane", "CRE_Main_A:1791.3:28.1:321.9"),
    "inn": ("Last Light Inn", "SCL_Main_A:-13.9:27.4:124.1"),
    "healing": ("Reithwin ridge west of the House of Healing", "SCL_Main_A:-250.12:36.53:38.97"),
    "battlefield": ("Ruined Battlefield", "SCL_Main_A:115.32:53.68:105.58"),
    "tollhouse": ("Reithwin Tollhouse", "SCL_Main_A:-130.87:21.86:-76.43"),
    "shar": ("Gauntlet of Shar", "SCL_Main_A:-717.0:9.2:-918.1"),
    "softstep": ("Soft-Step Trial", "SCL_Main_A:-779.93:-6.50:-753.04"),
    "moonrise": ("Moonrise Towers", "SCL_Main_A:-164.6:22.1:-170.5"),
    "hall": ("Moonrise throne room", "SCL_Main_A:-152.58:23.88:-196.65"),
    "wharf": ("Moonrise Towers docks", "SCL_Main_A:-82.59:5.40:-186.25"),
    "lookout": ("Wyrm's Lookout", "INT_Main_A:342.96:31.97:46.98"),
    "rivington": ("Rivington", "BGO_Main_A:4.7:45.1:-33.3"),
    "crossing": ("Wyrm's Crossing", "BGO_Main_A:-2.03:42.86:108.38"),
    "wyrmcamp": ("Wyrm's Crossing campsite", "BGO_Main_A:365.30:5.76:-748.83"),
    "fortress": ("Wyrm's Rock Fortress", "BGO_Main_A:19.14:73.01:210.19"),
    "city": ("Lower City", "CTY_Main_A:68.9:40.1:23.2"),
    "stairs": ("Lower City stairs", "CTY_Main_A:27.3:26.3:-76.1"),
    "curios": ("Devil's Fee", "CTY_Main_A:-43.84:37.32:11.10"),
    "diabolist": ("Devil's Fee upstairs", "CTY_Main_A:-40.56:43.83:5.53"),
    "park": ("Bloomridge Park", "CTY_Main_A:-99.2:29.9:-48.8"),
    "estate": ("Jannath's Estate", "CTY_Main_A:-248.81:21.06:-75.54"),
    "elfsong": ("Elfsong Tavern rented rooms", "CTY_Main_A:-1580.52:3.68:793.43"),
    "lodge": ("The Lodge - Quarters", "CTY_Main_A:-194.51:24.43:-89.97"),
    "docks": ("Lower City docks", "CTY_Main_A:-230.3:4.6:-180.4"),
    "cargo": ("Flymm Cargo", "CTY_Main_A:-146.75:8.73:-145.25"),
    "hope": ("House of Hope", "CTY_Main_A:-6529.0:5.5:2920.5"),
    "undercity": ("Undercity Ruins", "CTY_Main_A:-140.2:17.2:940.2"),
    "pier": ("Undercity Ruins pier", "CTY_Main_A:-90.3:-31.1:1160.5"),
}


def scene_destination(name):
    if name not in SCENES:
        raise ValueError("unknown scene, see tools/test-linux --list-scenes")
    return SCENES[name][1]


def destinations(game):
    """Use only the waypoint keys and act names from the installed game."""
    import lz4.block
    result = {}
    with (game/"Data/Gustav.pak").open("rb") as f:
        signature, version, offset, length, *_ = HEADER.unpack(f.read(HEADER.size))
        if (signature, version) != (b"LSPK", 18):
            raise ValueError("unsupported BG3 package")
        f.seek(offset)
        count, packed = struct.unpack("<II", f.read(8))
        if count > 1000000 or packed + 8 != length or packed > 32 << 20:
            raise ValueError("unsupported package index")
        entries = lz4.block.decompress(f.read(packed), uncompressed_size=count*ENTRY.size)
        for name, low, high, part, flags, size, raw in ENTRY.iter_unpack(entries):
            if name.split(b"\0", 1)[0].decode("utf-8") not in GOALS:
                continue
            if part or max(size, raw) > 1024*1024 or (flags & 15) not in (0, 2):
                raise ValueError("unsupported waypoint data")
            f.seek(low+(high << 32))
            text = f.read(size)
            if flags & 15:
                text = lz4.block.decompress(text, uncompressed_size=raw)
            pattern = r'(?m)^DB_WaypointInfo\("([A-Za-z0-9]+)","(WAYP_[A-Za-z0-9_]+)",'
            for act, waypoint in re.findall(pattern, text.decode("utf-8")):
                if act in LEVELS:
                    result[waypoint] = act
    return result


def pack(files):
    """Write a single-file v18 package containing only the generated add-on."""
    import lz4.block
    data = bytearray(HEADER.size)
    entries = bytearray()
    for path, content in files.items():
        name = path.encode("ascii")
        content = content.replace("\n", "\r\n").encode("utf-8")
        encoded = lz4.block.compress(content, store_size=False)
        entries.extend(ENTRY.pack(name, len(data), 0, 0, 0x22, len(encoded), len(content)))
        data.extend(encoded)
        data.extend(b"\xad" * ((HEADER.size-len(data)) % 64))
    index = lz4.block.compress(bytes(entries), store_size=False)
    HEADER.pack_into(data, 0, b"LSPK", 18, len(data), 8+len(index), 0, 0, bytes(16), 1)
    data.extend(struct.pack("<II", len(files), len(index)))
    data.extend(index)
    return bytes(data)


def goal(level, action):
    # Switching levels runs normal entry scripts. Do it once, even if a
    # cinematic or quest sends the party somewhere unexpected.
    return f'''Version 1
SubGoalCombiner SGC_AND
INITSECTION

KBSECTION

IF
LevelGameplayStarted(_Level, 0)
AND
_Level != "{level}"
AND
NOT DB_BG3PT_Locating(1)
THEN
DB_BG3PT_Locating(1);
TimerLaunch("BG3PT_ChangeLevel", 3000);

IF
TimerFinished("BG3PT_ChangeLevel")
THEN
TeleportPartiesToLevelWithMovie("{level}", "BG3PT_Arrived", "");

IF
LevelGameplayStarted("{level}", 0)
AND
NOT DB_BG3PT_Visited(1)
THEN
DB_BG3PT_Locating(1);
DB_BG3PT_Visited(1);
TimerLaunch("BG3PT_Locate", 3500);

IF
TimerFinished("BG3PT_Locate")
AND
GetHostCharacter(_Avatar)
{action}

EXITSECTION

ENDEXITSECTION
ParentTargetEdge "Start"
'''


def position(destination):
    fields = destination.split(":")
    if len(fields) != 4 or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{1,63}", fields[0]):
        raise ValueError("expected a listed waypoint or LEVEL:X:Y:Z")
    values = [float(item) for item in fields[1:]]
    if not all(math.isfinite(v) and abs(v) <= 100000 for v in values):
        raise ValueError("invalid coordinates")
    return fields[0], values


def route(destination, ids):
    if destination in ids:
        act = ids[destination]
        if act not in LEVELS or not re.fullmatch(r"WAYP_[A-Za-z0-9_]+", destination):
            raise ValueError("invalid waypoint")
        return goal(LEVELS[act], f'''AND
DB_WaypointInfo("{act}", "{destination}", _Item, _Destination)
THEN
TeleportTo(_Avatar, _Destination, "", 1, 1, 1, 1, 1);''')
    if destination.startswith("WAYP_"):
        raise ValueError("unknown waypoint, see tools/test-linux --list-waypoints")
    level, values = position(destination)
    xyz = ", ".join(f"{n:.6f}" for n in values)
    return goal(level, f'''THEN
TeleportToPosition(_Avatar, {xyz}, "", 1, 1, 1, 1, 1);''')


def documents():
    desc = {"Folder": ("LSString", FOLDER), "MD5": ("LSString", ""),
            "Name": ("LSString", "BG3PT Locator"), "PublishHandle": ("uint64", "0"),
            "UUID": ("guid", MODULE), "Version64": ("int64", VERSION)}
    def node(parent, name, attributes):
        child = ET.SubElement(parent, "node", id=name)
        for key, (kind, value) in attributes.items():
            ET.SubElement(child, "attribute", id=key, type=kind, value=value)
        return child
    def document(region):
        doc = ET.Element("save")
        ET.SubElement(doc, "version", major="4", minor="8", revision="0", build="700")
        root = node(ET.SubElement(doc, "region", id=region), "root", {})
        return doc, ET.SubElement(root, "children")
    def xml(doc):
        ET.indent(doc)
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(doc, encoding="unicode")
    metadata, config = document("Config")
    node(config, "Conflicts", {})
    node(config, "Dependencies", {})
    info = node(config, "ModuleInfo", dict(desc, Author=("LSString", "BG3PT"),
                Description=("LSString", "Offline rendering tests"), UUID=("FixedString", MODULE),
                FileSize=("uint64", "0"), CharacterCreationLevelName=("FixedString", ""),
                MenuLevelName=("FixedString", ""), Type=("FixedString", "Add-on"),
                LobbyLevelName=("FixedString", ""), NumPlayers=("uint8", "4"),
                PhotoBooth=("FixedString", ""), StartupLevelName=("FixedString", ""),
                Tags=("LSString", "")))
    node(ET.SubElement(info, "children"), "PublishVersion", {"Version64": ("int64", VERSION)})
    node(info.find("children"), "Scripts", {})
    settings, root = document("ModuleSettings")
    mods = ET.SubElement(node(root, "Mods", {}), "children")
    node(mods, "ModuleShortDesc", dict(desc, Folder=("LSString", "GustavX"), Name=("LSString", "GustavX"),
                                        UUID=("guid", "cb555efe-2d9e-131f-8195-a89329d218ea")))
    node(mods, "ModuleShortDesc", desc)
    return xml(metadata), xml(settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path)
    parser.add_argument("waypoint", nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list-scenes", action="store_true")
    args = parser.parse_args()
    if args.list_scenes:
        for key, (title, target) in SCENES.items():
            print(f"{key:12} {title:24} {target}")
        return
    if args.waypoint and args.waypoint.startswith("@"):
        try:
            args.waypoint = scene_destination(args.waypoint[1:])
        except ValueError as exc:
            parser.error(str(exc))
    try:
        import lz4.block
    except ImportError:
        parser.error("install Python lz4 to use the waypoint locator")
    try:
        ids = destinations(args.game) if not args.waypoint or ":" not in args.waypoint else {}
    except (OSError, ValueError, struct.error, lz4.block.LZ4BlockError) as exc:
        parser.error(f"reading game waypoints failed ({exc})")
    if not args.waypoint:
        if not ids:
            parser.error("no supported waypoints in the installed game data")
        for destination, act in sorted(ids.items(), key=lambda kv: (kv[1], kv[0])):
            print(LEVELS[act], destination)
        return
    if not args.out:
        parser.error("choose a staging directory")
    try:
        story = route(args.waypoint, ids)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"packages").mkdir(exist_ok=True)
    metadata, settings = documents()
    pak = pack({f"Mods/{FOLDER}/meta.lsx": metadata,
                f"Mods/{FOLDER}/Story/RawFiles/Goals/BG3PT_Locate.txt": story})
    (args.out/"packages"/(FOLDER+".pak")).write_bytes(pak)
    (args.out/"modsettings.lsx").write_text(settings, encoding="utf-8")


if __name__ == "__main__":
    main()
