#!/usr/bin/env python3
"""Locate BG3 test scenes from save metadata without unpacking saves."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import zlib


def header(stream):
    """Read the fixed part of a single-file BG3 v18 package."""
    length = os.fstat(stream.fileno()).st_size
    if not 48 <= length <= 512 << 20:
        raise ValueError("unexpected save size")
    magic, version, offset, size = struct.unpack("<4sIQI", stream.read(20))
    if (magic, version) != (b"LSPK", 18) or offset < 40 or size < 8 or offset + size > length:
        raise ValueError("expected a BG3 version 18 package")
    return offset, size


def stage_name(file):
    """Sandbox identifier independent of file names or archive paths."""
    if not file.is_file() or file.suffix.lower() != ".lsv":
        raise ValueError("expected a .lsv file")
    with file.open("rb") as src:
        header(src)
        src.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    return "Area-" + digest.hexdigest()[:16]


def stage_save(story, file, folder, filename):
    """Make Continue load one clean copy. Never copy a test slot back."""
    return _stage_slots(story, {folder: (file, filename)})[0]


def stage_files(story, files):
    """Expose compatible saves together in Load Game. Deduplicate by contents."""
    slots = {}
    for file in files:
        name = stage_name(file)
        slots.setdefault("BG3PT__" + name, (file, name + ".lsv"))
    if not slots:
        raise ValueError("no test saves requested")
    return _stage_slots(story, slots)


def _stage_slots(story, slots):
    reserve = story.parent / "stashed"
    # Check every source and destination before hiding the current slots.
    for folder, (file, filename) in slots.items():
        out = story / folder
        if (folder != out.name or out.parent != story or out == story or out.name in ("", "..") or
                filename != Path(filename).name or not filename.lower().endswith(".lsv") or
                any(p.is_symlink() for p in (story, reserve, out, out / filename,
                                              reserve / folder, reserve / folder / filename)) or
                file.resolve().is_relative_to(story.parent.resolve())):
            raise ValueError("expected a save outside the sandbox destination")
    story.mkdir(parents=True, exist_ok=True)
    # A test can create two quicksaves with the same name on consecutive
    # runs. Keep both out of Continue's search path, without overwriting one.
    for old in story.iterdir():
        if old.is_dir() and old.name not in slots:
            reserve.mkdir(exist_ok=True)
            dest = reserve
            if os.path.lexists(reserve / old.name):
                dest = Path(tempfile.mkdtemp(prefix="run-", dir=reserve))
            old.rename(dest / old.name)
    result = []
    for folder, (file, filename) in slots.items():
        out = story / folder
        if not out.exists() and (reserve / folder).exists():
            (reserve / folder).rename(out)
        out.mkdir(exist_ok=True)
        # Replace the directory entry, even if a stale test file is hardlinked.
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            staged = Path(tmp) / filename
            shutil.copyfile(file, staged)
            staged.replace(out / filename)
        result.append(out / filename)
    return result


def lz4_block(data, length):
    try:
        from lz4.block import decompress, LZ4BlockError
    except ImportError as exc:
        raise SystemExit("Install the Python lz4 package to read the save inventory") from exc
    try:
        return decompress(data, uncompressed_size=length)
    except LZ4BlockError as exc:
        raise ValueError("invalid LZ4 block") from exc


def unpack(data, method, size):
    if method == 0:
        return data
    if method == 1:
        reader = zlib.decompressobj()
        result = reader.decompress(data, size + 1)
        if not reader.eof or reader.unused_data:
            raise ValueError("invalid compressed metadata")
    elif method == 2:
        result = lz4_block(data, size)
    elif method == 3:
        try:
            from compression import zstd
        except ImportError:
            try:
                import zstandard as zstd
            except ImportError as exc:
                raise SystemExit("Install Python zstandard or use Python 3.14+") from exc
            try:
                decoder = zstd.ZstdDecompressor(max_window_size=8192)
                if zstd.frame_content_size(data) not in (-1, size):
                    raise ValueError("unexpected Zstandard content size")
                result = decoder.decompress(data, max_output_size=size)
            except zstd.ZstdError as exc:
                raise ValueError("invalid Zstandard block") from exc
        else:
            try:
                reader = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 23})
                result = reader.decompress(data, size + 1)
                if not reader.eof:
                    raise ValueError("incomplete Zstandard metadata")
            except zstd.ZstdError as exc:
                raise ValueError("invalid Zstandard block") from exc
    else:
        raise ValueError("unsupported metadata compression")
    if len(result) != size:
        raise ValueError("unexpected metadata size")
    return result


def metadata(file):
    with file.open("rb") as stream:
        offset, size = header(stream)
        stream.seek(offset)
        count, packed = struct.unpack("<II", stream.read(8))
        if not 0 < count <= 4096 or packed + 8 != size or packed > 2 << 20:
            raise ValueError("invalid save directory")
        entry = struct.Struct("<256sIHBBII")
        directory = unpack(stream.read(packed), 2, count * entry.size)
        for name, low, high, part, flags, stored, raw in entry.iter_unpack(directory):
            if name.split(b"\0", 1)[0] != b"SaveInfo.json":
                continue
            start = low + (high << 32)
            if (part or start < 40 or start + stored > offset or
                    not 0 < stored <= 1 << 20 or raw > 1 << 20):
                raise ValueError("invalid metadata range")
            stream.seek(start)
            return json.loads(unpack(stream.read(stored), flags & 15, raw))
        raise ValueError("no SaveInfo.json")


def location(file):
    info = metadata(file)
    member = info["Active Party"]["Characters"][0]
    x, y, z = member["Position"]
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError("invalid position")
    return dict(level=str(info["Current Level"]), region=str(member.get("Subregion", "")),
                position=[x, y, z], version=str(info["Game Version"]))


def destination(file):
    """Use the first party position only, without loading the other save."""
    row = location(file)
    xyz = ":".join(f"{n:.6f}" for n in row["position"])
    target = row["level"] + ":" + xyz
    # Use the same level and coordinate validation as --position.
    from waypoint import position
    position(target)
    return target


def inventory(paths):
    if not paths:
        base = Path(os.getenv("XDG_DATA_HOME") or Path.home()/".local/share")
        story = base/"Larian Studios/Baldur's Gate 3/PlayerProfiles/Public/Savegames/Story"
        for index, file in enumerate(sorted(story.glob("*/*.lsv"),
                                            key=lambda p: p.stat().st_mtime, reverse=True)):
            yield index, file
    for p in paths:
        if p.is_dir():
            for pattern in ("*.lsv", "*/*.lsv"):
                for file in sorted(p.glob(pattern)):
                    yield None, file
        else:
            yield None, p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*",
                        help="save or directory, default is the native Linux Story profile")
    parser.add_argument("--match", default="", help="filter by level or subregion")
    parser.add_argument("--json", action="store_true", help="print one JSON record per save")
    parser.add_argument("--destination", type=Path, metavar="SAVE",
                        help="read one LEVEL:X:Y:Z locator target at full precision")
    args = parser.parse_args()
    if args.destination is not None:
        if args.paths or args.match or args.json:
            parser.error("--destination accepts a single save without filters")
        try:
            print(destination(args.destination))
        except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error,
                OverflowError, RecursionError, zlib.error) as error:
            parser.error(f"reading the destination failed ({error})")
        return
    count = errors = 0
    for index, file in inventory(args.paths):
        try:
            row = location(file)
        except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error,
                OverflowError, RecursionError, zlib.error) as error:
            print(f"{str(file)!r} {error}", file=sys.stderr)
            errors += 1
            continue
        if args.match.lower() not in (row["level"] + " " + row["region"]).lower():
            continue
        count += 1
        if args.json:
            print(json.dumps(dict(index=index, file=str(file), **row)))
        else:
            name = index if index is not None else str(file)
            line = f'{name}\t{row["level"]}\t{row["region"]}\t'
            line += " ".join(f"{n:.1f}" for n in row["position"]) + f'\t{row["version"]}'
            print("".join(c if c.isprintable() or c == "\t" else "?" for c in line))
    return 1 if errors or not count else 0


if __name__ == "__main__":
    sys.exit(main())
