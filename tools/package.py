#!/usr/bin/env python3
"""Stage and archive the standalone Linux or Windows layer from a release build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def copy(source, destination):
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError(f"Missing package input {source}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source, destination)
    destination.chmod(0o644)


def runtime_notices(folder, windows):
    # Compiler runtime notices where available. Toolchain paths vary by distro.
    if windows:
        # A relocatable cross-compiler can carry its runtime notices
        # under its own prefix while the distribution supplies SPDX.
        roots = [Path("/usr/share/licenses")]
        if compiler := shutil.which("x86_64-w64-mingw32-g++"):
            roots.insert(0, Path(compiler).resolve().parents[1] / "share" / "licenses")
        for path in ("mingw-w64-crt/COPYING.MinGW-w64-runtime.txt",
                     "mingw-w64-crt/COPYING.MinGW-w64.txt", "gcc/RUNTIME.LIBRARY.EXCEPTION",
                     "spdx/GPL-3.0-only.txt"):
            for root in roots:
                file = root / path
                if file.is_file():
                    copy(file, folder / file.name)
                    break
    elif zig := shutil.which("zig"):
        zigroot = Path(zig).resolve().parent
        for path in ("LICENSE", "lib/libcxx/LICENSE.TXT", "lib/libcxxabi/LICENSE.TXT",
                     "lib/libunwind/LICENSE.TXT"):
            file = zigroot / path
            if file.is_file():
                copy(file, folder / f"{file.parent.name if '/' in path else 'zig'}-LICENSE.txt")


def populate(folder, build, windows):
    cache = (build / "CMakeCache.txt").read_text()
    for setting in ("BG3PT_SYSTEM_SPIRV:BOOL=OFF", "BG3PT_NGX_TEST_HELPER:BOOL=OFF",
                    "CMAKE_BUILD_TYPE:STRING=Release"):
        if setting not in cache.splitlines():
            raise ValueError(f"Expected {setting} in {build}")
    layer = "bg3pt.dll" if windows else "bg3pt.so"
    launcher = "run-windows.ps1" if windows else "run-linux"
    obj = "x86_64-w64-mingw32-" if windows else ""

    # MinGW strip rewrites the PE timestamp and checksum. Keep both
    # stable across repeated exports of the same compiled files.
    def strip(name):
        env = os.environ.copy()
        env.setdefault("SOURCE_DATE_EPOCH", "315532800")  # ZIP epoch, 1980-01-01 UTC
        subprocess.run([obj + "strip", "--strip-unneeded", "-o", folder / name, build / name],
                       check=True, env=env)
        (folder / name).chmod(0o755)

    manifest = json.loads((build / "bg3pt.json").read_text())["layer"]
    if manifest["library_path"] != f"./{layer}" or manifest["name"] != "VK_LAYER_BG3PT_lighting":
        raise ValueError("Unexpected layer manifest")
    copy(ROOT / "tools" / launcher, folder / launcher)
    (folder / launcher).chmod(0o755)
    if windows:
        strip("run-windows.exe")
    else:
        copy(ROOT / "tools/run-steam", folder / "run-steam")
        (folder / "run-steam").chmod(0o755)
    copy(build / "bg3pt.json", folder / "bg3pt.json")
    copy(ROOT / "docs" / "PLAY.md", folder / "README.md")
    strip(layer)
    binary = (folder / layer).read_bytes()
    if b"vkNegotiateLoaderLayerInterfaceVersion" not in binary or b"bg3ptNgxTestFrame" in binary:
        raise ValueError("Layer exports missing or built with test hooks")
    for package in ["SPIRV-Tools", "SPIRV-Headers"] + (["MinHook"] if windows else []):
        base = package + "-LICENSE.txt"
        copy(build / base, folder / base)
    runtime_notices(folder / "notices", windows)
    targets = (ROOT / "cmake" / "Shaders.cmake").read_text()
    shaders = re.findall(r"^bg3pt_shader\((\w+)\)$", targets, re.MULTILINE)
    if not {"indirect", "gi_prepare", "gi_finish", "resolve", "refine", "continuation", "forward", "particle", "scene_copy", "solar_mask", "meter", "scatter", "transport", "detail", "volume_probe", "volume_medium", "volume_smooth", "cloud", "cloud_filter", "coverage_uv", "coverage_projected", "coverage_map", "albedo_map"}.issubset(shaders):
        raise ValueError("Unable to read the shader list")
    for name in shaders:
        shader = Path("shaders") / (name + ".spv")
        copy(build / shader, folder / shader)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", folder / shader], check=True)
    # This additional check validates the converted SPIR-V library. The
    # standalone fragment entry point alone does not test the linker.
    test = ROOT / "build" / "test_material"
    if test.is_file():
        subprocess.run([test, folder / "shaders" / "forward.spv"], check=True)
        albedo_test = ROOT / "build" / "shaders" / "albedo_test.spv"
        if albedo_test.is_file():
            subprocess.run([test, "--albedo", folder / "shaders" / "albedo_map.spv",
                            albedo_test], check=True)
        depth_test = ROOT / "build" / "shaders" / "coverage_test.spv"
        if depth_test.is_file():
            subprocess.run([test, "--coverage", folder / "shaders" / "coverage_map.spv",
                            depth_test], check=True)


def members(path):
    return sorted(item.relative_to(path) for item in path.rglob("*") if item.is_file())


def archive(folder, output):
    listing = []
    for rel in members(folder):
        digest = hashlib.sha256((folder / rel).read_bytes()).hexdigest()
        listing.append(f"{digest}  {rel.as_posix()}\n")
    (folder / "SHA256SUMS").write_text("".join(listing), encoding="ascii", newline="\n")
    (folder / "SHA256SUMS").chmod(0o644)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as writer:
        for rel in members(folder):
            info = zipfile.ZipInfo(f"{folder.name}/{rel.as_posix()}")
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | stat.S_IMODE((folder / rel).stat().st_mode)) << 16
            writer.writestr(info, (folder / rel).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(output) as reader:
        for rel in members(folder):
            if reader.read(f"{folder.name}/{rel.as_posix()}") != (folder / rel).read_bytes():
                raise ValueError(f"Archive verification failed on {rel}")


def package(platform, build, output):
    stem = "bg3pt-" + platform
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".stage-") as tmp:
        folder = Path(tmp) / stem
        bundle = folder.with_suffix(".zip")
        populate(folder, build, platform == "windows")
        archive(folder, bundle)
        dest = output / stem
        if dest.exists() or dest.is_symlink():
            # Never recursively replace a directory. Refuse unknown files or
            # linked destinations before updating the owned release staging area.
            if dest.is_symlink() or not dest.is_dir() or any(p.is_symlink() for p in dest.rglob("*")):
                raise ValueError(f"Unexpected directory {dest}")
            extra = set(members(dest)) - set(members(folder))
            if extra:
                raise ValueError(f"Choose another --output. {dest} contains extra files {extra}")
            for rel in members(folder):
                (dest / rel).parent.mkdir(exist_ok=True, parents=True)
                os.replace(folder / rel, dest / rel)
        else:
            folder.rename(dest)
        published = output / bundle.name
        os.replace(bundle, published)
        print(f"{hashlib.sha256(published.read_bytes()).hexdigest()}  {published}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=("linux", "windows", "both"), nargs="?", default="both")
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--output", type=Path, default=ROOT / "out")
    args = parser.parse_args()
    for name in (("linux", "windows") if args.platform == "both" else (args.platform,)):
        package(name, args.build / name, args.output)
