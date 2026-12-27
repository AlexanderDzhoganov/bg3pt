"""Exercise the process-scoped Linux launcher without a game or GPU."""
import ctypes
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile


def child():
    directory = Path(os.environ["BG3PT_BIN"])
    if sys.argv[2:] != ["argument with spaces", "Тест"]:
        raise RuntimeError("The game command line changed")
    preload = os.environ["LD_PRELOAD"].split(":")[0]
    if not Path(preload).samefile(directory / "bg3pt.so"):
        raise RuntimeError("LD_PRELOAD selected the wrong library")
    # Check that the Linux dynamic loader actually loaded the NGX adapter.
    getattr(ctypes.CDLL(None), "NVSDK_NGX_VULKAN_EvaluateFeature_C")
    init = getattr(ctypes.CDLL(None), "NVSDK_NGX_VULKAN_Init")
    if os.getenv("BG3PT_TEST_NGX_CLIENT"):
        client = ctypes.CDLL(os.environ["BG3PT_TEST_NGX_CLIENT"], mode=ctypes.RTLD_GLOBAL)
        client.checkPaths.argtypes = [ctypes.c_void_p]
        result = client.checkPaths(init)
        if result:
            raise RuntimeError(f"Incorrect NGX feature path list for input {result - 1}")
    getattr(ctypes.CDLL(None), "NVSDK_NGX_VULKAN_GetCapabilityParameters")
    if os.getenv("BG3PT_NGX_DIR") and not Path(os.environ["BG3PT_NGX_DIR"]).is_absolute():
        raise RuntimeError("The optional NGX directory was not resolved before changing directory")

    class Layer(ctypes.Structure):
        _fields_ = [("name", ctypes.c_char * 256), ("spec", ctypes.c_uint32),
                    ("version", ctypes.c_uint32), ("description", ctypes.c_char * 256)]

    enumerate_layers = ctypes.CDLL("libvulkan.so.1").vkEnumerateInstanceLayerProperties
    enumerate_layers.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(Layer)]
    n = ctypes.c_uint32()
    if enumerate_layers(ctypes.byref(n), None):
        raise RuntimeError("Cannot enumerate Vulkan layers")
    layers = (Layer * n.value)()
    if enumerate_layers(ctypes.byref(n), layers):
        raise RuntimeError("Cannot read Vulkan layers")
    if b"VK_LAYER_BG3PT_lighting" not in {layer.name for layer in layers}:
        raise RuntimeError("Vulkan loader did not find the packaged manifest")


def steam_chain(scratch, dest, env, game):
    """Make sure Steam's launcher, reaper and container see no injected layer."""
    runtime = scratch / "Steam Linux Runtime"
    runtime.mkdir(exist_ok=True)
    prefix = []
    for name, args in [("steam-launch-wrapper", ["--"]),
                       ("reaper", ["SteamLaunch", "AppId=1086940", "--"]),
                       ("_v2-entry-point", ["--verb=waitforexitandrun", "--"])]:
        script = runtime / name
        checks = "".join(f'[ "$1" = "{arg}" ] || exit 52\nshift\n' for arg in args)
        script.write_text("""#!/bin/bash
set -eu
[ "$SDL_VIDEODRIVER" = x11 ] || exit 50
[[ ${LD_PRELOAD:-} != *bg3pt.so* && ${VK_INSTANCE_LAYERS:-} != *BG3PT* ]] || exit 51
""" + checks + 'exec "$@"\n')
        script.chmod(0o755)
        prefix.extend([script, *args])
    launcher = dest / "run-steam"
    actual = dict(env, SDL_VIDEODRIVER="x11")
    actual.pop("BG3PT_BIN", None)
    actual.pop("BG3PT_DISABLE", None)
    for wrappers in (prefix, []):
        subprocess.run([launcher, *wrappers, *game], env=actual, check=True)
    # The unmodified path should run the exact command, including arguments.
    plain = [game[0], "-I", "-B", "-c",
             "import os,sys; assert not os.getenv('BG3PT_BIN') and sys.argv[1:] == ['one two', '']",
             "one two", ""]
    subprocess.run([launcher, *prefix, *plain], env=dict(actual, BG3PT_DISABLE="1"), check=True)
    flag = dest / "steam-disabled"
    flag.touch()
    for wrappers in (prefix, []):
        subprocess.run([launcher, *wrappers, *plain], env=actual, check=True)
    flag.unlink()
    subprocess.run([launcher, *prefix, *game], env=actual, check=True)
    plain[0] = sys.executable
    subprocess.run([launcher, *prefix, *plain], env=actual, check=True)


def check_shader_files(scratch, launcher, build, game):
    """Both launchers must catch an incomplete package before starting BG3."""
    targets = (launcher.parents[1] / "cmake/Shaders.cmake").read_text()
    names = re.findall(r"^bg3pt_shader\((\w+)\)$", targets, re.MULTILINE)
    if "continuation" not in names:
        raise RuntimeError("Missing GI continuation shader in the build")
    win = launcher.with_name("run-windows.ps1").read_text()
    win_list = re.search(r"\$shaders\s*=\s*@\(([^)]*)\)", win)
    if not win_list or sorted(re.findall(r"'(\w+)'", win_list[1])) != sorted(names):
        raise RuntimeError("Windows shader checks and the build list disagree")
    dest = scratch / "incomplete"
    shaders = dest / "shaders"
    shaders.mkdir(parents=True)
    for name in ("bg3pt.json", "bg3pt.so"):
        (dest / name).symlink_to(build / name)
    for name in names:
        (shaders / f"{name}.spv").symlink_to(build / "shaders" / f"{name}.spv")
    env = dict(os.environ, BG3PT_BIN=str(dest), BG3PT_DATA=str(scratch / "check"))
    env.pop("BG3PT_NGX_DIR", None)
    for name in names:
        missing = shaders / f"{name}.spv"
        missing.unlink()
        result = subprocess.run([launcher, "--check", game], env=env, capture_output=True)
        if result.returncode == 0 or os.fsencode(missing) not in result.stderr:
            raise RuntimeError(f"Missing shader was not diagnosed: {name}")
        missing.symlink_to(build / "shaders" / missing.name)


def run(build):
    launcher = Path(__file__).resolve().parents[1] / "tools/run-linux"
    with tempfile.TemporaryDirectory(dir=build) as temp:
        scratch = Path(temp)
        executable = scratch / "Game with spaces/bin/bg3"
        executable.parent.mkdir(parents=True)
        executable.symlink_to(sys.executable)
        check_shader_files(scratch, launcher, build, executable)
        for name in ["default", "Mods & shaders", "Тест: BG3PT $ORIGIN"]:
            dest = scratch / name
            dest.mkdir()
            for item in ["bg3pt.json", "bg3pt.so", "shaders"]:
                (dest / item).symlink_to(build / item)
            env = dict(os.environ, BG3PT_BIN=str(dest), BG3PT_DATA=str(scratch / "test log"))
            env.pop("BG3PT_TEST_NGX_CLIENT", None)
            if len(sys.argv) > 2:
                env["BG3PT_TEST_NGX_CLIENT"] = str(Path(sys.argv[2]).resolve())
            env.pop("BG3PT_NGX_DIR", None)
            env.pop("BG3PT_NGX_FIRST", None)
            env.pop("VK_LAYER_PATH", None)
            env.pop("VK_ADD_LAYER_PATH", None)
            if name == "Mods & shaders":
                env["VK_LAYER_PATH"] = str(scratch / "other")
            cmd = [launcher, executable, "-I", "-B", Path(__file__).resolve(),
                   "--child", "argument with spaces", "Тест"]
            if name == "Mods & shaders":
                ngx = scratch / "Тест NGX"
                ngx.mkdir()
                env["BG3PT_NGX_DIR"] = os.path.relpath(ngx)
                empty = subprocess.run(cmd, env=env, capture_output=True)
                if empty.returncode == 0 or b"Ray Reconstruction" not in empty.stderr:
                    raise RuntimeError("Missing optional RR library was not diagnosed")
                (ngx / "libnvidia-ngx-dlssd.so.1.0").write_bytes(b"presence check only")
            subprocess.run(cmd, check=True, env=env)
            if name == "Mods & shaders":
                subprocess.run(cmd, check=True, env=dict(env, BG3PT_NGX_FIRST="1"))
                for script in ("run-linux", "run-steam"):
                    (dest / script).symlink_to(launcher.with_name(script))
                steam_chain(scratch, dest, env, cmd[1:])
    print("Verified Steam and Linux launch, command line, NGX exports and Vulkan discovery")


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child()
    else:
        run(Path(sys.argv[1]).resolve())
