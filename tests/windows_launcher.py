"""Check a Windows launcher in a disposable extracted folder without starting BG3."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run(build):
    with tempfile.TemporaryDirectory(prefix="bg3pt-launch-") as tmp:
        root = Path(tmp)
        folder = root / "Мод & shaders"
        folder.mkdir()
        for name in ("run-windows.exe", "bg3pt.json", "bg3pt.dll"):
            shutil.copyfile(build / name, folder / name)
        shutil.copytree(build / "shaders", folder / "shaders")
        launcher = folder / "run-windows.exe"
        game = root / "Game with spaces" / "bin" / "bg3.exe"
        game.parent.mkdir(parents=True)
        data = root / "private data"
        env = dict(os.environ, BG3PT_DATA=str(data))
        env.pop("BG3PT_BIN", None)

        def check(*args, error="", **extra):
            result = subprocess.run([launcher, *args], env=dict(env, **extra), cwd=root,
                                    text=True, encoding="utf-8", capture_output=True, timeout=15)
            if error:
                if result.returncode == 0 or error not in result.stderr:
                    raise RuntimeError(f"Expected {error!r}, got {result}")
            elif result.returncode:
                raise RuntimeError(f"Unexpected launcher failure {result}")
            if data.exists():
                raise RuntimeError("Preflight should not create runtime files")
            return result.stdout

        check("--help")
        check("--check", error="--check")
        check("--check", game, error="bg3.exe")
        # These are inert fixtures. --check only verifies the layout.
        game.write_bytes(b"fixture")
        other = game.with_name("bg3_dx11.exe")
        shutil.copyfile(game, other)
        check("--check", other, error="bg3.exe")
        paths = check("--check", game.relative_to(root))
        if str(folder) not in paths or str(game) not in paths:
            raise RuntimeError(f"Unicode or relative path lost in {paths!r}")
        check("--check", game, BG3PT_BIN=str(folder) + ";bad", error="semicolon")
        for name in ("bg3pt.json", "bg3pt.dll", "shaders/continuation.spv"):
            item = folder / name
            item.unlink()
            check("--check", game, error=item.name)
            item.touch()
            check("--check", game, error=item.name)
            shutil.copyfile(build / name, item)
        check("--check", game, BG3PT_BIN=str(folder))
    print("Windows launcher preflight passed")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
