"""Install the pinned Microsoft DXC Linux toolchain for both build targets."""
import argparse
import hashlib
import io
from pathlib import Path
import platform
import shutil
import tarfile
import tempfile
from urllib.request import urlopen


RELEASE = "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.10.2611/"
ARCHIVE = "linux_dxc_2026_11_25.x86_x64.tar.gz"
DIGEST = "71ee050836a94a9086dd8dfae37c7aa82e7bec55743f4601c3c38d6fb648f005"
CONTENTS = {
    "bin/dxc": "32d5dd277688863a94bbf36664505dbb84cffc8b744886e15cd3d0b36ba892e6",
    "lib/libdxcompiler.so": "52876ddc5f6ebbb1e7004c588c36f9751267d0833df154eefe7941576b96a637",
    "lib/libdxil.so": "2d77b4060d48f1fa047725913c2deda4274456c19b5ebb07da6a419324f604f2",
    "LICENSE-LLVM.txt": "729615317e28dd03907e46f0fc3b5e88f7853cee61d1a1471d2749335516b46f",
    "LICENSE-MS.txt": "734f72f239fe7b07b4c7203f294c1a7ce27095687278bab7e56d630d7c672963",
}


def complete(folder):
    for name, digest in CONTENTS.items():
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("build/dxc"))
    dest = parser.parse_args().dest
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("Install DXC for this host and set DXC to its path.")
    if not complete(dest):
        if dest.exists():
            raise SystemExit(f"{dest} already exists and differs from the pinned release. Choose a new --dest.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(RELEASE + ARCHIVE, timeout=60) as response:
            data = response.read(16 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != DIGEST:
            raise ValueError(f"{ARCHIVE} checksum mismatch")
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            root = Path(tmp) / "dxc"
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
                for member in archive:
                    name = member.name.removeprefix("./")
                    if not member.isfile() or name not in CONTENTS:
                        continue
                    out = root / name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as src, out.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                    if name == "bin/dxc":
                        out.chmod(0o755)
            if not complete(root):
                raise ValueError("Incomplete DXC package")
            root.rename(dest)
    print(dest / "bin/dxc")


if __name__ == "__main__":
    main()
