"""Build, checksum and verify the native installer for an adjacent Studio ZIP."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "Windows-builds"
VERSION = json.loads((ROOT / "hullres_desktop/package.json").read_bytes())["version"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(mode):
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    stem = f"MaritimeStudio-{VERSION}-{mode}"
    archive = OUTPUT / (stem + "-preview.zip")
    exe = OUTPUT / (stem + "-Setup.exe")
    if archive.with_suffix(".sha256").read_text(encoding="ascii").split() != [digest(archive), archive.name]:
        raise ValueError("ZIP and SHA file do not agree")
    code = (ROOT / "tools/WindowsSetup.cs").read_text(encoding="utf-8")
    code = code.replace("@VERSION@", VERSION).replace("@FILE@", archive.name).replace("@MODE@", mode)
    code = code.replace("@DIGEST@", archive.with_suffix(".sha256").read_text().split()[0].upper())
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "setup.cs"
        src.write_text(code, encoding="utf-8-sig")
        tmp = src.with_suffix(".exe")
        subprocess.run(
            [
                str(compiler),
                "/nologo",
                "/target:winexe",
                "/platform:x64",
                "/optimize+",
                "/r:System.Windows.Forms.dll",
                "/r:System.Drawing.dll",
                "/r:System.IO.Compression.dll",
                "/r:System.IO.Compression.FileSystem.dll",
                "/r:Microsoft.CSharp.dll",
                "/win32icon:" + str(ROOT / "hullres_desktop/src-tauri/icons/icon.ico"),
                "/out:" + str(tmp),
                str(src),
            ],
            check=True,
        )
        (src.parent / archive.name).write_bytes(b"deliberately invalid payload")
        if subprocess.run([str(tmp), "--verify"]).returncode != 3:
            raise ValueError("Installer failed tamper test")
        shutil.copyfile(tmp, exe)
    subprocess.run([str(exe), "--verify"], check=True)
    exe.with_suffix(".sha256").write_text(digest(exe) + "  " + exe.name + "\n", encoding="ascii")
    print(exe.name, "verified, incorrect payload rejected", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "online", "both"), nargs="?", default="both")
    args = parser.parse_args()
    for profile in ["online", "offline"] if args.mode == "both" else [args.mode]:
        build(profile)
