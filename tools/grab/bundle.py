#!/usr/bin/env python3
"""Grab layer: the ready-to-run PolyStrata that Grab downloads from this fork's releases (docs/GRAB.md, "Реліз для Grab").

One zip holds a whole PolyStrata as setup would leave it after a first install, so Grab only has to unpack it:

    terminal/                  the Terminal and the server (serve/server.py), setup.py, START-HERE.bat's helpers
    terminal/python/           a private CPython (the same python-build-standalone pin as the Terminal archive) with the
                               runtime packages and NVIDIA's CUDA 13 libraries installed by setup's own pip_install
    terminal/engine-poly/      strata-poly.exe and strata-vision.exe from the zip make_poly_release.py made, put in place
                               by setup's own get_poly_prebuilt (so its BUILD.json is the one setup expects)
    engine/, START-HERE.bat    the rest of the checkout (git archive of HEAD, without the large docs folders)
    GRAB-ENGINE.json           what this bundle is: tag, commit, archs, CUDA, Python

Usage (on Windows, after terminal\\tools\\make_poly_release.py wrote strata-poly-windows-x64-<src>.zip into POLY_DIR):

    python tools/grab/bundle.py --poly POLY_DIR --tag grab-v1 --out dist

It writes dist/polystrata-grab-<tag>-windows-x64.zip and dist/polystrata-grab-<tag>-windows-x64.zip.sha256 (the
sha256sum format: "<hex>  <name>").  Nothing is uploaded.  --python-archive FILE uses a CPython archive that is already
here (it is still checked against the pin); --target linux-x86_64 makes the Linux bundle (for tests: Grab uses Windows).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "packaging"))
import package_terminal  # noqa: E402  the CPython pins (PYTHON_PINS) live there, one place for both archives

#: Tracked folders left out of the bundle: pictures and measurements for the docs, nothing a run or setup reads.
EXCLUDE = ("docs/bench-results/", "docs/media/", "docs/terminal-previews/", "docs/history/", ".github/")
#: The asset name Grab asks the release for (assets/engine.json in Grab).
ASSET = "polystrata-grab-{tag}-{target}.zip"
TARGET_SHORT = {"windows-x86_64": "windows-x64", "linux-x86_64": "linux-x64"}


def fail(msg: str) -> None:
    raise SystemExit("bundle.py: " + msg)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def publish_update(dest: Path, tag: str, target: str, digest: str) -> None:
    """Публікуємо лише сумісні збірки для керованого двигуна Windows."""
    import re

    if target != "windows-x86_64" or re.fullmatch(r"grab-v[1-9][0-9]{0,8}", tag) is None:
        return
    name = ASSET.format(tag=tag, target=TARGET_SHORT[target])
    if dest.name != name or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        raise ValueError("unexpected Grab release asset or digest")
    meta = {"schema": 1, "layout": 1, "tag": tag, "target": target, "asset": name,
            "size": dest.stat().st_size, "sha256": digest}
    path = dest.with_name("grab-update-v1.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    if r.returncode != 0:
        fail("git " + " ".join(args) + ": " + r.stderr.strip())
    return r.stdout.strip()


def export_tree(dest: Path) -> None:
    """The tracked files of HEAD (git archive), without EXCLUDE: a clean tree with no build folders or local files."""
    data = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", "HEAD"], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        members = [m for m in t.getmembers() if not m.name.startswith(EXCLUDE) and m.name.rstrip("/") + "/" not in EXCLUDE]
        t.extractall(dest, members=members, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))


def get_python(target: str, archive: Path | None, work: Path) -> Path:
    """The pinned standalone CPython archive, checked against its SHA-256."""
    pin = package_terminal.PYTHON_PINS[target]
    if archive is None:
        archive = work / pin["file"]
        if not archive.exists():
            print("+ download " + pin["url"], flush=True)
            req = urllib.request.Request(pin["url"], headers={"User-Agent": "grab-bundle"})
            with urllib.request.urlopen(req, timeout=300) as r, open(archive, "wb") as f:
                shutil.copyfileobj(r, f)
    got = sha256_file(archive)
    if got != pin["sha256"]:
        fail(f"{archive.name}: sha256 {got}, the pin is {pin['sha256']}")
    return archive


def unpack_python(archive: Path, terminal: Path, target: str) -> Path:
    """install_only archives hold one folder, python/: it becomes terminal/python (START-HERE.bat's bundled Python)."""
    with tarfile.open(archive) as t:
        t.extractall(terminal, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    exe = terminal / package_terminal.PYTHON_PINS[target]["python"]
    if not exe.is_file():
        fail(f"no {exe} after unpacking {archive.name}")
    return exe


def prepare(py: Path, terminal: Path, poly: Path) -> dict:
    """setup's own steps, run by the bundled Python inside the bundle (tools/grab/prepare.py)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV")}
    env.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               STRATA_POLY_PREBUILT_URL=str(poly.resolve()) + os.sep)
    out = terminal / "grab-prepare.json"
    r = subprocess.run([str(py), str(Path(__file__).with_name("prepare.py")), str(terminal), str(out)], env=env, cwd=terminal)
    if r.returncode != 0 or not out.exists():
        fail("prepare.py failed (exit %d)" % r.returncode)
    info = json.loads(out.read_text(encoding="utf-8"))
    out.unlink()
    return info


def clean(tree: Path) -> None:
    """__pycache__ folders and pip's cache: written by the steps above, made again on the user's PC."""
    for p in sorted(tree.rglob("__pycache__"), reverse=True):
        shutil.rmtree(p, ignore_errors=True)


def zip_tree(tree: Path, dest: Path) -> None:
    """Every file under `tree`, paths relative to it, in a stable order (Grab unpacks it into engine/<tag>/)."""
    root = tree.resolve()

    def inside(p: Path) -> bool:   # a symlink is kept as a copy of its file (Linux python3 -> python3.12), never outside
        return not p.is_symlink() or p.resolve().is_relative_to(root)

    files = sorted((p for p in tree.rglob("*") if p.is_file() and inside(p)), key=lambda p: p.relative_to(tree).as_posix())
    tmp = dest.with_name(dest.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True,
                         strict_timestamps=False) as z:      # pip leaves some files dated 1970
        for p in files:
            z.write(p, p.relative_to(tree).as_posix())
    os.replace(tmp, dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poly", type=Path, required=True, help="the folder with make_poly_release.py's strata-poly archive")
    ap.add_argument("--tag", required=True, help="the release tag, e.g. grab-v1")
    ap.add_argument("--out", type=Path, required=True, help="where the zip and its .sha256 go")
    ap.add_argument("--target", default="windows-x86_64", choices=sorted(TARGET_SHORT))
    ap.add_argument("--python-archive", type=Path, help="a python-build-standalone archive already here (checked against the pin)")
    ap.add_argument("--work", type=Path, help="a work folder (default: a temporary one, deleted at the end)")
    args = ap.parse_args(argv)
    if not args.poly.is_dir():
        fail(f"no folder {args.poly}")
    if any(c in args.tag for c in "/\\ "):
        fail(f"tag {args.tag!r}: no slashes or spaces")
    work = args.work or Path(tempfile.mkdtemp(prefix="grab-bundle-"))
    tree = work / "tree"
    shutil.rmtree(tree, ignore_errors=True)
    tree.mkdir(parents=True)
    try:
        export_tree(tree)
        terminal = tree / "terminal"
        py = unpack_python(get_python(args.target, args.python_archive, work), terminal, args.target)
        info = prepare(py, terminal, args.poly)
        clean(tree)
        info.update(tag=args.tag, commit=git("rev-parse", "HEAD"), target=args.target,
                    python=package_terminal.PYTHON_VERSION, layout=1)
        (tree / "GRAB-ENGINE.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        args.out.mkdir(parents=True, exist_ok=True)
        name = ASSET.format(tag=args.tag, target=TARGET_SHORT[args.target])
        dest = args.out / name
        zip_tree(tree, dest)
        digest = sha256_file(dest)
        (args.out / (name + ".sha256")).write_text(f"{digest}  {name}\n", encoding="utf-8")
        publish_update(dest, args.tag, args.target, digest)
        print(f"{dest}\n  {dest.stat().st_size:,} bytes, sha256 {digest}")
    finally:
        if args.work is None:
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
