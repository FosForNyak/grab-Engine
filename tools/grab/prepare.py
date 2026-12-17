"""Grab layer: run by bundle.py with the bundle's own Python, inside the bundle's terminal/ folder.

It does what setup.py does on a first install, with setup's own functions, so the result is the tree setup expects:
the runtime packages (pip_install, which writes setup's .strata-pip.json stamp) and the ready-made strata-poly from
STRATA_POLY_PREBUILT_URL (get_poly_prebuilt: checks the archive's BUILD.json against this tree's source hash, installs
NVIDIA's CUDA 13 libraries from pip, puts the engine in engine-poly/).  No GPU is needed or touched.

    python prepare.py TERMINAL_DIR OUT_JSON
"""
import json
import os
import sys
import tarfile
import zipfile
from pathlib import Path


def main() -> int:
    terminal, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    sys.path.insert(0, str(terminal))
    os.chdir(terminal)
    import setup

    if setup.ROOT != terminal:
        raise SystemExit(f"prepare.py: setup.py is {setup.ROOT}, not the bundle's {terminal}")
    setup.pip_install(setup.runtime_packages(), "PolyStrata's Python packages")

    base = Path(setup.POLY_PREBUILT_URL)
    archive = base / setup.poly_asset()
    if not archive.is_file():
        raise SystemExit(f"prepare.py: no {archive.name} in {base} (is it the archive of this commit's engine?)")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            build = json.loads(z.read("BUILD.json"))
    else:
        with tarfile.open(archive) as t:
            build = json.load(t.extractfile("BUILD.json"))
    archs = [int(a) for a in build["archs"]]
    # the GPU setup would have found: every card the archive is built for, a CUDA 13 driver.  get_poly_prebuilt reads
    # nothing else from it, and on Windows it starts nothing.
    gpu = {"arch": archs[-1], "archs": archs, "driver": f"{setup.MIN_DRIVER}.0", "name": "bundle"}
    if not setup.get_poly_prebuilt(gpu):
        raise SystemExit("prepare.py: setup did not install the ready-made strata-poly (see above)")
    eng = setup.ROOT / setup.ENGINE_POLY_DIR
    if not (eng / setup.POLY_EXE).is_file():
        raise SystemExit(f"prepare.py: no {setup.POLY_EXE} in {eng}")
    libs = setup.cuda_lib_dirs(13)
    if not libs:
        raise SystemExit("prepare.py: NVIDIA's CUDA 13 libraries are not in the bundle's Python")
    rel = lambda p: Path(p).resolve().relative_to(terminal.parent).as_posix()  # noqa: E731
    out.write_text(json.dumps({"poly_asset": archive.name, "archs": archs, "cuda": build.get("cuda"),
                               "src": build.get("src"), "version": build.get("version"),
                               "engine": rel(eng / setup.POLY_EXE), "cuda_dirs": [rel(d) for d in libs],
                               "python_exe": rel(sys.executable)}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
