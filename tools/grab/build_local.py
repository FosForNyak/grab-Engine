"""Grab layer: build strata-poly from this checkout on the user's own PC, for their GPU only.

Grab runs it with the checkout's own virtualenv (terminal/.venv), which it creates with the system Python:

    terminal/.venv/Scripts/python.exe tools/grab/build_local.py check            what is there and what is missing
    terminal/.venv/Scripts/python.exe tools/grab/build_local.py build [--vision gpu] [--gpu N]

`build` installs the engine's Python packages into that virtualenv (requirements.txt and requirements-build.txt, again
only when they changed), checks the tools, and compiles with setup.build_engine_poly(): only the card's own architecture,
into terminal/build-poly, so a second build compiles only what changed.  It never installs the CUDA Toolkit, Visual
Studio or a driver: what is missing is listed and the build stops.

Lines that start with "GRAB-" are for Grab: GRAB-CHECK {json} once the tools are known, GRAB-DONE {json} at the end."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2] / "terminal"
sys.path.insert(0, str(TERMINAL))
import setup  # noqa: E402

REQS = [TERMINAL / "requirements.txt", TERMINAL / "requirements-build.txt"]
STAMP = Path(sys.prefix) / ".grab-deps"
DRIVER_FOR_13 = 580          # CUDA 13.0 needs an NVIDIA driver 580 or newer


def deps():
    """The engine's Python packages in this virtualenv, installed again only when the requirement files changed."""
    h = hashlib.sha256(b"".join(r.read_bytes() for r in REQS if r.exists())).hexdigest()
    if STAMP.exists() and STAMP.read_text().strip() == h:
        print("Python packages: up to date", flush=True)
        return
    print("Installing the engine's Python packages into its own folder ...", flush=True)
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    for r in REQS:
        if r.exists():
            cmd += ["-r", str(r)]
    subprocess.run(cmd, check=True)
    STAMP.write_text(h)


def check(gpu_index=None):
    """What a build needs on this PC.  Returns a dict; "missing" lists what to install: {"what": key, "text": plain words}, key one of
    gpu, cuda, driver, compiler, cmake, ninja (Grab words them in the user's language)."""
    found = {"gpu": None, "nvcc": None, "cuda": None, "compiler": None, "cmake": None, "ninja": None, "missing": []}
    miss = found["missing"]

    def lack(what, text):
        miss.append({"what": what, "text": text})
    cards = setup.gpus() if shutil.which("nvidia-smi") else []
    if gpu_index is not None:
        cards = [g for g in cards if g["index"] == gpu_index]
    if not cards:
        lack("gpu", "NVIDIA GPU with its driver (nvidia-smi was not found or lists no card)")
    else:
        found["gpu"] = cards[0]
    nvcc, ver = setup.find_nvcc()
    if nvcc:
        found["nvcc"], found["cuda"] = nvcc, f"{ver[0]}.{ver[1]}"
    arch = int(found["gpu"]["arch"]) if found["gpu"] else 0
    need = (13, 0) if arch >= 120 else (12, 0)
    if not nvcc or ver < need:
        lack("cuda", f"NVIDIA CUDA Toolkit {'13.0' if need >= (13, 0) else '12.x or 13.0'} "
                    "(https://developer.nvidia.com/cuda-downloads)" + (f"; found CUDA {found['cuda']}" if nvcc else ""))
    elif ver >= (13, 0) and found["gpu"]:
        try:
            drv = int(str(found["gpu"].get("driver", "0")).split(".")[0])
        except ValueError:
            drv = 0
        if drv and drv < DRIVER_FOR_13:
            lack("driver", f"NVIDIA driver {DRIVER_FOR_13} or newer for CUDA 13 (found {found['gpu']['driver']})")
    if setup.WIN:
        vc = setup.find_vcvars(ver if nvcc else None)
        found["compiler"] = str(vc) if vc else None
        if not vc:
            lack("compiler", "Visual Studio 2022 Build Tools with \"Desktop development with C++\" "
                        "(https://visualstudio.microsoft.com/visual-cpp-build-tools/)")
    else:
        found["compiler"] = shutil.which("g++")
        if not found["compiler"]:
            lack("compiler", "a C++ compiler (g++, package build-essential)")
    found["cmake"], found["ninja"] = setup.find_tool("cmake"), setup.find_tool("ninja")
    for t in ("cmake", "ninja"):
        if not found[t]:
            lack(t, f"{t} in the engine's Python (pip install -r requirements-build.txt)")
    return found


def build(vision="none", gpu_index=None):
    deps()
    found = check(gpu_index)
    print("GRAB-CHECK " + json.dumps(found), flush=True)
    if found["missing"]:
        print("Missing for the build: " + "; ".join(m["text"] for m in found["missing"]), flush=True)
        return 3
    gpu = {**found["gpu"], "archs": [int(found["gpu"]["arch"])]}
    toolkit = 13 if tuple(int(x) for x in found["cuda"].split(".")) >= (13, 0) else 12
    print(f"Building strata-poly for {gpu['name']} (sm_{gpu['arch']}) with CUDA {found['cuda']} ...", flush=True)
    eng = setup.build_engine_poly(gpu, yes=False, llama=setup.llama_override(), vision=vision, toolkit=toolkit)
    print("GRAB-DONE " + json.dumps({"engine": str(eng), "arch": gpu["arch"], "cuda": found["cuda"],
                                     "vision": vision}), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["check", "build"])
    ap.add_argument("--vision", choices=["none", "gpu", "cpu"], default="none",
                    help="also build the image encoder (gpu: with CUDA, slower)")
    ap.add_argument("--gpu", type=int, help="the card as nvidia-smi numbers it (default: the first)")
    a = ap.parse_args(argv)
    os.chdir(TERMINAL)
    if a.what == "check":
        found = check(a.gpu)
        print("GRAB-CHECK " + json.dumps(found), flush=True)
        return 3 if found["missing"] else 0
    return build(a.vision, a.gpu)


if __name__ == "__main__":
    sys.exit(main())
