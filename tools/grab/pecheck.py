"""Grab layer: check that a Windows exe's DLLs can be found, without running it.

GitHub's Windows runners have no NVIDIA driver, so nvcuda.dll is missing there and strata-poly.exe can't start
(exit 0xC0000135).  On those runners make_poly_release.py asks this module instead: it reads the import table of
the exe and of every DLL found next to it, on PATH or in the given folders, and lists what can't be found.  Only the
driver's own DLL may be missing; anything else fails the release, as the launch check would on a PC."""
import os
import struct
import sys
from pathlib import Path

DLL_NOT_FOUND = 0xC0000135
DRIVER_DLLS = {"nvcuda.dll"}


def imports(path):
    """The DLL names in a PE file's import table (not the delay-load table: those load only when used)."""
    data = Path(path).read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError(f"{path}: not a PE file")
    nsec, optsize = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", data, opt)[0]
    dirs = opt + (112 if magic == 0x20B else 96)
    rva = struct.unpack_from("<I", data, dirs + 8)[0]   # data directory 1: imports
    sections = [struct.unpack_from("<IIII", data, opt + optsize + 40 * i + 8) for i in range(nsec)]

    def off(r):
        for vsize, vaddr, rawsize, rawptr in sections:
            if vaddr <= r < vaddr + max(vsize, rawsize):
                return rawptr + r - vaddr
        raise ValueError(f"{path}: RVA {r:#x} outside sections")

    names = []
    if not rva:
        return names
    p = off(rva)
    while True:
        name_rva = struct.unpack_from("<I", data, p + 12)[0]
        if not name_rva:
            return names
        s = off(name_rva)
        names.append(data[s:data.index(b"\0", s)].decode("ascii", "replace"))
        p += 20


def missing(exe, extra_dirs=()):
    """DLLs that exe needs, directly or through the DLLs it loads, and that Windows wouldn't find."""
    exe = Path(exe)
    sysroot = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    dirs = [exe.parent, sysroot / "System32", sysroot]
    dirs += [Path(d) for d in extra_dirs]
    dirs += [Path(d) for d in os.environ.get("PATH", "").split(os.pathsep) if d]

    def find(name):
        for d in dirs:
            hit = d / name
            if hit.is_file():
                return hit
        return None

    seen, lost, todo = set(), set(), [exe]
    while todo:
        for name in imports(todo.pop()):
            key = name.lower()
            if key in seen or key.startswith(("api-ms-win-", "ext-ms-")):
                continue
            seen.add(key)
            hit = find(name)
            if hit is None:
                lost.add(key)
            elif hit.parent.resolve() != (sysroot / "System32").resolve():
                todo.append(hit)   # system DLLs are trusted; ours and CUDA's are followed
    return sorted(lost)


def check(exe, extra_dirs=()):
    """Returns an error text, or None when only the driver's DLLs are missing."""
    lost = [n for n in missing(exe, extra_dirs) if n not in DRIVER_DLLS]
    return f"{exe} needs DLLs that can't be found: {', '.join(lost)}" if lost else None


if __name__ == "__main__":
    print(check(sys.argv[1], sys.argv[2:]) or "ok")
