"""Grab layer: tests for pecheck on small PE files made here."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pecheck  # noqa: E402


def make_pe(path, dlls):
    """A 64-bit PE with one section that holds an import table naming dlls."""
    pe, optsize, sect_rva, raw = 0x40, 240, 0x1000, 0x200
    body = bytearray()
    desc_size = 20 * (len(dlls) + 1)
    names = bytearray()
    descs = bytearray()
    for d in dlls:
        descs += struct.pack("<IIIII", 0, 0, 0, sect_rva + desc_size + len(names), 0)
        names += d.encode() + b"\0"
    descs += bytes(20)
    body = descs + names
    head = bytearray(raw)
    head[0:2] = b"MZ"
    struct.pack_into("<I", head, 0x3C, pe)
    head[pe:pe + 4] = b"PE\0\0"
    struct.pack_into("<HH", head, pe + 4, 0x8664, 1)
    struct.pack_into("<H", head, pe + 20, optsize)
    opt = pe + 24
    struct.pack_into("<H", head, opt, 0x20B)
    struct.pack_into("<II", head, opt + 112 + 8, sect_rva, len(body))
    sec = opt + optsize
    head[sec:sec + 8] = b".idata\0\0"
    struct.pack_into("<IIII", head, sec + 8, len(body), sect_rva, len(body), raw)
    Path(path).write_bytes(bytes(head) + bytes(body))


class PeCheck(unittest.TestCase):
    def test_reads_imports(self):
        with tempfile.TemporaryDirectory() as t:
            make_pe(Path(t) / "a.exe", ["KERNEL32.dll", "nvcuda.dll"])
            self.assertEqual(pecheck.imports(Path(t) / "a.exe"), ["KERNEL32.dll", "nvcuda.dll"])

    def test_only_driver_missing_passes(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "cuda").mkdir()
            make_pe(t / "a.exe", ["nvcuda.dll", "cublas64_13.dll", "api-ms-win-crt-heap-l1-1-0.dll"])
            make_pe(t / "cuda" / "cublas64_13.dll", ["cublasLt64_13.dll"])
            make_pe(t / "cuda" / "cublasLt64_13.dll", [])
            self.assertIsNone(pecheck.check(t / "a.exe", [t / "cuda"]))

    def test_other_missing_fails(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            make_pe(t / "a.exe", ["nvcuda.dll", "cublas64_13.dll"])
            make_pe(t / "cublas64_13.dll", ["cublasLt64_13.dll"])
            err = pecheck.check(t / "a.exe")
            self.assertIn("cublaslt64_13.dll", err)
            self.assertNotIn("nvcuda", err)


if __name__ == "__main__":
    unittest.main()
