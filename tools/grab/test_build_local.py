"""Grab layer: build_local's check and the arguments it builds with, with the PC's tools faked."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_local  # noqa: E402

S = build_local.setup
CARD = {"index": 0, "name": "RTX 4060", "vram_gb": 8.0, "arch": "89", "driver": "581.10"}


def faked(cuda=(13, 0), cards=(CARD,), vc=True):
    return [mock.patch.object(build_local.shutil, "which", lambda n: "/x/" + n),
            mock.patch.object(S, "gpus", lambda: list(cards)),
            mock.patch.object(S, "find_nvcc", lambda: ("/cuda/nvcc", cuda) if cuda else (None, None)),
            mock.patch.object(S, "find_vcvars", lambda v=None: Path("vcvars64.bat") if vc else None),
            mock.patch.object(S, "find_tool", lambda n: "/x/" + n)]


class Check(unittest.TestCase):
    def run_check(self, **kw):
        ps = faked(**kw)
        for p in ps:
            p.start()
        try:
            return build_local.check()
        finally:
            for p in ps:
                p.stop()

    def test_all_there(self):
        f = self.run_check()
        self.assertEqual(f["missing"], [])
        self.assertEqual(f["cuda"], "13.0")

    def test_no_toolkit(self):
        f = self.run_check(cuda=None)
        self.assertTrue([m["what"] for m in f["missing"]] == ["cuda"])

    def test_old_driver_for_cuda13(self):
        f = self.run_check(cards=({**CARD, "driver": "560.94"},))
        self.assertTrue([m["what"] for m in f["missing"]] == ["driver"])

    def test_cuda12_is_fine_for_rtx40(self):
        f = self.run_check(cuda=(12, 6), cards=({**CARD, "driver": "560.94"},))
        self.assertEqual(f["missing"], [])

    def test_no_compiler_on_windows(self):
        with mock.patch.object(S, "WIN", True):
            f = self.run_check(vc=False)
        self.assertTrue([m["what"] for m in f["missing"]] == ["compiler"])


class Build(unittest.TestCase):
    def test_builds_only_the_cards_arch(self):
        seen = {}

        def fake_build(gpu, yes, llama, vision, toolkit):
            seen.update(gpu=gpu, yes=yes, vision=vision, toolkit=toolkit)
            return Path("engine-poly")

        ps = faked() + [mock.patch.object(build_local, "deps", lambda: None),
                        mock.patch.object(S, "build_engine_poly", fake_build)]
        for p in ps:
            p.start()
        try:
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(build_local.build(), 0)
        finally:
            for p in ps:
                p.stop()
        self.assertEqual(seen["gpu"]["archs"], [89])
        self.assertFalse(seen["yes"])
        self.assertEqual((seen["vision"], seen["toolkit"]), ("none", 13))
        self.assertIn("GRAB-DONE", out.getvalue())

    def test_stops_when_something_is_missing(self):
        ps = faked(cuda=None) + [mock.patch.object(build_local, "deps", lambda: None),
                                 mock.patch.object(S, "build_engine_poly", lambda *a, **k: self.fail("built"))]
        for p in ps:
            p.start()
        try:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(build_local.build(), 3)
        finally:
            for p in ps:
                p.stop()


if __name__ == "__main__":
    unittest.main()
