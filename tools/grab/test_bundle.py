"""Grab layer: tests for tools/grab/bundle.py that need no network, no CUDA and no Windows.

    python -m pytest tools/grab/test_bundle.py
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle  # noqa: E402


def test_zip_tree_is_stable(tmp_path):
    tree = tmp_path / "tree"
    (tree / "b").mkdir(parents=True)
    (tree / "b" / "x.txt").write_text("x")
    (tree / "a.txt").write_text("a")
    z1, z2 = tmp_path / "1.zip", tmp_path / "2.zip"
    bundle.zip_tree(tree, z1)
    bundle.zip_tree(tree, z2)
    names = zipfile.ZipFile(z1).namelist()
    assert names == sorted(names) and "b/x.txt" in names
    assert names == zipfile.ZipFile(z2).namelist()
    assert not (tmp_path / "1.zip.part").exists()


def test_sha256_file(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"grab")
    assert bundle.sha256_file(f) == hashlib.sha256(b"grab").hexdigest()


def test_update_metadata(tmp_path):
    target = "windows-x86_64"
    path = tmp_path / "polystrata-grab-grab-v12-windows-x64.zip"
    path.write_bytes(b"sample")
    digest = bundle.sha256_file(path)
    meta = tmp_path / "grab-update-v1.json"
    for tag in ("grab-dev", "grab-v0", "grab-v02", "grab-v12-rc1"):
        bundle.publish_update(path, tag, target, digest)
        assert not meta.exists()
    bundle.publish_update(path, "grab-v12", "linux-x86_64", digest)
    assert not meta.exists()
    bundle.publish_update(path, "grab-v12", target, digest)
    assert json.loads(meta.read_text()) == {
        "schema": 1, "layout": 1, "tag": "grab-v12", "target": target,
        "asset": path.name, "sha256": digest, "size": 6,
    }


def test_asset_names():
    assert bundle.ASSET.format(tag="grab-v1", target=bundle.TARGET_SHORT["windows-x86_64"]) == \
        "polystrata-grab-grab-v1-windows-x64.zip"


def test_bad_tag_is_refused(tmp_path):
    try:
        bundle.main(["--poly", str(tmp_path), "--tag", "a/b", "--out", str(tmp_path / "o")])
    except SystemExit as e:
        assert e.code not in (0, None)
    else:
        raise AssertionError("a tag with a slash was accepted")


def test_symlink_inside_is_copied_outside_is_not(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "python3.12").write_text("py")
    (tree / "python3").symlink_to("python3.12")
    (tmp_path / "secret").write_text("no")
    (tree / "out").symlink_to(tmp_path / "secret")
    z = tmp_path / "t.zip"
    bundle.zip_tree(tree, z)
    names = zipfile.ZipFile(z).namelist()
    assert "python3" in names and "out" not in names
    assert zipfile.ZipFile(z).read("python3") == b"py"
