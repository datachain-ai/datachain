"""Showcase partial ZIP reads (`ZipVFile` / `process_zip`) and `TreeFile` export.

Demonstrates:
- Indexing `.zip` members lazily with `process_zip` so only selected entries are read
  from the archive (supporting range/partial reads on remote storage via `ZipVFile`)
- Attaching relative paths, POSIX file modes, and SHA-256 digests with `TreeFile`
- Exporting a directory tree cleanly with `to_storage(..., placement="relpath")`
"""

import hashlib
import os
import stat
import tempfile
import zipfile
from pathlib import Path

import datachain as dc
from datachain.lib.zip import process_zip


def build_sample_zip(zip_path: Path) -> None:
    """Create a sample ZIP archive containing scripts, configs, and large padding."""
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "configs/app.toml",
            'name = "demo"\nmode = "fast"\n',
            compress_type=zipfile.ZIP_DEFLATED,
        )
        zf.writestr(
            "bin/run.sh",
            "#!/bin/sh\necho hello from datachain\n",
            compress_type=zipfile.ZIP_STORED,
        )
        zf.writestr(
            "unused/blob.bin",
            b"\x00" * 65536,
            compress_type=zipfile.ZIP_STORED,
        )


def to_tree_file(file: dc.File) -> dc.TreeFile:
    """Convert a selected ZIP member into a `TreeFile` with mode and SHA-256 digest."""
    # `file.path` is "<archive.zip>/<member_relpath>"; strip the archive prefix.
    _, relpath = file.path.split("/", 1)
    data = file.read_bytes()
    digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
    mode = 0o755 if relpath.endswith(".sh") else 0o644
    return file.as_tree_file(relpath, mode=mode, digest=digest)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir, dc.Session("ziptree", in_memory=True):
        root = Path(tmpdir)
        archive_path = root / "bundle.zip"
        build_sample_zip(archive_path)

        # 1. List ZIP archive members lazily via process_zip (backed by ZipVFile)
        members = (
            dc.read_storage(archive_path).settings(prefetch=0).gen(file=process_zip)
        )
        print("=== Indexed ZIP members (without extracting unused blobs) ===")
        members.select("file.path", "file.size").order_by("file.path").show()

        # 2. Filter to only the entries we need, wrap as TreeFile with mode + digest
        selected = (
            members.filter(~dc.C("file.path").glob("*.bin"))
            .map(tree=to_tree_file)
            .save("release_tree")
        )
        print("\n=== Selected TreeFile entries ===")
        selected.select("tree.relpath", "tree.digest", "tree.size").order_by(
            "tree.relpath"
        ).show()

        # 3. Export TreeFile entries preserving relative directory layout & permissions
        export_dir = root / "exported"
        selected.to_storage(export_dir, signal="tree", placement="relpath")

        print("\n=== Exported directory tree ===")
        for exported in sorted(p for p in export_dir.rglob("*") if p.is_file()):
            rel = exported.relative_to(export_dir)
            perm = oct(stat.S_IMODE(os.stat(exported).st_mode))
            print(f"  {rel} (mode={perm}, bytes={exported.stat().st_size})")


if __name__ == "__main__":
    main()
