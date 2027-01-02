import errno
import hashlib
import inspect
import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fsspec.callbacks import Callback
from pydantic import Field, ValidationError

import datachain as dc
from datachain import File, FileError, ModelStore, TreeFile
from datachain.lib.file_export import CONTENT_DIGEST_CHUNK_SIZE, validate_relpaths
from datachain.lib.model_store import BUILTIN_MODELS
from tests.utils import e2e_subprocess_env

DIGEST_A = f"sha256:{'a' * 64}"
DIGEST_B = f"sha256:{'b' * 64}"
DIGEST_C = f"sha256:{'c' * 64}"


def _sha256(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _write(root: Path, rel: str, content: bytes, mode: int = 0o644) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if os.name != "nt":
        os.chmod(path, mode)
    return path


def _tf(src: Path, path: str, relpath: str, **kw) -> TreeFile:
    return TreeFile(source=src.as_uri(), path=path, relpath=relpath, **kw)


class _FakeCloudClient:
    def __init__(self, prefix: str, uploaded: list):
        self.PREFIX = prefix
        self.fs = type("FS", (), {"makedirs": staticmethod(lambda *a, **k: None)})()
        self._uploaded = uploaded

    def upload(self, data, rel_path, write_config=None):
        self._uploaded.append(data.read() if hasattr(data, "read") else data)
        return File(source=f"{self.PREFIX}bkt", path=rel_path)


class TestTreeFileModelAndPersistence:
    def test_exports_builtin_and_hidden_fields(self):
        assert dc.TreeFile is TreeFile
        assert issubclass(TreeFile, File)
        assert BUILTIN_MODELS["TreeFile"] == "datachain.lib.tree_file"
        assert ModelStore.get("TreeFile") is TreeFile
        assert "mode" in TreeFile._hidden_fields
        assert "digest" not in TreeFile._hidden_fields
        assert "relpath" not in TreeFile._hidden_fields

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "abc",
            "sha256:0000",
            f"sha256:{'A' * 64}",
            f"sha256:{'g' * 64}",
            f"{DIGEST_A}\n",
        ],
    )
    def test_digest_format_validation(self, bad):
        with pytest.raises(ValidationError, match="sha256:"):
            TreeFile(path="a.txt", relpath="a.txt", digest=bad)

    @pytest.mark.parametrize("bad_mode", [-1, -0o755, True, False, "755", 3.14])
    def test_mode_validation(self, bad_mode):
        with pytest.raises(ValidationError):
            TreeFile(path="a.txt", relpath="a.txt", mode=bad_mode)

    def test_mutated_negative_mode_rejected_on_export(self, test_session, tmp_path):
        src = tmp_path / "src"
        _write(src, "a.txt", b"hi")
        tf = _tf(src, "a.txt", "a.txt", mode=0o644)
        tf._set_stream(test_session.catalog)
        tf.mode = -1
        with pytest.raises(ValueError, match="non-negative"):
            tf.export(tmp_path / "out")

    def test_st_mode_with_file_type_bits_accepted(self):
        tf = TreeFile(path="a.txt", relpath="a.txt", mode=0o100755)
        assert tf.mode == 0o100755

    def test_as_tree_file_and_chain_roundtrip(self, test_session, tmp_path):
        src = tmp_path / "src"
        data = b"#!/bin/sh\necho hi\n"
        _write(src, "nested/run.sh", data)
        digest = _sha256(data)

        f = File.at(src / "nested/run.sh", session=test_session)
        tf = f.as_tree_file("bin/run.sh", mode=0o755, digest=digest)
        assert (tf.relpath, tf.mode, tf.digest, tf.read_bytes()) == (
            "bin/run.sh",
            0o755,
            digest,
            data,
        )

        # Re-rooting an existing TreeFile preserves mode/digest unless cleared.
        tf_rerooted = tf.as_tree_file("alt/run.sh")
        assert (tf_rerooted.relpath, tf_rerooted.mode, tf_rerooted.digest) == (
            "alt/run.sh",
            0o755,
            digest,
        )
        tf_cleared = tf.as_tree_file("alt/run.sh", mode=None, digest=None)
        assert (tf_cleared.relpath, tf_cleared.mode, tf_cleared.digest) == (
            "alt/run.sh",
            None,
            None,
        )

        def to_tree(file: File) -> TreeFile:
            return file.as_tree_file(
                "bin/run.sh", mode=0o755, digest=file.content_digest()
            )

        dc.read_storage(src.as_uri(), session=test_session).map(tree=to_tree).save(
            "tree_as_helper"
        )
        (loaded,) = dc.read_dataset("tree_as_helper", session=test_session).to_values(
            "tree"
        )
        assert isinstance(loaded, TreeFile)
        assert (loaded.relpath, loaded.mode, loaded.digest) == (
            "bin/run.sh",
            0o755,
            digest,
        )

    def test_as_tree_file_sentinel_signature_repr(self):
        for cls in (File, TreeFile):
            sig = inspect.signature(cls.as_tree_file)
            assert "<object object at" not in str(sig)
            for param_name in ("mode", "digest"):
                assert repr(sig.parameters[param_name].default) == "<UNSET>"

    def test_fresh_process_reload_and_export(self, tmp_path, catalog_tmpfile):
        src, sub_out = tmp_path / "src", tmp_path / "out"
        content = b"hello tree\n"
        _write(src, "a/hello.txt", content)
        digest = _sha256(content)

        with dc.Session("saveTree", catalog=catalog_tmpfile) as session:
            tf = TreeFile(
                source=src.as_uri(),
                path="a/hello.txt",
                size=len(content),
                relpath="dir/hello.txt",
                mode=0o755,
                digest=digest,
            )
            dc.read_values(file=[tf], session=session).save("tree_fresh_ds")

        env = e2e_subprocess_env(catalog_tmpfile)
        src_root = str(Path(__file__).resolve().parents[2] / "src")
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [src_root, env.get("PYTHONPATH")])
        )

        reload_code = (
            "import os, stat; from pathlib import Path; import datachain as dc\n"
            "with dc.Session('reloadTree'):\n"
            "    chain = dc.read_dataset('tree_fresh_ds')\n"
            "    (loaded,) = chain.to_values('file')\n"
            "    assert type(loaded).__name__ == 'TreeFile'\n"
            "    assert loaded.relpath == 'dir/hello.txt'\n"
            f"    assert loaded.mode == 0o755 and loaded.digest == {digest!r}\n"
            f"    out = Path({str(sub_out)!r})\n"
            "    chain.to_storage(out)\n"
            "    p = out / 'dir/hello.txt'\n"
            f"    assert p.read_bytes() == {content!r}\n"
            "    if os.name != 'nt':\n"
            "        assert stat.S_IMODE(p.stat().st_mode) == 0o755\n"
        )
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", reload_code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_parquet_roundtrip_preserves_relpath_and_digest(
        self, test_session, tmp_path
    ):
        src = tmp_path / "src"
        content = b"parquet payload"
        _write(src, "raw/data.bin", content)
        digest = _sha256(content)

        pq_path = tmp_path / "tree.parquet"
        dc.read_values(
            file=[
                _tf(
                    src,
                    "raw/data.bin",
                    "pkg/data.bin",
                    size=len(content),
                    mode=0o755,
                    digest=digest,
                )
            ],
            session=test_session,
        ).to_parquet(pq_path)

        (loaded,) = dc.read_parquet(
            pq_path.as_uri(), source=False, session=test_session
        ).to_values("file")
        assert isinstance(loaded, TreeFile)
        assert (loaded.relpath, loaded.digest, loaded.path, loaded.size) == (
            "pkg/data.bin",
            digest,
            "raw/data.bin",
            len(content),
        )


class TestTreeFileResolveAndDigest:
    @pytest.mark.parametrize(
        "scenario",
        [
            "unchanged",
            "etag_changed",
            "version_changed",
            "md5_changed",
            "size_changed",
            "missing_unresolved",
            "missing_deleted",
        ],
    )
    def test_resolve_tree_file(self, test_session, tmp_path, scenario):
        from datachain.client.local import FileClient

        src = tmp_path / "src"
        p = _write(src, "f.txt", b"v1")
        digest = _sha256(b"v1")
        cb = Callback()

        if scenario.startswith("missing_"):
            tf = _tf(
                src,
                "missing.txt",
                "sub/missing.txt",
                etag="" if scenario == "missing_unresolved" else "old-etag",
                mode=0o755,
                digest=DIGEST_A,
            )
            tf._set_stream(test_session.catalog, caching_enabled=True, download_cb=cb)
            res = tf.resolve()
            expected_digest = DIGEST_A if scenario == "missing_unresolved" else None
        else:
            initial = File.at(p, session=test_session).resolve()
            tf = initial.as_tree_file("bin/f.txt", mode=0o755, digest=digest)
            tf._set_stream(test_session.catalog, caching_enabled=True, download_cb=cb)
            if scenario == "etag_changed":
                mtime = p.stat().st_mtime + 2
                p.write_bytes(b"v2-updated")
                os.utime(p, (mtime, mtime))
                res = tf.resolve()
                expected_digest = None
            elif scenario == "version_changed":
                tf.version = "v1"
                info = File(
                    source=src.as_uri(),
                    path="f.txt",
                    size=tf.size,
                    etag=tf.etag,
                    version="v2",
                )
                with patch.object(FileClient, "get_file_info", return_value=info):
                    res = tf.resolve()
                expected_digest = None
            elif scenario == "md5_changed":
                tf.md5 = "oldmd5"
                info = File(
                    source=src.as_uri(),
                    path="f.txt",
                    size=tf.size,
                    etag=tf.etag,
                    version=tf.version,
                    md5="newmd5",
                )
                with patch.object(FileClient, "get_file_info", return_value=info):
                    res = tf.resolve()
                assert res.md5 == "newmd5"
                expected_digest = None
            elif scenario == "size_changed":
                tf.version = "gen-1"
                info = File(
                    source=src.as_uri(),
                    path="f.txt",
                    size=tf.size + 4,
                    etag=tf.etag,
                    version="gen-1",
                )
                with patch.object(FileClient, "get_file_info", return_value=info):
                    res = tf.resolve()
                assert res.size == tf.size + 4
                expected_digest = None
            else:
                res = tf.resolve()
                expected_digest = digest

        assert isinstance(res, TreeFile)
        assert (res.relpath, res.mode, res.digest) == (
            tf.relpath,
            0o755,
            expected_digest,
        )
        assert res._caching_enabled is True
        assert res._download_cb is cb

    def test_resolve_preserves_aliased_subclass(self, test_session, tmp_path):
        class AliasedFile(File):
            my_field: str = Field(alias="myAlias")

        src = tmp_path / "src"
        _write(src, "doc.txt", b"hi")
        for name, expected_size in [("doc.txt", 2), ("nope.txt", 0)]:
            af = AliasedFile(source=src.as_uri(), path=name, myAlias="keep")
            af._set_stream(test_session.catalog)
            res = af.resolve()
            assert isinstance(res, AliasedFile)
            assert (res.my_field, res.size) == ("keep", expected_size)

    def test_resolve_and_as_tree_file_preserve_subclass_owned_added_fields(
        self, test_session, tmp_path
    ):
        class CustomMetaFile(File):
            md5: int = 17  # type: ignore[assignment]
            is_deleted: str = "no"  # type: ignore[assignment]

        src = tmp_path / "src"
        _write(src, "doc.txt", b"hi")
        for name in ("doc.txt", "missing.txt"):
            cf = CustomMetaFile(
                source=src.as_uri(), path=name, md5=42, is_deleted="custom"
            )
            cf._set_stream(test_session.catalog)
            res = cf.resolve()
            assert isinstance(res, CustomMetaFile)
            assert res.md5 == 42
            assert res.is_deleted == "custom"

        cf_ok = CustomMetaFile(
            source=src.as_uri(), path="doc.txt", md5=42, is_deleted="yes"
        )
        cf_ok._set_stream(test_session.catalog)
        tf = cf_ok.as_tree_file("doc.txt")
        assert tf.md5 == ""
        assert tf.is_deleted is False

    def test_content_digest_streaming_and_pinning(self, test_session, tmp_path):
        src = tmp_path / "src"
        payload = b"0123456789abcdef" * (CONTENT_DIGEST_CHUNK_SIZE // 16 + 17)
        p = _write(src, "large.bin", payload)
        expected = _sha256(payload)

        f = File.at(p, session=test_session)
        assert f.content_digest() == expected
        assert f.content_digest() != f.get_hash()
        assert File.at(
            _write(src, "empty.bin", b""), session=test_session
        ).content_digest() == _sha256(b"")

        # Local/Azure (PINNED_VERSION_IS_IMMUTABLE=False) re-hash; S3/GCS reuse digest
        tf_local = f.as_tree_file("large.bin", digest=DIGEST_B)
        tf_local.version = "v1"
        assert tf_local.content_digest() == expected

        for source in ("s3://bkt", "gs://bkt"):
            tf_pinned = TreeFile(
                source=source,
                path="pinned.bin",
                version="v42",
                relpath="pinned.bin",
                digest=DIGEST_C,
            )
            tf_pinned._set_stream(test_session.catalog)
            assert tf_pinned.content_digest() == DIGEST_C

            # Mutated invalid digest on a pinned TreeFile does not bypass hashing.
            tf_pinned.digest = "oops"
            with patch.object(File, "content_digest", return_value=DIGEST_A) as mock:
                assert tf_pinned.content_digest() == DIGEST_A
                mock.assert_called_once()

        tf_az = TreeFile(
            source="az://container",
            path="blob.bin",
            version="v42",
            relpath="blob.bin",
            digest=DIGEST_C,
        )
        tf_az._set_stream(test_session.catalog)
        with patch.object(File, "content_digest", return_value=DIGEST_A) as mock:
            assert tf_az.content_digest() == DIGEST_A
            mock.assert_called_once()

    def test_open_write_invalidates_digest_immediately(self, test_session, tmp_path):
        src = tmp_path / "src"
        p = _write(src, "m.txt", b"initial")
        tf = File.at(p, session=test_session).as_tree_file(
            "m.txt", digest=_sha256(b"initial")
        )
        with pytest.raises(RuntimeError, match="boom"):
            with tf.open("wb") as fh:
                assert tf.digest is None
                fh.write(b"partial")
                raise RuntimeError("boom")
        assert tf.digest is None
        assert tf.content_digest() == _sha256(b"partial")

    def test_deleted_tree_file_rejected(self, test_session, tmp_path):
        src = tmp_path / "src"
        _write(src, "alive.txt", b"alive")
        deleted_pinned = TreeFile(
            source="s3://bkt",
            path="gone.txt",
            version="v1",
            is_deleted=True,
            relpath="gone.txt",
            digest=DIGEST_A,
        )
        deleted_pinned._set_stream(test_session.catalog)

        with pytest.raises(FileError, match="object was deleted"):
            deleted_pinned.content_digest()
        with pytest.raises(FileError, match="object was deleted"):
            deleted_pinned.resolve()
        with pytest.raises(FileError, match="object was deleted"):
            deleted_pinned.export(tmp_path / "out_single")

        out_chain = tmp_path / "out_chain"
        with pytest.raises(FileError, match="object was deleted"):
            dc.read_values(
                file=[_tf(src, "alive.txt", "alive.txt"), deleted_pinned],
                session=test_session,
            ).to_storage(out_chain)
        assert not out_chain.exists()

        out_union = tmp_path / "out_union"
        deleted_base = File(source="s3://bkt", path="deleted_base.txt", is_deleted=True)
        with pytest.raises(FileError, match="object was deleted"):
            dc.read_values(
                file=[_tf(src, "alive.txt", "alive.txt"), deleted_base],
                output={"file": File | TreeFile},
                session=test_session,
            ).to_storage(out_union)
        assert not out_union.exists()


class TestTreeFileExportAndPlacement:
    @pytest.mark.parametrize(
        "placement,expected",
        [
            (None, ["docs/a.txt", "bin/b.sh"]),
            ("relpath", ["docs/a.txt", "bin/b.sh"]),
            ("filename", ["a.txt", "b.sh"]),
            ("fullpath", ["deep/a.txt", "deep/b.sh"]),
        ],
    )
    def test_to_storage_placements(self, test_session, tmp_path, placement, expected):
        src = tmp_path / "src"
        _write(src, "deep/a.txt", b"alpha")
        _write(src, "deep/b.sh", b"beta")
        files = [
            _tf(src, "deep/a.txt", "docs/a.txt", digest=_sha256(b"alpha")),
            _tf(src, "deep/b.sh", "bin/b.sh", digest=_sha256(b"beta")),
        ]
        out = tmp_path / "out"
        dc.read_values(file=files, session=test_session).to_storage(
            out, placement=placement
        )
        assert (out / expected[0]).read_bytes() == b"alpha"
        assert (out / expected[1]).read_bytes() == b"beta"

    def test_relpath_rejected_on_base_file_and_optional_and_mixed_union(
        self, test_session, tmp_path
    ):
        src = tmp_path / "src"
        _write(src, "same.txt", b"base")
        _write(src, "other.txt", b"tree")

        chain = dc.read_storage(src.as_uri(), session=test_session)
        with pytest.raises(ValueError, match="requires TreeFile"):
            chain.to_storage(tmp_path / "fail", placement="relpath")

        base_direct = File.at(src / "same.txt", session=test_session)
        with pytest.raises(ValueError, match="requires TreeFile"):
            base_direct.export(tmp_path / "fail_direct", placement="relpath")

        out_mix_relpath = tmp_path / "out_mix_relpath"
        with pytest.raises(ValueError, match="requires TreeFile"):
            dc.read_values(
                file=[
                    _tf(src, "other.txt", "other.txt"),
                    File(source=src.as_uri(), path="same.txt"),
                ],
                output={"file": File | TreeFile},
                session=test_session,
            ).to_storage(out_mix_relpath, placement="relpath")
        assert not out_mix_relpath.exists()

        out_opt = tmp_path / "out_opt"
        dc.read_values(
            file=[_tf(src, "other.txt", "sub/other.txt"), None],
            output={"file": TreeFile | None},
            session=test_session,
        ).to_storage(out_opt)
        assert (out_opt / "sub/other.txt").read_bytes() == b"tree"

        out_mix = tmp_path / "out_mix"
        with pytest.raises(ValueError, match="relpath collision"):
            dc.read_values(
                file=[
                    File(source=src.as_uri(), path="same.txt"),
                    _tf(src, "other.txt", "same.txt"),
                ],
                output={"file": File | TreeFile},
                session=test_session,
            ).to_storage(out_mix)
        assert not out_mix.exists()

    def test_export_digest_mismatch_leaves_no_output(self, test_session, tmp_path):
        src = tmp_path / "src"
        p = _write(src, "data.txt", b"original")
        chain = dc.read_values(
            file=[_tf(src, "data.txt", "data.txt", digest=_sha256(b"original"))],
            session=test_session,
        ).persist()
        p.write_bytes(b"tampered")

        out = tmp_path / "out"
        with pytest.raises(FileError, match="Digest mismatch"):
            chain.to_storage(out)
        assert not (out / "data.txt").exists()
        assert not out.exists() or list(out.iterdir()) == []

    def test_cloud_export_verifies_digest_and_skips_symlink(
        self, test_session, tmp_path
    ):
        src = tmp_path / "src"
        _write(src, "p.bin", b"cloud")
        for prefix in ("s3://", "gs://", "az://"):
            uploaded: list[bytes] = []
            fake = _FakeCloudClient(prefix, uploaded)
            dst = f"{prefix}bkt/out"

            tf = _tf(src, "p.bin", "pkg/p.bin", digest=_sha256(b"cloud"))
            tf._set_stream(test_session.catalog)
            with patch.object(
                File, "_resolve_destination", return_value=(fake, "out/pkg/p.bin")
            ):
                tf.export(dst, link_type="symlink")
            assert uploaded == [b"cloud"]

            uploaded.clear()
            tf_bad = _tf(src, "p.bin", "pkg/p.bin", digest=DIGEST_A)
            tf_bad._set_stream(test_session.catalog)
            with (
                patch.object(
                    File, "_resolve_destination", return_value=(fake, "out/pkg/p.bin")
                ),
                pytest.raises(FileError, match="Digest mismatch"),
            ):
                tf_bad.export(dst)
            assert uploaded == []

    @pytest.mark.skipif(os.name == "nt", reason="POSIX mode/symlink semantics")
    def test_posix_modes_readonly_overwrite_and_mode_none_preservation(
        self, test_session, tmp_path
    ):
        src, out = tmp_path / "src", tmp_path / "out"
        for name in ("exec.sh", "plain.txt", "ro.txt", "suid.sh", "secret.txt"):
            _write(src, name, name.encode(), mode=0o644)

        out.mkdir()
        (out / "secret.txt").write_bytes(b"old")
        os.chmod(out / "secret.txt", 0o600)

        files = [
            _tf(src, "exec.sh", "exec.sh", mode=0o755),
            _tf(src, "plain.txt", "plain.txt", mode=0o644),
            _tf(src, "ro.txt", "ro.txt", mode=0o444),
            _tf(src, "suid.sh", "suid.sh", mode=0o4755),
            _tf(src, "secret.txt", "secret.txt", mode=None),
        ]
        dc.read_values(file=files, session=test_session).to_storage(out)

        assert stat.S_IMODE((out / "exec.sh").stat().st_mode) == 0o755
        assert stat.S_IMODE((out / "plain.txt").stat().st_mode) == 0o644
        assert stat.S_IMODE((out / "ro.txt").stat().st_mode) == 0o444
        assert stat.S_IMODE((out / "suid.sh").stat().st_mode) == 0o755
        assert stat.S_IMODE((out / "secret.txt").stat().st_mode) == 0o600

        _write(src, "ro.txt", b"ro-v2")
        dc.read_values(
            file=[_tf(src, "ro.txt", "ro.txt", mode=0o444)], session=test_session
        ).to_storage(out)
        assert (out / "ro.txt").read_bytes() == b"ro-v2"
        assert stat.S_IMODE((out / "ro.txt").stat().st_mode) == 0o444

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks/chmod test")
    def test_symlink_and_copy_export_reexport_behavior(self, test_session, tmp_path):
        src, out = tmp_path / "src", tmp_path / "out"
        payload = b"#!/bin/sh\necho ok\n"
        src_file = _write(src, "run.sh", payload, mode=0o644)
        digest = _sha256(payload)

        chain = dc.read_values(
            file=[_tf(src, "run.sh", "bin/run.sh", mode=0o755, digest=digest)],
            session=test_session,
        ).settings(cache=False)
        dst = out / "bin/run.sh"
        chain.to_storage(out, link_type="symlink")
        chain.to_storage(out, link_type="symlink")
        assert dst.is_symlink()
        assert stat.S_IMODE(src_file.stat().st_mode) == 0o644

        chain.to_storage(out, link_type="copy")
        assert not dst.is_symlink()
        assert dst.read_bytes() == payload
        assert stat.S_IMODE(dst.stat().st_mode) == 0o755
        assert stat.S_IMODE(src_file.stat().st_mode) == 0o644

        dc.read_values(
            file=[_tf(src, "run.sh", "run.sh", mode=0o755, digest=digest)],
            session=test_session,
        ).settings(cache=False).to_storage(src, link_type="symlink")
        assert stat.S_IMODE(src_file.stat().st_mode) == 0o644

        with pytest.raises(FileError, match="Digest mismatch"):
            dc.read_values(
                file=[_tf(src, "run.sh", "bin/bad.sh", mode=0o755, digest=DIGEST_A)],
                session=test_session,
            ).settings(cache=False).to_storage(out, link_type="symlink")
        assert not (out / "bin/bad.sh").is_symlink()

        out2 = tmp_path / "out2"
        f = File.at(src / "run.sh", session=test_session)
        f.export(out2, placement="filename", use_cache=True, link_type="symlink")
        dst2 = out2 / "run.sh"
        assert dst2.is_symlink()
        f.export(out2, placement="filename", use_cache=True, link_type="copy")
        assert not dst2.is_symlink()
        assert dst2.read_bytes() == payload

        # Symlink source exported onto itself with link_type="symlink" stays intact.
        link_src = src / "self_link.sh"
        link_src.symlink_to(src_file)
        dc.read_values(
            file=[_tf(src, "self_link.sh", "self_link.sh", digest=digest)],
            session=test_session,
        ).settings(cache=False).to_storage(src, link_type="symlink")
        assert link_src.is_symlink()
        assert link_src.resolve() == src_file.resolve()

        # Copy export of uncached TreeFile without digest over itself leaves source
        # untouched, and still detects stale etag changes on source.
        plain_src = _write(src, "plain.sh", payload, mode=0o644)
        dc.read_values(
            file=[_tf(src, "plain.sh", "plain.sh", mode=0o755, digest=None)],
            session=test_session,
        ).settings(cache=False).to_storage(src, link_type="copy")
        assert stat.S_IMODE(plain_src.stat().st_mode) == 0o644

        stale_tf = (
            File.at(plain_src, session=test_session).resolve().as_tree_file("plain.sh")
        )
        mtime = plain_src.stat().st_mtime + 2
        plain_src.write_bytes(b"mutated")
        os.utime(plain_src, (mtime, mtime))
        with pytest.raises(
            FileNotFoundError, match=r"changed (on the source|in storage)"
        ):
            stale_tf.export(src, use_cache=False, link_type="copy")

        # Symlink source exported onto itself with use_cache=True or File.save()
        # preserves the symlink rather than repointing into cache or replacing it.
        cached_link = src / "cached_link.sh"
        cached_link.symlink_to(src_file)
        tf_link = _tf(src, "cached_link.sh", "cached_link.sh", digest=digest)
        tf_link._set_stream(test_session.catalog)
        tf_link.export(src, use_cache=True, link_type="symlink")
        assert cached_link.is_symlink()
        assert cached_link.resolve() == src_file.resolve()

        save_link = src / "save_link.sh"
        save_link.symlink_to(src_file)
        f_link = File.at(save_link, session=test_session)
        f_link.save(str(save_link))
        assert save_link.is_symlink()
        assert save_link.resolve() == src_file.resolve()

        # Failed symlink replacement leaves the existing working symlink intact.
        out_sym = tmp_path / "out_sym"
        f_sym = File.at(src_file, session=test_session)
        f_sym.export(
            out_sym, placement="filename", use_cache=False, link_type="symlink"
        )
        target_sym = out_sym / "run.sh"
        assert target_sym.is_symlink()
        with (
            patch("os.symlink", side_effect=OSError(errno.EACCES, "denied")),
            pytest.raises(OSError, match="denied"),
        ):
            f_sym.export(
                out_sym, placement="filename", use_cache=False, link_type="symlink"
            )
        assert target_sym.is_symlink()
        assert target_sym.resolve() == src_file.resolve()

    def test_nested_tree_file_signal_and_default_base_file_collision_check(
        self, test_session, tmp_path, mocker
    ):
        from datachain.lib.data_model import DataModel
        from datachain.lib.dc import DataChain

        class TaskAsset(DataModel):
            name: str
            file: TreeFile

        src, out = tmp_path / "src", tmp_path / "out"
        payload = b"#!/bin/sh\necho nested\n"
        _write(src, "raw/run.sh", payload)
        tf = _tf(
            src,
            "raw/run.sh",
            "scripts/run.sh",
            mode=0o755,
            digest=_sha256(payload),
        )
        dc.read_values(
            asset=[TaskAsset(name="t1", file=tf)],
            session=test_session,
        ).to_storage(out, signal="asset.file")
        dst = out / "scripts/run.sh"
        assert dst.read_bytes() == payload
        if os.name != "nt":
            assert stat.S_IMODE(dst.stat().st_mode) == 0o755

        # Default placement=None on plain File still enforces fullpath collisions
        # and keeps the single to_iter pass.
        v1 = File(source="s3://bkt", path="p.txt", version="v1", etag="e1", size=2)
        v2 = File(source="s3://bkt", path="p.txt", version="v2", etag="e2", size=2)
        out_coll = tmp_path / "out_coll"
        with pytest.raises(ValueError, match="same destination path"):
            dc.read_values(file=[v1, v2], session=test_session).to_storage(out_coll)
        assert not out_coll.exists()

        spy = mocker.spy(DataChain, "to_iter")
        out_single = tmp_path / "out_single"
        dc.read_values(
            file=[File(source=src.as_uri(), path="raw/run.sh")],
            session=test_session,
        ).to_storage(out_single)
        assert spy.call_count == 1
        assert (out_single / "raw/run.sh").read_bytes() == payload


class TestTreeFilePreflightAndSymlinkSafety:
    @pytest.mark.parametrize(
        "relpaths,match",
        [
            ([""], "must not be empty"),
            (["/abs/path.txt"], "must not be absolute"),
            (["dir/"], "must not be a directory"),
            (["../escape.txt"], "must not contain"),
            (["a/../b.txt"], "must not contain"),
            (["."], "must not contain"),
            (["a//b.txt"], "empty segments"),
            (["bad\x00name.txt"], "NUL"),
            (["a/b.txt", "a/b.txt"], "relpath collision"),
            (["\u00e9clair.txt", "e\u0301clair.txt"], "relpath collision"),
            (["a", "a/b"], "file-vs-directory"),
            (["a/b", "a"], "file-vs-directory"),
        ],
    )
    def test_validate_relpaths_rejections(self, relpaths, match):
        with pytest.raises(ValueError, match=match):
            validate_relpaths(relpaths)

    @pytest.mark.parametrize(
        "relpaths,match",
        [
            (["README.md", "readme.md"], "relpath collision"),
            (["include/xt_DSCP.h", "include/xt_dscp.h"], "relpath collision"),
            (["Dir", "dir/file.txt"], "file-vs-directory"),
        ],
    )
    def test_validate_relpaths_case_insensitive_rejections(
        self, tmp_path, relpaths, match
    ):
        with pytest.raises(ValueError, match=match):
            validate_relpaths(relpaths, case_insensitive=True)
        with patch(
            "datachain.lib.file_export._is_case_insensitive_dir", return_value=True
        ):
            with pytest.raises(ValueError, match=match):
                validate_relpaths(relpaths, output=tmp_path)

    def test_validate_relpaths_allows_distinct_case_on_cloud_and_case_sensitive_fs(
        self, test_session, tmp_path
    ):
        pairs = ["include/xt_DSCP.h", "include/xt_dscp.h"]
        validate_relpaths(pairs)
        for prefix in ("s3://", "gs://", "az://"):
            validate_relpaths(pairs, output=f"{prefix}bucket/out")
        with patch(
            "datachain.lib.file_export._is_case_insensitive_dir", return_value=False
        ):
            validate_relpaths(pairs, output=tmp_path)

        # End-to-end cloud export allows case-distinct relpaths even from macOS.
        src = tmp_path / "src"
        _write(src, "upper.h", b"#define DSCP 1\n")
        _write(src, "lower.h", b"#define dscp 2\n")
        files = [
            _tf(src, "upper.h", "include/xt_DSCP.h"),
            _tf(src, "lower.h", "include/xt_dscp.h"),
        ]

        class _PathCaptureClient(_FakeCloudClient):
            def upload(self, data, rel_path, write_config=None):
                self._uploaded.append(rel_path)
                return File(source=f"{self.PREFIX}bkt", path=rel_path)

        for prefix in ("s3://", "gs://", "az://"):
            uploaded: list[str] = []
            fake = _PathCaptureClient(prefix, uploaded)
            with patch.object(
                File,
                "_resolve_destination",
                side_effect=lambda dst, *a, _f=fake, **kw: (_f, dst),
            ):
                dc.read_values(file=files, session=test_session).to_storage(
                    f"{prefix}bkt/linux"
                )
            assert sorted(uploaded) == [
                f"{prefix}bkt/linux/include/xt_DSCP.h",
                f"{prefix}bkt/linux/include/xt_dscp.h",
            ]

    def test_preflight_failure_writes_zero_files(self, test_session, tmp_path):
        src, out = tmp_path / "src", tmp_path / "out"
        _write(src, "ok.txt", b"ok")
        _write(src, "bad.txt", b"bad")
        with pytest.raises(ValueError, match="must not contain"):
            dc.read_values(
                file=[_tf(src, "ok.txt", "ok.txt"), _tf(src, "bad.txt", "../bad.txt")],
                session=test_session,
            ).to_storage(out)
        assert not (out / "ok.txt").exists()

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks test")
    def test_parent_symlink_rejected_and_leaf_symlink_replaced_safely(
        self, test_session, tmp_path
    ):
        src, out, outside = tmp_path / "src", tmp_path / "out", tmp_path / "outside"
        out.mkdir()
        outside.mkdir()
        _write(src, "sub/pwn.txt", b"evil")
        (out / "sub").symlink_to(outside)

        tf = _tf(src, "sub/pwn.txt", "sub/pwn.txt")
        with pytest.raises(ValueError, match="symlink escape"):
            dc.read_values(file=[tf], session=test_session).to_storage(out)
        tf._set_stream(test_session.catalog)
        for placement in (None, "relpath"):
            with pytest.raises(FileError, match="symlink escape"):
                tf.export(out, placement=placement)
        assert not (outside / "pwn.txt").exists()

        # Explicit non-relpath placements allow user-created symlink subdirectories.
        tf.export(out, placement="filepath")
        assert (outside / "pwn.txt").read_bytes() == b"evil"
        (outside / "pwn.txt").unlink()
        base_f = File(source=src.as_uri(), path="sub/pwn.txt")
        base_f._set_stream(test_session.catalog)
        base_f.export(out, placement="filepath")
        assert (outside / "pwn.txt").read_bytes() == b"evil"

        outside_file = outside / "precious.txt"
        outside_file.write_bytes(b"precious")
        os.chmod(outside_file, 0o600)
        (out / "a.txt").symlink_to(outside_file)
        _write(src, "a.txt", b"new-content")
        dc.read_values(
            file=[_tf(src, "a.txt", "a.txt", mode=0o755)], session=test_session
        ).to_storage(out)
        assert not (out / "a.txt").is_symlink()
        assert (out / "a.txt").read_bytes() == b"new-content"
        assert stat.S_IMODE((out / "a.txt").stat().st_mode) == 0o755
        assert outside_file.read_bytes() == b"precious"
        assert stat.S_IMODE(outside_file.stat().st_mode) == 0o600

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks test")
    def test_internal_symlink_aliased_parent_dirs_rejected(
        self, test_session, tmp_path
    ):
        src, out = tmp_path / "src", tmp_path / "out"
        (out / "real").mkdir(parents=True)
        (out / "alias").symlink_to(out / "real")
        (out / "self_alias").symlink_to(out)

        with pytest.raises(ValueError, match="relpath collision"):
            validate_relpaths(["real/a.txt", "alias/a.txt"], output=out)

        with pytest.raises(ValueError, match="relpath collision"):
            validate_relpaths(["a.txt", "self_alias/a.txt"], output=out)

        with pytest.raises(ValueError, match="file-vs-directory"):
            validate_relpaths(["real/sub/a.txt", "alias/sub"], output=out)

        _write(src, "x.txt", b"one")
        _write(src, "y.txt", b"two")
        with pytest.raises(ValueError, match="relpath collision"):
            dc.read_values(
                file=[
                    _tf(src, "x.txt", "real/same.txt"),
                    _tf(src, "y.txt", "alias/same.txt"),
                ],
                session=test_session,
            ).to_storage(out)
        assert not (out / "real" / "same.txt").exists()

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks test")
    def test_mixed_file_tree_file_and_file_save_replace_leaf_symlink_safely(
        self, test_session, tmp_path
    ):
        src, out, outside = tmp_path / "src", tmp_path / "out", tmp_path / "outside"
        out.mkdir()
        outside.mkdir()

        outside_plain = outside / "precious_plain.txt"
        outside_plain.write_bytes(b"keep-plain")
        os.chmod(outside_plain, 0o600)

        outside_tree = outside / "precious_tree.txt"
        outside_tree.write_bytes(b"keep-tree")
        os.chmod(outside_tree, 0o600)

        _write(src, "plain.txt", b"new-plain")
        _write(src, "tree.txt", b"new-tree")

        plain_dst = out / "plain.txt"
        tree_dst = out / "tree.txt"
        plain_dst.symlink_to(outside_plain)
        tree_dst.symlink_to(outside_tree)

        dc.read_values(
            file=[
                File(source=src.as_uri(), path="plain.txt"),
                _tf(src, "tree.txt", "tree.txt"),
            ],
            output={"file": File | TreeFile},
            session=test_session,
        ).to_storage(out)

        assert not plain_dst.is_symlink()
        assert plain_dst.read_bytes() == b"new-plain"
        assert outside_plain.read_bytes() == b"keep-plain"
        assert stat.S_IMODE(outside_plain.stat().st_mode) == 0o600

        assert not tree_dst.is_symlink()
        assert tree_dst.read_bytes() == b"new-tree"
        assert outside_tree.read_bytes() == b"keep-tree"
        assert stat.S_IMODE(outside_tree.stat().st_mode) == 0o600

        save_dst = out / "direct.txt"
        save_dst.symlink_to(outside_plain)
        f = File.at(src / "plain.txt", session=test_session)
        saved = f.save(str(save_dst))
        assert not save_dst.is_symlink()
        assert save_dst.read_bytes() == b"new-plain"
        assert saved.read_bytes() == b"new-plain"
        assert outside_plain.read_bytes() == b"keep-plain"

    def test_resolve_destination_client_config_isolation(self, test_session, tmp_path):
        src = tmp_path / "src"
        _write(src, "a.txt", b"payload")
        f = File.at(src / "a.txt", session=test_session)

        catalog = test_session.catalog
        catalog.client_config = {"anon": True}
        catalog.source_client_configs["s3://bkt"] = {
            "endpoint_url": "http://127.0.0.1:9000",
            "key": "SRC_KEY",
            "secret": "SRC_SECRET",
            "token": "SRC_TOKEN",
            "anon": True,
        }
        catalog.source_client_configs["gs://gbkt"] = {"token": "anon"}

        captured: list[tuple[str, dict | None]] = []

        def fake_get_client(uri: str, *, client_config: dict | None = None, **config):
            captured.append(
                (str(uri), client_config if client_config is not None else config)
            )
            return object()

        with patch.object(catalog, "get_client", side_effect=fake_get_client):
            _, rel_path = f._resolve_destination(
                "s3://bkt/out/a.txt",
                client_config={
                    "aws_access_key_id": "DST_KEY",
                    "aws_secret_access_key": "DST_SECRET",
                },
            )
            _, rel_gcs = f._resolve_destination(
                "gs://gbkt/out/g.txt", client_config={"anon": False}
            )
            _, rel_private = f._resolve_destination(
                "s3://private-dst/out/d.txt",
                client_config={"region_name": "us-east-2"},
            )
            _, rel_default = f._resolve_destination("s3://bkt/out/b.txt")

        assert (rel_path, rel_gcs, rel_private, rel_default) == (
            "out/a.txt",
            "out/g.txt",
            "out/d.txt",
            "out/b.txt",
        )
        assert captured == [
            (
                "s3://bkt",
                {
                    "aws_access_key_id": "DST_KEY",
                    "aws_secret_access_key": "DST_SECRET",
                },
            ),
            ("gs://gbkt", {"anon": False}),
            ("s3://private-dst", {"region_name": "us-east-2"}),
            ("s3://bkt", {}),
        ]

    @pytest.mark.skipif(os.name == "nt", reason="POSIX NAME_MAX=255 / fchmod test")
    def test_atomic_write_long_basename_near_name_max(self, test_session, tmp_path):
        src, out = tmp_path / "src", tmp_path / "out"
        long_name = "x" * 240 + ".txt"
        payload = b"long filename payload"
        _write(src, long_name, payload)

        tf = _tf(src, long_name, long_name, mode=0o755, digest=_sha256(payload))
        dc.read_values(file=[tf], session=test_session).to_storage(out)
        dst = out / long_name
        assert dst.read_bytes() == payload
        assert stat.S_IMODE(dst.stat().st_mode) == 0o755
        assert [p.name for p in out.iterdir()] == [long_name]

        save_dst = tmp_path / ("s" * 240 + ".txt")
        saved = File.at(src / long_name, session=test_session).save(str(save_dst))
        assert saved.read_bytes() == payload
        assert stat.S_IMODE(save_dst.stat().st_mode) != 0

    def test_win_verbatim_prefix_and_parent_check(self, monkeypatch, tmp_path):
        from datachain.fs.utils import _strip_win_verbatim
        from datachain.lib.file_export import _check_parent_within_output

        with monkeypatch.context() as mp:
            mp.setattr(os, "name", "nt")
            assert _strip_win_verbatim(r"\\?\C:\out\bin") == r"C:\out\bin"
            assert _strip_win_verbatim(r"\\?\UNC\srv\share\out") == r"\\srv\share\out"
            assert (
                _strip_win_verbatim(r"\\?\Volume{1234}\out") == r"\\?\Volume{1234}\out"
            )
            assert _strip_win_verbatim(r"C:\out\bin") == r"C:\out\bin"

        if os.name == "nt":
            out = tmp_path / "out"
            out_abs = os.path.abspath(out)
            dst = os.path.join(out_abs, "bin", "b.sh")

            def fake_realpath(p: str) -> str:
                if os.path.normcase(p) == os.path.normcase(os.path.dirname(dst)):
                    return "\\\\?\\" + p
                return p

            with patch("os.path.realpath", side_effect=fake_realpath):
                resolved = _check_parent_within_output(out_abs, dst)
                assert resolved == os.path.dirname(dst)
                validate_relpaths(["docs/a.txt", "bin/b.sh"], output=out)

            # Real symlink/junction escape with verbatim prefix is still rejected.
            outside = os.path.abspath(tmp_path / "outside")
            with (
                patch(
                    "os.path.realpath",
                    side_effect=lambda p: (
                        "\\\\?\\" + outside
                        if os.path.normcase(p) == os.path.normcase(os.path.dirname(dst))
                        else p
                    ),
                ),
                pytest.raises(ValueError, match="symlink escape"),
            ):
                _check_parent_within_output(out_abs, dst)

    def test_case_probe_windows_obstructions_and_export_errors(
        self, test_session, monkeypatch, tmp_path
    ):
        from datachain.client.local import FileClient
        from datachain.lib.file_export import _is_case_insensitive_dir

        # _is_case_insensitive_dir falls back when temp-file probe raises OSError.
        with patch("tempfile.mkstemp", side_effect=PermissionError("read-only")):
            assert _is_case_insensitive_dir(str(tmp_path)) == (
                os.name == "nt" or sys.platform == "darwin"
            )

        # Explicit case_insensitive overrides work with both local and cloud output.
        validate_relpaths(["A.txt", "a.txt"], output=tmp_path, case_insensitive=False)
        with pytest.raises(ValueError, match="relpath collision"):
            validate_relpaths(
                ["A.txt", "a.txt"], output="s3://bkt/out", case_insensitive=True
            )

        # APFS Unicode combining-mark collision (e.g. Greek iota dialytika tonos).
        with pytest.raises(ValueError, match="relpath collision"):
            validate_relpaths(
                ["\u0390.txt", "\u0399\u0308\u0301.txt"], case_insensitive=True
            )

        # Windows-specific forbidden chars, trailing dots/spaces, and reserved names.
        with monkeypatch.context() as mp:
            mp.setattr(os, "name", "nt")
            for bad in (
                "log.",
                "log ",
                "CON",
                "CON .txt",
                "dir/NUL  .txt",
                "CONIN$",
                "CONOUT$",
                "COM\u00b9",
                "LPT\u00b2.log",
                "a.txt:ads",
                "a<b.txt",
            ):
                with pytest.raises(ValueError, match="Windows"):
                    FileClient.validate_file_path(bad)

        # Existing local obstructions (file-at-parent, dir-at-leaf, dangling parent
        # symlink, symlink-to-dir leaf, non-dir output root) fail in preflight.
        obs_out = tmp_path / "obs"
        obs_out.mkdir()
        (obs_out / "README.md").write_bytes(b"file")
        (obs_out / "existing_dir").mkdir()
        with pytest.raises(ValueError, match="non-directory at parent"):
            validate_relpaths(["README.md/item.txt"], output=obs_out)
        with pytest.raises(ValueError, match="existing directory at destination"):
            validate_relpaths(["existing_dir"], output=obs_out)
        with pytest.raises(ValueError, match="non-directory at output"):
            validate_relpaths(["a.txt"], output=obs_out / "README.md")
        if os.name != "nt":
            (obs_out / "dangling").symlink_to(obs_out / "missing_inside")
            with pytest.raises(ValueError, match="non-directory at parent"):
                validate_relpaths(["dangling/item.txt"], output=obs_out)
            (obs_out / "dir_link").symlink_to(obs_out / "existing_dir")
            with pytest.raises(ValueError, match="existing directory at destination"):
                validate_relpaths(["dir_link"], output=obs_out)

        # Direct export() wraps unsafe/empty relpath in FileError like other placements.
        src = tmp_path / "src_err"
        _write(src, "ok.txt", b"ok")
        for bad_rel in ("", "../escape.txt"):
            bad_tf = _tf(src, "ok.txt", bad_rel)
            bad_tf._set_stream(test_session.catalog)
            with pytest.raises(FileError):
                bad_tf.export(tmp_path / "out_err")

    def test_atomic_write_permission_error_and_cleanup(self, monkeypatch, tmp_path):
        from io import BytesIO

        from datachain.lib.file_export import _atomic_write_local

        # POSIX PermissionError on replace re-raises and cleans up sibling temp file.
        out = tmp_path / "atomic"
        out.mkdir()
        dst = out / "target.txt"
        with (
            patch("os.replace", side_effect=PermissionError("denied")),
            pytest.raises(PermissionError, match="denied"),
        ):
            _atomic_write_local(BytesIO(b"data"), str(dst))
        assert list(out.iterdir()) == []

        # Simulated Windows PermissionError retries after chmod(S_IWRITE) for
        # regular files, restores mode on persistent failure, and refuses symlinks.
        dst.write_bytes(b"old")
        real_replace = os.replace
        calls = {"n": 0}

        def fail_once(src_p: str, dst_p: str) -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError("readonly")
            real_replace(src_p, dst_p)

        with monkeypatch.context() as mp:
            mp.setattr(os, "name", "nt")
            chmod_calls: list[tuple[str, int]] = []
            mp.setattr(os, "chmod", lambda p, m: chmod_calls.append((str(p), m)))
            mp.setattr(os, "replace", fail_once)
            _atomic_write_local(BytesIO(b"new"), str(dst))
        assert dst.read_bytes() == b"new"
        assert chmod_calls == [(str(dst), stat.S_IWRITE)]

        def always_denied(_s: str, _d: str) -> None:
            raise PermissionError("locked")

        orig_mode = stat.S_IMODE(os.lstat(dst).st_mode)
        with monkeypatch.context() as mp:
            mp.setattr(os, "name", "nt")
            restore_calls: list[tuple[str, int]] = []
            mp.setattr(os, "chmod", lambda p, m: restore_calls.append((str(p), m)))
            mp.setattr(os, "replace", always_denied)
            with pytest.raises(PermissionError, match="locked"):
                _atomic_write_local(BytesIO(b"retry"), str(dst))
        assert restore_calls == [(str(dst), stat.S_IWRITE), (str(dst), orig_mode)]

        with monkeypatch.context() as mp:
            mp.setattr(os, "name", "nt")
            mp.setattr(os.path, "islink", lambda _p: True)
            mp.setattr(os, "replace", always_denied)
            chmod_called = False

            def fail_chmod(*_a, **_kw):
                nonlocal chmod_called
                chmod_called = True

            mp.setattr(os, "chmod", fail_chmod)
            with pytest.raises(PermissionError, match="locked"):
                _atomic_write_local(BytesIO(b"nope"), str(dst))
        assert not chmod_called
        assert [p.name for p in out.iterdir()] == ["target.txt"]

        # Windows PermissionError on an absent target preserves PermissionError.
        missing_dst = out / "absent.txt"
        with monkeypatch.context() as mp:
            mp.setattr(os, "name", "nt")
            mp.setattr(os, "replace", always_denied)
            with pytest.raises(PermissionError, match="locked"):
                _atomic_write_local(BytesIO(b"nope"), str(missing_dst))

    def test_write_local_plain_and_atomic_write_guards(self, tmp_path):
        from io import BytesIO

        from datachain.lib.file_export import _atomic_write_local, _write_local_plain

        out = tmp_path / "plain"
        out.mkdir()
        dst = out / "target.txt"
        dst.write_bytes(b"before")
        hardlink = out / "hardlink.txt"
        os.link(dst, hardlink)
        orig_ino = dst.stat().st_ino
        with patch(
            "datachain.lib.file_export._open_sibling_temp",
            side_effect=PermissionError(errno.EACCES, "ro dir"),
        ):
            _write_local_plain(BytesIO(b"inplace-ro"), str(dst))
        assert dst.read_bytes() == b"inplace-ro"
        assert hardlink.read_bytes() == b"inplace-ro"
        assert dst.stat().st_ino == orig_ino

        if os.name != "nt":
            sub_dir = out / "sub_dir"
            sub_dir.mkdir()
            dir_link = out / "dir_link"
            dir_link.symlink_to(sub_dir)
            with pytest.raises(IsADirectoryError):
                _write_local_plain(BytesIO(b"x"), str(dir_link))
            with pytest.raises(IsADirectoryError):
                _atomic_write_local(BytesIO(b"x"), str(dir_link))

            null_link = out / "null_link"
            null_link.symlink_to("/dev/null")
            _write_local_plain(BytesIO(b"streamed"), str(null_link))
            assert null_link.is_symlink()
            with pytest.raises(OSError, match="special file"):
                _atomic_write_local(BytesIO(b"x"), str(null_link))

    @pytest.mark.skipif(os.name == "nt", reason="POSIX permissions / devices test")
    def test_file_save_preserves_mode_live_umask_masks_suid_and_handles_devnull(
        self, test_session, tmp_path
    ):
        from io import BytesIO

        from datachain.lib.file_export import _atomic_write_local

        src = tmp_path / "src"
        _write(src, "a.txt", b"fresh")
        f = File.at(src / "a.txt", session=test_session)

        # File.save preserves existing 0o600 and 0o755 permissions on overwrite.
        priv = tmp_path / "priv.txt"
        priv.write_bytes(b"secret")
        os.chmod(priv, 0o600)
        f.save(str(priv))
        assert stat.S_IMODE(priv.stat().st_mode) == 0o600

        exe = _write(tmp_path, "exe.sh", b"old", mode=0o755)
        f.save(str(exe))
        assert stat.S_IMODE(exe.stat().st_mode) == 0o755

        # Live umask is honored for newly created files.
        old_umask = os.umask(0o077)
        try:
            new_file = tmp_path / "umask_new.txt"
            f.save(str(new_file))
            assert stat.S_IMODE(new_file.stat().st_mode) == 0o600
        finally:
            os.umask(old_umask)

        # Special set-ID bits on an existing regular file are masked to 0o777.
        suid_target = tmp_path / "suid.bin"
        suid_target.write_bytes(b"old")
        real_lstat = os.lstat
        fake_st = os.stat_result((stat.S_IFREG | 0o4755, 0, 0, 1, 0, 0, 3, 0, 0, 0))
        fchmod_modes: list[int] = []
        real_fchmod = os.fchmod

        def capture_fchmod(fd: int, mode: int) -> None:
            fchmod_modes.append(mode)
            real_fchmod(fd, mode)

        with (
            patch(
                "os.lstat",
                side_effect=lambda p: (
                    fake_st if str(p) == str(suid_target) else real_lstat(p)
                ),
            ),
            patch("os.fchmod", side_effect=capture_fchmod),
        ):
            _atomic_write_local(BytesIO(b"new"), str(suid_target))
        assert fchmod_modes == [0o755]

        # Non-regular device destination (/dev/null) streams in place for File.save,
        # but TreeFile with mode/digest refuses to replace special files.
        f.save("/dev/null")
        with pytest.raises(OSError, match="special file"):
            _atomic_write_local(BytesIO(b"x"), "/dev/null", target_mode=0o644)

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks test")
    def test_symlink_cache_self_cycle_and_duplicate_concurrency(
        self, test_session, tmp_path
    ):
        src = tmp_path / "src"
        real = _write(src, "real.txt", b"v1")
        link = src / "link.txt"
        link.symlink_to(real)

        # Cached symlink source exported onto itself (copy) stays a symlink.
        tf_cached = File.at(link, session=test_session).as_tree_file(
            "link.txt", digest=_sha256(b"v1")
        )
        tf_cached.export(src, use_cache=True, link_type="copy")
        assert link.is_symlink()

        # If underlying symlink target changed after caching, self-symlink export
        # rejects digest mismatch instead of certifying stale cache bytes.
        real.write_bytes(b"mutated")
        with pytest.raises(FileError, match="Digest mismatch"):
            tf_cached.export(src, use_cache=True, link_type="symlink")

        # Symlink chain python3 -> python -> exe exported onto python does not cycle.
        exe = _write(src, "exe", b"bin")
        py = src / "python"
        py.symlink_to(exe)
        py3 = src / "python3"
        py3.symlink_to(py)
        tf_chain = _tf(src, "python3", "python")
        tf_chain._set_stream(test_session.catalog)
        tf_chain.export(src, use_cache=False, link_type="symlink")
        assert py.read_bytes() == b"bin"
        assert py3.read_bytes() == b"bin"

        # Concurrent duplicate identical rows with link_type="symlink" never race.
        tf_dup = _tf(src, "exe", "bin/exe", digest=_sha256(b"bin"))
        out_conc = tmp_path / "out_conc"
        dc.read_values(file=[tf_dup] * 20, session=test_session).settings(
            cache=False
        ).to_storage(out_conc, link_type="symlink", num_threads=5)
        assert (out_conc / "bin/exe").is_symlink()
        assert (out_conc / "bin/exe").read_bytes() == b"bin"

    def test_preflight_unions_identical_duplicates_conflicting_modes_and_inplace_swap(
        self, test_session, tmp_path
    ):
        src_a = tmp_path / "a"
        src_b = tmp_path / "b"
        _write(src_a, "p.txt", b"one")
        _write(src_b, "p.txt", b"two")
        _write(src_a, "other.txt", b"three")

        # Identical duplicate TreeFile rows and identical base File rows in a union
        # are allowed.
        tf_dup = _tf(src_a, "p.txt", "sub/p.txt", mode=0o755, digest=_sha256(b"one"))
        out_dup = tmp_path / "out_dup"
        dc.read_values(file=[tf_dup, tf_dup], session=test_session).to_storage(out_dup)
        assert (out_dup / "sub/p.txt").read_bytes() == b"one"

        f_dup = File(source=src_a.as_uri(), path="p.txt")
        out_union_dup = tmp_path / "out_union_dup"
        dc.read_values(
            file=[f_dup, f_dup],
            output={"file": File | TreeFile},
            session=test_session,
        ).to_storage(out_union_dup)
        assert (out_union_dup / "p.txt").read_bytes() == b"one"

        # Conflicting modes on identical source/destination are rejected.
        with pytest.raises(ValueError, match="same destination path"):
            dc.read_values(
                file=[
                    _tf(src_a, "p.txt", "p.txt", mode=0o600),
                    _tf(src_a, "p.txt", "p.txt", mode=0o755),
                ],
                session=test_session,
            ).to_storage(tmp_path / "out_mode_conflict", placement="filepath")

        # Empty etag is rejected for placement="etag" on TreeFile.
        with pytest.raises(ValueError, match="non-empty file etag"):
            dc.read_values(
                file=[_tf(src_a, "p.txt", "p.txt", etag="")],
                session=test_session,
            ).to_storage(tmp_path / "out_etag_empty", placement="etag")

        # File | TreeFile union enforces fullpath/filepath/filename/deleted preflight.
        with pytest.raises(ValueError, match="same destination path"):
            dc.read_values(
                file=[
                    File(source=src_a.as_uri(), path="p.txt", etag="e1"),
                    _tf(src_b, "p.txt", "x.txt", etag="e2"),
                ],
                output={"file": File | TreeFile},
                session=test_session,
            ).to_storage(tmp_path / "out_union_fp", placement="fullpath")

        out_union_fn = tmp_path / "out_union_fn"
        dc.read_values(
            file=[
                File(source=src_a.as_uri(), path="p.txt"),
                _tf(src_a, "other.txt", "renamed.txt"),
            ],
            output={"file": File | TreeFile},
            session=test_session,
        ).to_storage(out_union_fn, placement="filename")
        assert (out_union_fn / "p.txt").read_bytes() == b"one"
        assert (out_union_fn / "other.txt").read_bytes() == b"three"

        with pytest.raises(ValueError, match="same name"):
            dc.read_values(
                file=[
                    File(source=src_a.as_uri(), path="p.txt"),
                    _tf(src_b, "p.txt", "renamed.txt"),
                ],
                output={"file": File | TreeFile},
                session=test_session,
            ).to_storage(tmp_path / "out_union_fn_dup", placement="filename")

        # In-place cross-overwrite (a -> b, b -> a) is rejected before writing.
        swap_dir = tmp_path / "swap"
        _write(swap_dir, "a.txt", b"A")
        _write(swap_dir, "b.txt", b"B")
        with pytest.raises(ValueError, match="overwrite unread source"):
            dc.read_values(
                file=[
                    _tf(swap_dir, "a.txt", "b.txt"),
                    _tf(swap_dir, "b.txt", "a.txt"),
                ],
                session=test_session,
            ).to_storage(swap_dir)
        assert (swap_dir / "a.txt").read_bytes() == b"A"
        assert (swap_dir / "b.txt").read_bytes() == b"B"

        # Cloud in-place cross-overwrite (including uppercase scheme) is rejected.
        for cloud_out in ("s3://bkt/dir", "S3://bkt/dir"):
            with pytest.raises(ValueError, match="overwrite unread source"):
                dc.read_values(
                    file=[
                        TreeFile(source="s3://bkt", path="dir/a.txt", relpath="b.txt"),
                        TreeFile(source="s3://bkt", path="dir/b.txt", relpath="a.txt"),
                    ],
                    session=test_session,
                ).to_storage(cloud_out)

        # Symlink-source cross-overwrite (a -> b, [c -> a, a -> x]) is rejected.
        if os.name != "nt":
            sym_dir = tmp_path / "sym_swap"
            b_file = _write(sym_dir, "b.txt", b"ORIG_B")
            _write(sym_dir, "c.txt", b"EVIL_C")
            (sym_dir / "a.txt").symlink_to(b_file)
            with pytest.raises(ValueError, match="overwrite unread source"):
                dc.read_values(
                    file=[
                        _tf(sym_dir, "c.txt", "a.txt"),
                        _tf(sym_dir, "a.txt", "x.txt"),
                    ],
                    session=test_session,
                ).to_storage(sym_dir)
            assert (sym_dir / "a.txt").is_symlink()

            # Explicit filepath catches local symlink-aliased parent collisions.
            alias_out = tmp_path / "alias_out"
            (alias_out / "real").mkdir(parents=True)
            (alias_out / "alias").symlink_to(alias_out / "real")
            _write(src_a, "real/x.txt", b"1")
            _write(src_a, "alias/x.txt", b"2")
            with pytest.raises(ValueError, match="same destination path"):
                dc.read_values(
                    file=[
                        _tf(src_a, "real/x.txt", "r.txt"),
                        _tf(src_a, "alias/x.txt", "a.txt"),
                    ],
                    session=test_session,
                ).to_storage(alias_out, placement="filepath")

        # Virtual file distinct locations collide; overwriting backing archive fails.
        import tarfile

        self._assert_virtual_etag_and_cloud_preflight(
            test_session, tmp_path, src_a, src_b, tarfile
        )

    def _assert_virtual_etag_and_cloud_preflight(
        self, test_session, tmp_path, src_a, src_b, tarfile
    ):

        tar_dir = tmp_path / "tar_dir"
        tar_dir.mkdir()
        tar_path = tar_dir / "archive.tar"
        with tarfile.open(tar_path, "w") as tf_ar:
            for payload in (b"FIRST", b"SECOND"):
                info = tarfile.TarInfo("member.txt")
                info.size = len(payload)
                from io import BytesIO

                tf_ar.addfile(info, BytesIO(payload))
        archive_file = File.at(tar_path, session=test_session).resolve()
        from datachain.lib.tar import process_tar

        m1, m2 = list(process_tar(archive_file))
        with pytest.raises(ValueError, match="relpath collision"):
            dc.read_values(
                file=[
                    m1.as_tree_file("out.txt"),
                    m2.as_tree_file("out.txt"),
                ],
                session=test_session,
            ).to_storage(tmp_path / "tar_coll")

        _write(tar_dir, "other.txt", b"NOT_A_TAR")
        with pytest.raises(ValueError, match="overwrite unread source"):
            dc.read_values(
                file=[
                    _tf(tar_dir, "other.txt", "archive.tar"),
                    m1.as_tree_file("extracted/m.txt"),
                ],
                session=test_session,
            ).to_storage(tar_dir)
        assert tar_path.read_bytes()[:5] != b"NOT_A"

        # placement="etag" rejects distinct local files sharing an mtime-based etag
        # without a matching verified digest, and direct TreeFile.export rejects empty.
        for p in (src_a / "p.txt", src_b / "p.txt"):
            os.utime(p, (1_700_000_000, 1_700_000_000))
        etag_a = File.at(src_a / "p.txt", session=test_session).resolve()
        etag_b = File.at(src_b / "p.txt", session=test_session).resolve()
        assert etag_a.etag == etag_b.etag and etag_a.etag
        out_same_etag = tmp_path / "out_same_etag"
        with pytest.raises(ValueError, match="same destination path"):
            dc.read_values(
                file=[
                    etag_a.as_tree_file("a.txt", mode=0o644),
                    etag_b.as_tree_file("b.txt", mode=0o644),
                ],
                session=test_session,
            ).to_storage(out_same_etag, placement="etag")
        assert not out_same_etag.exists()

        tf_no_etag = _tf(src_a, "p.txt", "a.txt", etag="")
        tf_no_etag._set_stream(test_session.catalog)
        with pytest.raises(ValueError, match="non-empty file etag"):
            tf_no_etag.export(tmp_path / "out_no_etag", placement="etag")

        # Cloud File | TreeFile with placement=None allows valid S3 keys (//, prefix)
        # and immutable version-pinned S3 swaps pass preflight.
        from datachain.lib.dc.to_storage import _preflight_to_storage

        cloud_union = dc.read_values(
            file=[
                File(source="s3://mybkt", path="dir//a.txt"),
                File(source="s3://mybkt", path="logs"),
                File(source="s3://mybkt", path="logs/2024.txt"),
                TreeFile(source="s3://mybkt", path="t.txt", relpath="tree/t.txt"),
            ],
            output={"file": File | TreeFile},
            session=test_session,
        ).persist()
        _preflight_to_storage(cloud_union, "file", "s3://dst/out", placement=None)

        pinned_swap = dc.read_values(
            file=[
                TreeFile(
                    source="s3://bkt", path="dir/a.txt", version="v1", relpath="b.txt"
                ),
                TreeFile(
                    source="s3://bkt", path="dir/b.txt", version="v2", relpath="a.txt"
                ),
            ],
            session=test_session,
        ).persist()
        _preflight_to_storage(pinned_swap, "file", "s3://bkt/dir", placement=None)

        # GCS assigns generations even on unversioned buckets, so pinned GCS swaps
        # must still be rejected by preflight.
        gcs_swap = dc.read_values(
            file=[
                TreeFile(
                    source="gs://bkt",
                    path="dir/a.txt",
                    version="1718000000000001",
                    relpath="b.txt",
                ),
                TreeFile(
                    source="gs://bkt",
                    path="dir/b.txt",
                    version="1718000000000002",
                    relpath="a.txt",
                ),
            ],
            session=test_session,
        ).persist()
        with pytest.raises(ValueError, match="overwrite unread source"):
            _preflight_to_storage(gcs_swap, "file", "gs://bkt/dir", placement=None)

    def test_round3_preflight_and_export_guards(
        self, test_session, tmp_path, monkeypatch
    ):
        from datachain.lib.dc.to_storage import _preflight_to_storage

        # 1. Mixed File | TreeFile local export catches file-vs-dir conflicts.
        src = tmp_path / "src"
        _write(src, "parent", b"p")
        _write(src, "child", b"c")
        mixed_conflict = dc.read_values(
            file=[
                File(source=src.as_uri(), path="parent"),
                TreeFile(source=src.as_uri(), path="child", relpath="parent/child"),
            ],
            output={"file": File | TreeFile},
            session=test_session,
        ).persist()
        with pytest.raises(ValueError, match="file-vs-directory"):
            _preflight_to_storage(
                mixed_conflict, "file", str(tmp_path / "out_mixed"), placement=None
            )

        # 2. Direct cloud virtual backing overwrite, uppercase cloud output scheme,
        # and Windows backslashes in cloud paths (using a local mock client).
        created_dirs: list[str] = []
        uploaded_dsts: list[str] = []

        class _FakeFS:
            def makedirs(self, path: str, exist_ok: bool = False) -> None:
                created_dirs.append(path)

            def open(self, path: str, mode: str = "wb", **_kwargs):
                uploaded_dsts.append(path)
                from io import BytesIO

                buf = BytesIO()
                buf.close = lambda: None  # type: ignore[method-assign]
                return buf

        class _FakeClient:
            PREFIX = "s3://"
            fs = _FakeFS()

            @classmethod
            def is_root_container(cls, _path: str) -> bool:
                return False

            def upload(self, _src, path: str, **_kwargs) -> File:
                uploaded_dsts.append(path)
                return File(source="s3://MyBkt", path=path)

        fake_client = _FakeClient()
        real_get_client = test_session.catalog.get_client

        def routed_get_client(uri: str, **kwargs):
            if uri.lower().startswith("s3://"):
                return fake_client
            return real_get_client(uri, **kwargs)

        virt_cloud = TreeFile(
            source="s3://bkt",
            path="archive.tar/member.txt",
            location=[
                {
                    "vtype": "tar",
                    "parent": {"source": "s3://bkt", "path": "archive.tar"},
                }
            ],
            relpath="archive.tar",
        )
        virt_cloud._set_stream(test_session.catalog)

        tf_cloud = TreeFile(source=src.as_uri(), path="parent", relpath="sub/file.txt")
        tf_cloud._set_stream(test_session.catalog)
        with (
            patch.object(
                test_session.catalog, "get_client", side_effect=routed_get_client
            ),
            monkeypatch.context() as mp,
        ):
            with pytest.raises(FileError, match="backing file"):
                virt_cloud.export("s3://bkt")
            with pytest.raises(FileError, match="backing file"):
                virt_cloud.save("s3://bkt/archive.tar")
            assert uploaded_dsts == []

            tf_cloud.export("S3://MyBkt/Out")
            assert created_dirs[-1] == "s3://MyBkt/Out/sub"
            assert uploaded_dsts[-1] == "Out/sub/file.txt"

            # Simulated Windows cloud export: literal '\' (including leading '\')
            # is preserved in File keys, while TreeFile.relpath normalizes to '/'.
            parent_file = src / "parent"
            f_win = File(source="s3://src", path=r"\dir\leaf.txt")
            f_win._set_stream(test_session.catalog)
            tf_win = TreeFile(
                source=src.as_uri(), path="parent", relpath=r"dir\leaf.txt"
            )
            tf_win._set_stream(test_session.catalog)
            mp.setattr(os, "name", "nt")
            with patch.object(
                File, "open", side_effect=lambda *_a, **_kw: parent_file.open("rb")
            ):
                f_win.export("s3://MyBkt/WinOut", placement="filepath")
                assert uploaded_dsts[-1] == r"WinOut/\dir\leaf.txt"
                tf_win.export("s3://MyBkt/WinOut")
                assert uploaded_dsts[-1] == "WinOut/dir/leaf.txt"

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks test")
    def test_round3_symlink_preflight_and_cached_self_export(
        self, test_session, tmp_path, monkeypatch
    ):
        from datachain.lib.dc.to_storage import _preflight_to_storage

        # 1. Multi-hop file symlink and ancestor directory symlink are tracked.
        base = tmp_path / "sym"
        _write(base, "real.txt", b"real")
        _write(base, "evil.txt", b"evil")
        link1 = base / "link1.txt"
        link1.symlink_to(base / "real.txt")
        link2 = base / "link2.txt"
        link2.symlink_to(link1)

        hop_chain = dc.read_values(
            file=[
                TreeFile(source=base.as_uri(), path="evil.txt", relpath="link1.txt"),
                TreeFile(source=base.as_uri(), path="link2.txt", relpath="out2.txt"),
            ],
            session=test_session,
        ).persist()
        with pytest.raises(ValueError, match="overwrite unread source"):
            _preflight_to_storage(hop_chain, "file", str(base), placement="relpath")

        real_sub = base / "real_sub"
        _write(real_sub, "a.txt", b"sub")
        dir_link = base / "dir_link"
        dir_link.symlink_to(real_sub)
        other_src = tmp_path / "other_src"
        _write(other_src, "dir_link", b"evil")
        dir_hop_chain = dc.read_values(
            file=[
                TreeFile(source=other_src.as_uri(), path="dir_link", relpath="ignored"),
                TreeFile(
                    source=base.as_uri(), path="dir_link/a.txt", relpath="other.txt"
                ),
            ],
            session=test_session,
        ).persist()
        with pytest.raises(ValueError, match="overwrite unread source"):
            _preflight_to_storage(
                dir_hop_chain, "file", str(base), placement="filepath"
            )

        # 2. Direct TreeFile.export refuses existing symlink-to-directory leaf.
        out_dir = tmp_path / "out_dir"
        out_dir.mkdir()
        (out_dir / "target").symlink_to(real_sub)
        tf_dir = _tf(base, "real.txt", "target")
        tf_dir._set_stream(test_session.catalog)
        with pytest.raises(FileError):
            tf_dir.export(out_dir)
        assert (out_dir / "target").is_symlink()

        # 3. Cached self-symlink export/save raises FileError if target bytes diverged.
        mut_src = tmp_path / "mut"
        real_f = _write(mut_src, "real.txt", b"cached-v1")
        sym_f = mut_src / "sym.txt"
        sym_f.symlink_to(real_f)
        f_cached = File.at(sym_f, session=test_session)
        f_cached.ensure_cached()
        tf_cached = f_cached.as_tree_file("sym.txt")
        real_f.write_bytes(b"changed-on-disk")

        with pytest.raises(FileError, match="different cached bytes"):
            f_cached.save(str(sym_f))
        with pytest.raises(FileError, match="different cached bytes"):
            tf_cached.export(mut_src, use_cache=True, link_type="copy")
        with pytest.raises(FileError, match="different cached bytes"):
            tf_cached.export(mut_src, use_cache=True, link_type="symlink")
        assert sym_f.is_symlink()

        # 4. Cwd-relative File/TreeFile with empty source="" is treated as local.
        cwd_dir = tmp_path / "cwd_test"
        real_cwd = _write(cwd_dir, "real.txt", b"cwd-data")
        sym_cwd = cwd_dir / "link.txt"
        sym_cwd.symlink_to(real_cwd)
        monkeypatch.chdir(cwd_dir)
        tf_cwd = TreeFile(source="", path="link.txt", relpath="link.txt")
        tf_cwd._set_stream(test_session.catalog)
        tf_cwd.export(".", use_cache=False, link_type="copy")
        assert sym_cwd.is_symlink()

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks/hardlinks test")
    def test_round4_posix_symlink_and_hardlink_guards(self, test_session, tmp_path):
        from datachain.lib.dc.to_storage import _preflight_to_storage

        base = tmp_path / "r4_sym"
        _write(base, "real.txt", b"real")
        real_sub = base / "real_sub"
        _write(real_sub, "a.txt", b"sub")

        # 1. Non-relpath symlink export refuses existing symlink-to-directory leaf.
        sym_dir_out = tmp_path / "sym_dir_out"
        sym_dir_out.mkdir()
        (sym_dir_out / "real.txt").symlink_to(real_sub)
        f_for_sym = File.at(base / "real.txt", session=test_session)
        with pytest.raises(IsADirectoryError):
            f_for_sym.export(
                sym_dir_out, placement="filename", use_cache=False, link_type="symlink"
            )
        assert (sym_dir_out / "real.txt").is_symlink()

        # 2. Chained ancestor directory symlinks (first -> second -> real_sub).
        second = base / "second"
        second.symlink_to(real_sub)
        first = base / "first"
        first.symlink_to(second)
        evil_second = tmp_path / "evil_second"
        _write(evil_second, "second", b"evil")
        chained_dir = dc.read_values(
            file=[
                TreeFile(source=evil_second.as_uri(), path="second", relpath="ignored"),
                TreeFile(source=base.as_uri(), path="first/a.txt", relpath="out.txt"),
            ],
            session=test_session,
        ).persist()
        with pytest.raises(ValueError, match="overwrite unread source"):
            _preflight_to_storage(chained_dir, "file", str(base), placement="filepath")

        # 3. Hard-linked unread source protected from plain File in-place overwrite.
        hl_src = tmp_path / "hl_src"
        hl_out = tmp_path / "hl_out"
        hl_out.mkdir()
        _write(hl_src, "replacement.txt", b"new")
        orig_hl = _write(hl_src, "secret.txt", b"secret")
        os.link(orig_hl, hl_out / "replacement.txt")
        hl_chain = dc.read_values(
            file=[
                File(source=hl_src.as_uri(), path="replacement.txt"),
                TreeFile(
                    source=hl_src.as_uri(), path="secret.txt", relpath="exported.txt"
                ),
            ],
            output={"file": File | TreeFile},
            session=test_session,
        ).persist()
        with pytest.raises(ValueError, match="overwrite unread source"):
            _preflight_to_storage(hl_chain, "file", str(hl_out), placement=None)

    def test_round4_cloud_and_etag_preflight_guards(self, test_session, tmp_path):
        from datachain.lib.dc.to_storage import _preflight_to_storage

        # 1. Pinned S3 virtual backing overwrite rejected upfront in preflight.
        pinned_virt = dc.read_values(
            file=[
                TreeFile(
                    source="s3://bkt",
                    path="archive.tar/m.txt",
                    location=[
                        {
                            "vtype": "tar",
                            "parent": {
                                "source": "s3://bkt",
                                "path": "archive.tar",
                                "version": "v1",
                            },
                        }
                    ],
                    relpath="archive.tar",
                )
            ],
            session=test_session,
        ).persist()
        with pytest.raises(ValueError, match="overwrite unread source"):
            _preflight_to_storage(pinned_virt, "file", "s3://bkt", placement=None)

        # 2. Cloud self-write alongside a second reader of the same key rejected.
        gcs_self_and_sibling = dc.read_values(
            file=[
                TreeFile(
                    source="gs://bkt",
                    path="dir/a.txt",
                    version="1718000000000001",
                    relpath="a.txt",
                ),
                TreeFile(
                    source="gs://bkt",
                    path="dir/a.txt",
                    version="1718000000000001",
                    relpath="b.txt",
                ),
            ],
            session=test_session,
        ).persist()
        with pytest.raises(ValueError, match="overwrite unread source"):
            _preflight_to_storage(
                gcs_self_and_sibling, "file", "gs://bkt/dir", placement=None
            )

        # 3. Uppercase cloud source scheme S3://bkt still triggers swap detection.
        upper_swap = dc.read_values(
            file=[
                TreeFile(source="S3://bkt", path="x.txt", relpath="y.txt"),
                TreeFile(source="S3://bkt", path="y.txt", relpath="x.txt"),
            ],
            session=test_session,
        ).persist()
        with pytest.raises(ValueError, match="overwrite unread source"):
            _preflight_to_storage(upper_swap, "file", "s3://bkt", placement=None)

        # 4. Case-insensitive distinct ETags ("Abc" vs "abc") rejected in preflight.
        ci_out = tmp_path / "ci_etag"
        ci_out.mkdir()
        etag_ci = dc.read_values(
            file=[
                TreeFile(source="s3://bkt", path="a.bin", etag="Abc", relpath="a.bin"),
                TreeFile(source="s3://bkt", path="b.bin", etag="abc", relpath="b.bin"),
            ],
            session=test_session,
        ).persist()
        with (
            patch(
                "datachain.lib.dc.to_storage._is_case_insensitive_dir",
                return_value=True,
            ),
            pytest.raises(ValueError, match="same destination path"),
        ):
            _preflight_to_storage(etag_ci, "file", str(ci_out), placement="etag")

    def test_preflight_deleted_plain_file_anon_etag_conflict_and_empty_segments(
        self, test_session, tmp_path
    ):
        from datachain.lib.dc.to_storage import (
            _check_to_storage_collisions,
            _preflight_to_storage,
            _resolve_file_db_col,
        )
        from datachain.lib.signal_schema import SignalResolvingError

        # 1. Plain File chain with is_deleted=True fails SQL preflight before writes.
        src = tmp_path / "src"
        _write(src, "ok.txt", b"ok")
        out_del = tmp_path / "out_del"
        with pytest.raises(FileError, match="object was deleted"):
            dc.read_values(
                file=[
                    File(source=src.as_uri(), path="ok.txt"),
                    File(source=src.as_uri(), path="gone.txt", is_deleted=True),
                ],
                session=test_session,
            ).to_storage(out_del)
        assert not out_del.exists()

        # 2. anon=True is merged into client_config passed to FileExporter.
        out_anon = tmp_path / "out_anon"
        captured_cfg: list[dict | None] = []
        from datachain.lib.file_export import FileExporter

        orig_init = FileExporter.__init__

        def spy_init(self_exp, *args, **kwargs):
            captured_cfg.append(kwargs.get("client_config"))
            orig_init(self_exp, *args, **kwargs)

        with patch.object(FileExporter, "__init__", spy_init):
            dc.read_values(
                file=[File(source=src.as_uri(), path="ok.txt")],
                session=test_session,
            ).to_storage(out_anon, anon=True)
        assert captured_cfg == [{"anon": True}]
        assert (out_anon / "ok.txt").read_bytes() == b"ok"

        # 3. Duplicate etag placement with conflicting mode/digest is rejected.
        etag_conflict = dc.read_values(
            file=[
                TreeFile(
                    source=src.as_uri(),
                    path="ok.txt",
                    etag="same-etag",
                    relpath="a.txt",
                    mode=0o644,
                ),
                TreeFile(
                    source=src.as_uri(),
                    path="ok.txt",
                    etag="same-etag",
                    relpath="b.txt",
                    mode=0o755,
                ),
            ],
            session=test_session,
        ).persist()
        with pytest.raises(ValueError, match="same destination path"):
            _preflight_to_storage(
                etag_conflict, "file", str(tmp_path / "out_ec"), placement="etag"
            )

        # 4. Mixed File | TreeFile skips '//' segments on local non-relpath export.
        out_skip = tmp_path / "out_skip"
        dc.read_values(
            file=[
                File(source="s3://bkt", path="dir//skip.txt"),
                TreeFile(source=src.as_uri(), path="ok.txt", relpath="ok.txt"),
            ],
            output={"file": File | TreeFile},
            session=test_session,
        ).to_storage(out_skip, placement="filepath")
        assert (out_skip / "ok.txt").read_bytes() == b"ok"

        # 5. Invalid sub-field / missing columns are safe no-ops in preflight helpers.
        plain_chain = dc.read_values(val=[1], session=test_session).persist()
        with patch.object(
            plain_chain.signals_schema,
            "to_db_col",
            side_effect=SignalResolvingError("val.path", "not a model"),
        ):
            assert (
                _resolve_file_db_col(plain_chain.signals_schema, "val", "path") is None
            )
        _check_to_storage_collisions(
            None,
            None,
            plain_chain.signals_schema,
            "missing",
            str(tmp_path),
            "filename",
            None,
            None,
        )

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks test")
    def test_dangling_cyclic_symlinks_retry_and_cached_self_export_match(
        self, test_session, tmp_path
    ):
        from datachain.lib.dc.to_storage import _collect_local_source_keys
        from datachain.lib.file_export import (
            _replace_symlink_atomic,
            _symlink_depends_on,
        )

        src = tmp_path / "src"
        real = _write(src, "real.txt", b"payload")
        f = File.at(real, session=test_session)
        tf = f.as_tree_file("dangling.txt", digest=_sha256(b"payload"))

        # 1. Dangling symlink targets are safely replaced by both save() and export().
        out = tmp_path / "out"
        out.mkdir()
        broken_save = out / "broken_save.txt"
        broken_save.symlink_to(out / "does_not_exist")
        f.save(str(broken_save))
        assert not broken_save.is_symlink()
        assert broken_save.read_bytes() == b"payload"

        broken_export = out / "dangling.txt"
        broken_export.symlink_to(out / "also_missing")
        tf.export(out)
        assert not broken_export.is_symlink()
        assert broken_export.read_bytes() == b"payload"

        # 2. _replace_symlink_atomic cleans up temp link if os.replace fails.
        tmp_dir = tmp_path / "sym_fail"
        tmp_dir.mkdir()
        with (
            patch("os.replace", side_effect=PermissionError("denied")),
            pytest.raises(PermissionError, match="denied"),
        ):
            _replace_symlink_atomic(str(real), str(tmp_dir / "dst"))
        assert list(tmp_dir.iterdir()) == []

        # 3. Cyclic and dangling symlinks terminate in _symlink_depends_on & preflight.
        loop_a = tmp_path / "loop_a"
        loop_b = tmp_path / "loop_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        dangling = tmp_path / "dangling_src"
        dangling.symlink_to(tmp_path / "nowhere")
        assert not _symlink_depends_on(str(loop_a), str(real))
        assert not _symlink_depends_on(str(dangling), str(real))
        assert _collect_local_source_keys(str(loop_a), case_insensitive=False)
        assert _collect_local_source_keys(str(dangling), case_insensitive=False)

        # 4. Concurrent FileExistsError in _symlink_to replaces symlink or rejects dir.
        race_dir = tmp_path / "race"
        race_dir.mkdir()
        existing_link = race_dir / "link.txt"
        existing_link.symlink_to(real)
        real_symlink = os.symlink

        def race_link(s: str, d: str) -> None:
            if d == str(existing_link):
                raise FileExistsError(errno.EEXIST, "exists", d)
            real_symlink(s, d)

        with (
            patch("os.path.islink", side_effect=[False, True]),
            patch("os.symlink", side_effect=race_link),
        ):
            f._symlink_to(str(existing_link))
        assert existing_link.is_symlink()

        sub = race_dir / "sub"
        sub.mkdir()
        with (
            patch("os.path.isdir", side_effect=[False, True]),
            patch("os.symlink", side_effect=FileExistsError(errno.EEXIST, "exists")),
            pytest.raises(IsADirectoryError),
        ):
            f._symlink_to(str(sub))

        # 5. Matching cached self-symlink succeeds on File.save and TreeFile.export.
        sym_ok = src / "sym_ok.txt"
        sym_ok.symlink_to(real)
        f_ok = File.at(sym_ok, session=test_session)
        f_ok.ensure_cached()
        f_ok.save(str(sym_ok))
        assert sym_ok.is_symlink()
        tf_ok = f_ok.as_tree_file("sym_ok.txt", digest=_sha256(b"payload"))
        tf_ok.export(src, use_cache=True, link_type="copy")
        assert sym_ok.is_symlink()

    def test_temp_retry_windows_relpath_and_cloud_virtual_non_backing(
        self, test_session, tmp_path, monkeypatch
    ):
        from datachain.lib.file_export import (
            _open_sibling_temp,
            _replace_staged_local,
        )

        # 1. _open_sibling_temp retries FileExistsError and fails after 100 collisions.
        d = tmp_path / "tmp_retry"
        d.mkdir()
        real_open = os.open
        attempts = {"n": 0}

        def collide_once(path: str, flags: int, mode: int = 0o777) -> int:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise FileExistsError(errno.EEXIST, "exists", path)
            return real_open(path, flags, mode)

        with patch("os.open", side_effect=collide_once):
            fh, tmp_p = _open_sibling_temp(str(d), mode=0o600)
            fh.close()
            os.unlink(tmp_p)
        assert attempts["n"] == 2

        with (
            patch("os.open", side_effect=FileExistsError(errno.EEXIST, "exists")),
            pytest.raises(FileExistsError, match="Could not create temp file"),
        ):
            _open_sibling_temp(str(d), mode=0o600)

        # 2. Simulated Windows _replace_staged_local re-raises on non-regular target,
        # and validate_relpaths normalizes nested parent paths.
        sub_dir = d / "existing_dir"
        sub_dir.mkdir()
        staged = d / "staged.tmp"
        staged.write_bytes(b"x")
        with monkeypatch.context() as mp:
            mp.setattr(os, "name", "nt")
            mp.setattr(
                os,
                "replace",
                lambda _s, _d: (_ for _ in ()).throw(PermissionError("dir")),
            )
            with pytest.raises(PermissionError, match="dir"):
                _replace_staged_local(str(staged), str(sub_dir))
            validate_relpaths(["existing_dir/child.txt"], output=str(d))

        # 3. Cloud virtual File.save() to a non-backing key succeeds.
        src = tmp_path / "src_virt"
        member_data = _write(src, "member.txt", b"member-bytes")
        uploaded: list[str] = []

        class _FakeClient:
            PREFIX = "s3://"

            def upload(self, _src, path: str, **_kwargs) -> File:
                uploaded.append(path)
                return File(source="s3://bkt", path=path)

        virt_f = File(
            source="s3://bkt",
            path="archive.tar/member.txt",
            location=[
                {
                    "vtype": "tar",
                    "parent": {"source": "s3://bkt", "path": "archive.tar"},
                }
            ],
        )
        virt_f._set_stream(test_session.catalog)
        with (
            patch.object(
                test_session.catalog, "get_client", return_value=_FakeClient()
            ),
            patch.object(
                File, "open", side_effect=lambda *_a, **_kw: member_data.open("rb")
            ),
        ):
            virt_f.save("s3://bkt/extracted/member.txt")
        assert uploaded == ["extracted/member.txt"]

    def test_preflight_duplicate_identical_cloud_rows_self_write_rejected(
        self, test_session
    ):
        from datachain.lib.dc.to_storage import _preflight_to_storage

        gcs_tf = TreeFile(
            source="gs://bkt",
            path="dir/a.txt",
            version="1718000000000001",
            relpath="a.txt",
        )
        gcs_dup = dc.read_values(file=[gcs_tf, gcs_tf], session=test_session).persist()
        with pytest.raises(ValueError, match="overwrite unread source"):
            _preflight_to_storage(gcs_dup, "file", "gs://bkt/dir", placement=None)
        # Writing identical duplicate cloud rows to a distinct prefix stays allowed.
        _preflight_to_storage(gcs_dup, "file", "gs://bkt/other", placement=None)

        s3_unpinned = TreeFile(source="s3://bkt", path="dir/a.txt", relpath="a.txt")
        s3_dup = dc.read_values(
            file=[s3_unpinned, s3_unpinned], session=test_session
        ).persist()
        with pytest.raises(ValueError, match="overwrite unread source"):
            _preflight_to_storage(s3_dup, "file", "s3://bkt/dir", placement=None)

        s3_pinned = TreeFile(
            source="s3://bkt", path="dir/a.txt", version="v1", relpath="a.txt"
        )
        s3_pinned_dup = dc.read_values(
            file=[s3_pinned, s3_pinned], session=test_session
        ).persist()
        _preflight_to_storage(s3_pinned_dup, "file", "s3://bkt/dir", placement=None)

    def test_preflight_etag_collision_requires_identical_source_or_verified_digest(
        self, test_session, tmp_path
    ):
        src_a = tmp_path / "src_a"
        src_b = tmp_path / "src_b"
        src_c = tmp_path / "src_c"
        _write(src_a, "p.txt", b"alpha")
        _write(src_b, "p.txt", b"bravo")
        _write(src_c, "p.txt", b"alpha")

        for p in (src_a / "p.txt", src_b / "p.txt", src_c / "p.txt"):
            os.utime(p, (1_700_000_000, 1_700_000_000))

        fa = File.at(src_a / "p.txt", session=test_session).resolve()
        fb = File.at(src_b / "p.txt", session=test_session).resolve()
        fc = File.at(src_c / "p.txt", session=test_session).resolve()
        assert fa.etag == fb.etag == fc.etag and fa.etag

        # Distinct local files with equal mtime-based etag and no digest are rejected.
        out_diff = tmp_path / "out_diff"
        with pytest.raises(ValueError, match="same destination path"):
            dc.read_values(
                file=[fa.as_tree_file("a.txt"), fb.as_tree_file("b.txt")],
                session=test_session,
            ).to_storage(out_diff, placement="etag")
        assert not out_diff.exists()

        # Plain File local exports with equal mtime-based etag are also rejected.
        out_plain_diff = tmp_path / "out_plain_diff"
        with pytest.raises(ValueError, match="same destination path"):
            dc.read_values(file=[fa, fb], session=test_session).to_storage(
                out_plain_diff, placement="etag"
            )
        assert not out_plain_diff.exists()

        # Distinct files with equal etag, mode, and matching verified digest succeed.
        digest = _sha256(b"alpha")
        out_verified = tmp_path / "out_verified"
        dc.read_values(
            file=[
                fa.as_tree_file("a.txt", mode=0o644, digest=digest),
                fc.as_tree_file("c.txt", mode=0o644, digest=digest),
            ],
            session=test_session,
        ).to_storage(out_verified, placement="etag")
        assert (out_verified / f"{fa.etag}.txt").read_bytes() == b"alpha"

        # Same source object repeated with different relpath succeeds under etag.
        out_same_src = tmp_path / "out_same_src"
        dc.read_values(
            file=[
                fa.as_tree_file("a.txt", mode=0o644),
                fa.as_tree_file("alias.txt", mode=0o644),
            ],
            session=test_session,
        ).to_storage(out_same_src, placement="etag")
        assert (out_same_src / f"{fa.etag}.txt").read_bytes() == b"alpha"

        # Distinct cloud objects sharing a content-hash etag deduplicate without digest,
        # while mixing a local and cloud source with the same etag is still rejected.
        from datachain.lib.dc.to_storage import _preflight_to_storage

        cloud_tf_dup = dc.read_values(
            file=[
                TreeFile(source="s3://b", path="x/a.bin", etag="md5hash", relpath="a"),
                TreeFile(source="s3://b", path="y/a.bin", etag="md5hash", relpath="b"),
            ],
            session=test_session,
        ).persist()
        _preflight_to_storage(
            cloud_tf_dup, "file", str(tmp_path / "out_cloud_tf"), placement="etag"
        )

        cloud_plain_dup = dc.read_values(
            file=[
                File(source="s3://b", path="x/a.bin", etag="md5hash"),
                File(source="s3://b", path="y/a.bin", etag="md5hash"),
            ],
            session=test_session,
        ).persist()
        _preflight_to_storage(
            cloud_plain_dup, "file", str(tmp_path / "out_cloud_plain"), placement="etag"
        )

        cloud_same_etag = TreeFile(
            source="s3://b", path="p.txt", etag=fa.etag, relpath="c.txt"
        )
        local_no_digest = fa.as_tree_file("a.txt")
        for pair in (
            [cloud_same_etag, local_no_digest],
            [local_no_digest, cloud_same_etag],
        ):
            mixed = dc.read_values(file=pair, session=test_session).persist()
            with pytest.raises(ValueError, match="same destination path"):
                _preflight_to_storage(
                    mixed, "file", str(tmp_path / "out_mixed_etag"), placement="etag"
                )
