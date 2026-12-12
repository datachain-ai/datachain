import gc
import io
import os
import stat
from datetime import UTC, datetime
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fsspec.implementations.local import LocalFileSystem
from fsspec.spec import AbstractBufferedFile
from pydantic import ConfigDict

import datachain as dc
from datachain import DataModel, File
from datachain.lib.dc.parquet import _estimate_value_bytes
from datachain.lib.model_store import ModelStore


class _Item(DataModel):
    a: str
    b: int


class _Alt(DataModel):
    label: str


class _ExtraModel(DataModel):
    model_config = ConfigDict(extra="allow")
    a: int


class _DictOrStrModel(DataModel):
    v: dict | str


class _EmptyModel(DataModel):
    pass


def test_to_parquet_null_first_chunks_and_types(tmp_path, test_session):
    ts = datetime(2025, 1, 2, 3, 4, 5, tzinfo=UTC)
    chain = dc.read_values(
        id=[1, 2],
        i=[None, 42],
        f=[None, 1.5],
        s=[None, "hello"],
        b=[None, True],
        raw=[None, b"\x00\x01"],
        dt=[None, ts],
        nums=[None, [1, 2]],
        mat=[None, [[1.0, 2.5]]],
        opt=[None, _Item(a="x", b=7)],
        uni=[_Item(a="u", b=1), _Alt(label="alt")],
        output={
            "id": int,
            "i": int | None,
            "f": float | None,
            "s": str | None,
            "b": bool | None,
            "raw": bytes | None,
            "dt": datetime | None,
            "nums": list[int] | None,
            "mat": list[list[float]] | None,
            "opt": _Item | None,
            "uni": _Item | _Alt,
        },
        session=test_session,
    )

    out = tmp_path / "null_first.parquet"
    chain.to_parquet(out, chunk_size=1)
    assert pq.ParquetFile(out).num_row_groups == 2

    back = dc.read_parquet(out, source=False, session=test_session).order_by("id")
    assert back.to_list() == [
        (
            1,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            _Item(a="u", b=1),
        ),
        (
            2,
            42,
            1.5,
            "hello",
            True,
            b"\x00\x01",
            ts,
            [1, 2],
            [[1.0, 2.5]],
            _Item(a="x", b=7),
            _Alt(label="alt"),
        ),
    ]

    # Partitioned NULL-first chunk.
    part_dir = tmp_path / "part"
    dc.read_values(
        grp=["a", "b"],
        val=[None, 9],
        meta=[None, {"k": 1}],
        output={"grp": str, "val": int | None, "meta": dict | None},
        session=test_session,
    ).to_parquet(part_dir, partition_cols=["grp"], chunk_size=1)
    part_back = dc.read_parquet(part_dir, source=False, session=test_session).order_by(
        "grp"
    )
    assert part_back.to_list("grp", "val", "meta") == [
        ("a", None, None),
        ("b", 9, {"k": 1}),
    ]


def test_to_parquet_heterogeneous_collections_and_file_location(tmp_path, test_session):
    chain = dc.read_values(
        id=[1, 2, 3],
        file=[
            File(source="s3://b", path="a.txt", location=None),
            File(source="s3://b", path="b.txt", location={"type": "tar", "offset": 4}),
            File(source="s3://b", path="c.txt", location=[{"a": 1}, {"b": "two"}]),
        ],
        bare=[{}, {"k": 1, "m": "x"}, None],
        ld=[[{}], [{"a": 1}, {"b": "two"}], []],
        typed_d=[{"x": 1}, {"y": 2}, {}],
        mixed_d=[{"a": 1}, {"b": "two"}, {"c": 3}],
        mixed_l=[[1], [1.5], [2, 2.5]],
        extra_m=[[_ExtraModel(a=1)], [_ExtraModel(a=2, bonus="yes")], []],
        dict_or_str=[
            [_DictOrStrModel(v="hello")],
            [_DictOrStrModel(v="123")],
            [_DictOrStrModel(v={"k": 1})],
        ],
        output={
            "id": int,
            "file": File,
            "bare": dict | None,
            "ld": list[dict],
            "typed_d": dict[str, int],
            "mixed_d": dict[str, int | str],
            "mixed_l": list[int | float],
            "extra_m": list[_ExtraModel],
            "dict_or_str": list[_DictOrStrModel],
        },
        session=test_session,
    )

    out = tmp_path / "dynamic.parquet"
    chain.to_parquet(out, chunk_size=1)

    schema = pq.read_schema(out)
    for col in ("file.location", "bare", "ld", "typed_d", "mixed_d", "mixed_l"):
        assert isinstance(schema.field(col).type, pa.JsonType)

    back = dc.read_parquet(out, source=False, session=test_session).order_by("id")
    rows = back.to_list()
    assert [r[1].location for r in rows] == [
        None,
        {"type": "tar", "offset": 4},
        [{"a": 1}, {"b": "two"}],
    ]
    assert [r[2] for r in rows] == [{}, {"k": 1, "m": "x"}, None]
    assert [r[3] for r in rows] == [[{}], [{"a": 1}, {"b": "two"}], []]
    assert [r[4] for r in rows] == [{"x": 1}, {"y": 2}, {}]
    assert [r[5] for r in rows] == [{"a": 1}, {"b": "two"}, {"c": 3}]
    assert [r[6] for r in rows] == [[1], [1.5], [2, 2.5]]
    assert rows[1][7][0].model_dump() == {"a": 2, "bonus": "yes"}
    assert [r[8][0].v for r in rows] == ["hello", "123", {"k": 1}]

    # Fresh ModelStore: restoring serialized schema still decodes arrow.json cleanly.
    saved_models = dict(ModelStore.store)
    try:
        ModelStore.store.clear()
        fresh = dc.read_parquet(out, source=False, session=test_session).order_by("id")
        assert fresh.to_values("mixed_d") == [{"a": 1}, {"b": "two"}, {"c": 3}]
    finally:
        ModelStore.store.update(saved_models)


@pytest.mark.parametrize("max_shard_bytes", [None, 1024])
def test_to_parquet_empty_chain(tmp_path, test_session, max_shard_bytes):
    chain = dc.read_values(
        id=[],
        name=[],
        meta=[],
        output={"id": int, "name": str | None, "meta": dict},
        session=test_session,
    )
    target = tmp_path / ("shards" if max_shard_bytes else "empty.parquet")
    chain.to_parquet(target, max_shard_bytes=max_shard_bytes)

    pq_file = target / "part-00000.parquet" if max_shard_bytes else target
    assert pq_file.exists()
    tbl = pq.read_table(pq_file)
    assert tbl.num_rows == 0
    assert tbl.schema.field("id").type == pa.int64()
    assert isinstance(tbl.schema.field("meta").type, pa.JsonType)

    back = dc.read_parquet(target, source=False, session=test_session)
    assert back.count() == 0
    assert back.schema == {"id": int | None, "name": str | None, "meta": dict | None}


def test_to_parquet_empty_partitioned_chain(tmp_path, test_session):
    target = tmp_path / "empty_parts"
    dc.read_values(
        grp=[], val=[], output={"grp": str, "val": int}, session=test_session
    ).to_parquet(target, partition_cols=["grp"])
    assert not target.exists()


def test_to_parquet_max_row_group_bytes_and_binaryio(tmp_path, test_session):
    chain = dc.read_values(
        id=list(range(10)),
        payload=["x" * 100 for _ in range(10)],
        session=test_session,
    )
    out = tmp_path / "rg.parquet"
    chain.to_parquet(out, max_row_group_bytes=250)
    pf = pq.ParquetFile(out)
    assert pf.num_row_groups > 1
    assert dc.read_parquet(out, source=False, session=test_session).count() == 10

    # Oversized single row still writes its own row group; BinaryIO stays open.
    buf = io.BytesIO()
    chain.to_parquet(buf, chunk_size=3, max_row_group_bytes=10)
    assert not buf.closed
    assert pq.ParquetFile(io.BytesIO(buf.getvalue())).num_row_groups == 10


def test_to_parquet_max_shard_bytes_real_file_size_and_roundtrip(
    tmp_path, test_session
):
    # Use incompressible pseudo-random bytes so compressed file size tracks data.
    payloads = [bytes((i * 37 + j * 13) % 256 for j in range(400)) for i in range(60)]
    chain = dc.read_values(
        id=list(range(60)),
        blob=payloads,
        session=test_session,
    )
    shard_dir = tmp_path / "shards"
    chain.to_parquet(shard_dir, max_shard_bytes=4096, max_row_group_bytes=2048)

    shards = sorted(shard_dir.glob("part-*.parquet"))
    assert len(shards) >= 4
    assert [p.name for p in shards] == [
        f"part-{i:05d}.parquet" for i in range(len(shards))
    ]
    # Real compressed file sizes should be near the target, not 10x smaller.
    for shard in shards[:-1]:
        assert shard.stat().st_size >= 4096

    back = dc.read_parquet(shard_dir, source=False, session=test_session).order_by("id")
    assert back.to_values("id") == list(range(60))
    assert back.to_values("blob") == payloads

    # Default max_row_group_bytes when only max_shard_bytes is passed.
    default_rg_dir = tmp_path / "shards_default_rg"
    chain.to_parquet(default_rg_dir, max_shard_bytes=6000)
    assert len(list(default_rg_dir.glob("part-*.parquet"))) >= 2


def test_to_parquet_shard_dir_guards_and_file_uri(tmp_path, test_session):
    chain = dc.read_values(id=[1, 2], session=test_session)

    # file:// and uppercase FILE:// URIs (including percent-encoded spaces) work.
    spaced = tmp_path / "my dir" / "via uri.parquet"
    spaced.parent.mkdir()
    chain.to_parquet(spaced.as_uri())
    assert dc.read_parquet(spaced, source=False, session=test_session).to_values(
        "id"
    ) == [1, 2]
    upper_target = tmp_path / "upper.parquet"
    chain.to_parquet(upper_target.as_uri().replace("file://", "FILE://", 1))
    assert upper_target.exists()

    # Existing regular file permissions, symlinks, and long basenames on POSIX.
    if os.name != "nt":
        long_target = tmp_path / ("a" * 230 + ".parquet")
        chain.to_parquet(long_target)
        assert long_target.exists()
        priv = tmp_path / "private.parquet"
        chain.to_parquet(priv)
        os.chmod(priv, 0o600)
        chain.to_parquet(priv)
        assert stat.S_IMODE(priv.stat().st_mode) == 0o600

        real_dst = tmp_path / "real_target.parquet"
        link = tmp_path / "link.parquet"
        link.symlink_to(real_dst)
        chain.to_parquet(link)
        assert link.is_symlink()
        assert dc.read_parquet(real_dst, source=False, session=test_session).to_values(
            "id"
        ) == [1, 2]

        # Special file (/dev/null) writes directly without temp staging.
        chain.to_parquet("/dev/null")

    # Passing an existing directory or trailing-slash path raises IsADirectoryError.
    a_dir = tmp_path / "is_a_dir"
    a_dir.mkdir()
    with pytest.raises(IsADirectoryError):
        chain.to_parquet(a_dir)
    new_dir_str = f"{tmp_path / 'new_dir_trailing'}{os.sep}"
    with pytest.raises(IsADirectoryError):
        chain.to_parquet(new_dir_str)
    assert not (tmp_path / "new_dir_trailing").exists()

    # Existing directory with unrelated file is allowed; existing shard is rejected.
    existing = tmp_path / "existing_dir"
    existing.mkdir()
    keep = existing / "README.txt"
    keep.write_text("keep")
    chain.to_parquet(existing, max_shard_bytes=1024)
    assert keep.read_text() == "keep"
    with pytest.raises(FileExistsError, match="already contains shard"):
        chain.to_parquet(existing, max_shard_bytes=1024)

    # Passing an existing regular file as shard directory raises FileExistsError.
    with pytest.raises(FileExistsError):
        chain.to_parquet(spaced, max_shard_bytes=1024)


def test_to_parquet_validation_errors(tmp_path, test_session):
    chain = dc.read_values(id=[1], grp=["a"], session=test_session)
    for bad in (0, -1, True, False, 1.5, "10"):
        with pytest.raises(ValueError, match="chunk_size"):
            chain.to_parquet(tmp_path / "a.parquet", chunk_size=bad)
        with pytest.raises(ValueError, match="max_row_group_bytes"):
            chain.to_parquet(tmp_path / "a.parquet", max_row_group_bytes=bad)
        with pytest.raises(ValueError, match="max_shard_bytes"):
            chain.to_parquet(tmp_path / "shards", max_shard_bytes=bad)
    with pytest.raises(ValueError, match="partition_cols"):
        chain.to_parquet(
            tmp_path / "shards", partition_cols=["grp"], max_shard_bytes=1024
        )
    with pytest.raises(ValueError, match="file-like"):
        chain.to_parquet(io.BytesIO(), max_shard_bytes=1024)


def test_to_parquet_error_preserves_existing_file_and_cleans_up(tmp_path, test_session):
    chain = dc.read_values(id=[1, 2], session=test_session)
    target = tmp_path / "existing.parquet"
    chain.to_parquet(target)
    original_bytes = target.read_bytes()

    # Invalid writer kwargs must NOT clobber the existing file or leave temp files.
    with pytest.raises(pa.ArrowException):
        chain.to_parquet(target, compression="bogus_codec")
    assert target.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [target]

    # Newly created shard directory is removed on write error.
    new_dir = tmp_path / "fail_new_dir"
    with pytest.raises(pa.ArrowException):
        chain.to_parquet(new_dir, max_shard_bytes=1024, compression="bogus_codec")
    assert not new_dir.exists()

    # Pre-existing shard directory keeps unrelated files and removes partial shards.
    pre_dir = tmp_path / "fail_pre_dir"
    pre_dir.mkdir()
    keep = pre_dir / "keep.txt"
    keep.write_text("safe")
    with pytest.raises(pa.ArrowException):
        chain.to_parquet(pre_dir, max_shard_bytes=1024, compression="bogus_codec")
    assert pre_dir.exists()
    assert list(pre_dir.iterdir()) == [keep]


def test_to_parquet_remote_fsspec_sharding(tmp_path, test_session):
    chain = dc.read_values(id=[1, 2, 3, 4], text=["a" * 200] * 4, session=test_session)
    root = tmp_path.resolve()
    local_fs = LocalFileSystem()

    class _MappedFS(LocalFileSystem):
        @classmethod
        def _strip_protocol(cls, path):
            return path.removeprefix("s3://")

        def _map(self, p: str) -> str:
            return str(root / p.removeprefix("s3://").removeprefix("bucket/"))

        def ls(self, path, detail=True, **kwargs):
            entries = local_fs.ls(self._map(path), detail=detail, **kwargs)
            prefix = root.as_posix().rstrip("/") + "/"
            for e in entries:
                name = e["name"].replace("\\", "/")
                e["name"] = "bucket/" + name.removeprefix(prefix)
            return entries

        def makedirs(self, path, exist_ok=False):
            return local_fs.makedirs(self._map(path), exist_ok=exist_ok)

        def open(self, path, mode="rb", **kwargs):
            mapped = self._map(path)
            if "w" in mode:
                os.makedirs(os.path.dirname(mapped), exist_ok=True)
            return local_fs.open(mapped, mode=mode, **kwargs)

        def rm(self, path, recursive=False, maxdepth=None):
            return local_fs.rm(self._map(path), recursive=recursive, maxdepth=maxdepth)

        def rmdir(self, path):
            return local_fs.rmdir(self._map(path))

    class _FakeClient:
        @staticmethod
        def split_url(url: str):
            return "s3://bucket", url.removeprefix("s3://bucket/")

        @staticmethod
        def storage_uri(base: str) -> str:
            return base

        @staticmethod
        def create_fs(**kwargs):
            return _MappedFS()

    with patch(
        "datachain.client.fsspec.Client.get_implementation", return_value=_FakeClient
    ):
        chain.to_parquet("s3://bucket/remote_shards", max_shard_bytes=200)
        assert sorted((root / "remote_shards").glob("part-*.parquet"))

        # Reject regular file as remote shard directory.
        (root / "a_file").write_bytes(b"x")
        with pytest.raises(FileExistsError, match="expected a directory"):
            chain.to_parquet("s3://bucket/a_file", max_shard_bytes=200)

        # Reject existing shard in remote directory.
        with pytest.raises(FileExistsError, match="already contains shard"):
            chain.to_parquet("s3://bucket/remote_shards", max_shard_bytes=200)

        # Clean up newly created remote shard files on write error.
        with pytest.raises(pa.ArrowException):
            chain.to_parquet(
                "s3://bucket/fail_remote", max_shard_bytes=200, compression="bogus"
            )
        assert list((root / "fail_remote").glob("part-*.parquet")) == []

    # S3 console 0-byte folder marker (`bucket/console_dir/`) is treated as a dir.
    class _ConsoleMarkerFS(_MappedFS):
        def ls(self, path, detail=True, **kwargs):
            return [{"name": "bucket/console_dir/", "type": "file", "size": 0}]

    class _ConsoleClient(_FakeClient):
        @staticmethod
        def create_fs(**kwargs):
            return _ConsoleMarkerFS()

    with patch(
        "datachain.client.fsspec.Client.get_implementation", return_value=_ConsoleClient
    ):
        chain.to_parquet("s3://bucket/console_dir/", max_shard_bytes=200)
        assert sorted((root / "console_dir").glob("part-*.parquet"))


def _make_remote_abort_client(*, fail_discard: bool = False):
    state: dict = {"commits": [], "uploads_after_boom": [], "discards": [], "boom": 0}

    class _BufferedStream(AbstractBufferedFile):
        def __init__(self):
            super().__init__(Mock(), "bucket/out.parquet", mode="wb", block_size=128)

        def _initiate_upload(self):
            pass

        def _upload_chunk(self, final=False):
            if state["boom"]:
                state["uploads_after_boom"].append(len(self.buffer.getvalue()))
            if final:
                state["commits"].append(self.buffer.getvalue())
            return True

        def discard(self):
            # Model GCSFile(location=None) / adlfs, and optional discard failure.
            state["discards"].append("discarded")
            if fail_discard:
                raise PermissionError("abort_mpu denied")

    class _AbortFS:
        def open(self, path, mode="rb", **kwargs):
            return _BufferedStream()

        def rm(self, path, **kwargs):
            raise PermissionError("write-only bucket")

    class _AbortClient:
        @staticmethod
        def split_url(url: str):
            return "gs://bucket", url.removeprefix("gs://bucket/")

        @staticmethod
        def storage_uri(base: str) -> str:
            return base

        @staticmethod
        def create_fs(**kwargs):
            return _AbortFS()

    return _AbortClient, state


@pytest.mark.parametrize("fail_discard", [False, True])
def test_to_parquet_remote_mid_write_abort_never_commits_on_gc(
    test_session, fail_discard
):
    """Remote abort must never write a footer or commit on GC."""
    client_cls, state = _make_remote_abort_client(fail_discard=fail_discard)
    chain = dc.read_values(id=[1, 2], session=test_session)
    source_closed = False

    def failing_rows(*, include_hidden=True, include_sentinels=False):
        nonlocal source_closed
        try:
            yield (1,)
            yield (2,)
            state["boom"] = 1
            raise RuntimeError("mid-stream boom")
        finally:
            source_closed = True

    caught = None
    with (
        patch(
            "datachain.client.fsspec.Client.get_implementation",
            return_value=client_cls,
        ),
        patch.object(type(chain), "_leaf_values", side_effect=failing_rows),
    ):
        try:
            chain.to_parquet("gs://bucket/out.parquet", chunk_size=1)
        except RuntimeError as exc:
            caught = exc

    assert caught is not None
    # Source DB iterator must close immediately while traceback is retained.
    assert source_closed
    assert state["discards"] == ["discarded"]
    del caught
    gc.collect()
    assert state["uploads_after_boom"] == []
    assert state["commits"] == []


def test_to_parquet_remote_close_failure_discards_instead_of_committing(test_session):
    """Normal-exit failure inside ParquetWriter.close() must discard, not commit."""
    client_cls, state = _make_remote_abort_client()
    chain = dc.read_values(id=[1, 2], session=test_session)

    class _FailingCollector(list):
        def append(self, _item):
            raise RuntimeError("footer error")

    with (
        patch(
            "datachain.client.fsspec.Client.get_implementation",
            return_value=client_cls,
        ),
        pytest.raises(RuntimeError, match="footer error"),
    ):
        chain.to_parquet(
            "gs://bucket/out.parquet", metadata_collector=_FailingCollector()
        )
    gc.collect()
    assert state["discards"] == ["discarded"]
    assert state["commits"] == []


def test_to_parquet_zero_column_and_empty_model_with_byte_limits(
    tmp_path, test_session
):
    chain = dc.read_values(
        m=[_EmptyModel(), _EmptyModel()],
        output={"m": _EmptyModel},
        session=test_session,
    )
    out = tmp_path / "empty_model.parquet"
    chain.to_parquet(out, max_row_group_bytes=100)
    assert pq.read_table(out).num_columns == 0

    shards = tmp_path / "empty_model_shards"
    chain.to_parquet(shards, max_shard_bytes=100)
    assert (shards / "part-00000.parquet").exists()


def test_estimate_value_bytes_types():
    assert _estimate_value_bytes(None) == 8
    assert _estimate_value_bytes(True) == 1
    assert _estimate_value_bytes(42) == 8
    assert _estimate_value_bytes(datetime(2025, 1, 1, tzinfo=UTC)) == 8
    assert _estimate_value_bytes("abc") == 7
    assert _estimate_value_bytes("é") == 6
    assert _estimate_value_bytes(b"1234") == 8
    assert _estimate_value_bytes([1, "a"]) == 4 + 8 + 5
    assert _estimate_value_bytes({"k": [1]}) == 4 + 5 + (4 + 8)
    assert _estimate_value_bytes(object()) > 0
