"""Tests for E3v2-PR 2: unified HTTPS URL + Bearer header Parquet transport."""

import http.server
import io
import socketserver
import threading
from types import SimpleNamespace
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sqlalchemy as sa

from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse
from datachain.data_storage.warehouse.duckdb_parquet import ensure_httpfs
from datachain.lib.arrow_native import ParquetColumn, ParquetPlan
from datachain.query.parquet import ParquetBatch, ParquetFile
from datachain.query.parquet_urls import redact_url_secrets, resolve_http_access
from datachain.sql import types as dc_types


def _parquet_bytes(rows: list[int]) -> bytes:
    buf = io.BytesIO()
    pq.write_table(
        pa.table(
            {"id": pa.array(rows, type=pa.int64()), "tag": [f"v{r}" for r in rows]}
        ),
        buf,
    )
    return buf.getvalue()


def _fake_file(client, *, source: str, path: str = "a.parquet", version: str = ""):
    return SimpleNamespace(
        source=source,
        path=path,
        version=version,
        _catalog=SimpleNamespace(get_client=lambda _s: client),
    )


def test_redact_url_secrets():
    msg = (
        "HTTP Error on https://b.s3.amazonaws.com/a.parquet"
        "?X-Amz-Signature=deadbeef&X-Amz-Security-Token=SECRETTOK "
        "with Authorization: Bearer gcp_oauth_tok_123"
    )
    redacted = redact_url_secrets(msg)
    for secret in ("deadbeef", "SECRETTOK", "gcp_oauth_tok_123"):
        assert secret not in redacted
    assert "<REDACTED>" in redacted

    userinfo = redact_url_secrets("https://alice:s3cr3t@example.com/data/a.parquet")
    assert "alice" not in userinfo
    assert "s3cr3t" not in userinfo
    assert "example.com" in userinfo


@pytest.mark.parametrize(
    ("client", "source", "path", "version", "expected_url", "expected_hdrs"),
    [
        (
            SimpleNamespace(
                PREFIX="gs://",
                name="my-gcs-bkt",
                fs=SimpleNamespace(
                    credentials=SimpleNamespace(
                        credentials=SimpleNamespace(
                            token="ya29.test_gcs_token",  # noqa: S106
                            expired=False,
                        )
                    )
                ),
                url=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no key")),
            ),
            "gs://my-gcs-bkt",
            "dir/a.parquet",
            "42",
            "https://storage.googleapis.com/my-gcs-bkt/dir/a.parquet?generation=42",
            (("Authorization", "Bearer ya29.test_gcs_token"),),
        ),
        (
            SimpleNamespace(
                PREFIX="az://",
                name="my-container",
                fs=SimpleNamespace(
                    account_name="myacct",
                    credential=SimpleNamespace(
                        get_token=lambda _s: SimpleNamespace(token="eyJ_az_tok")  # noqa: S106
                    ),
                ),
                url=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no key")),
            ),
            "az://my-container",
            "dir/b.parquet",
            "",
            "https://myacct.blob.core.windows.net/my-container/dir/b.parquet",
            (
                ("Authorization", "Bearer eyJ_az_tok"),
                ("x-ms-version", "2020-10-02"),
            ),
        ),
        (
            SimpleNamespace(
                PREFIX="az://",
                name="ctr",
                fs=SimpleNamespace(
                    account_name="govacct",
                    service_client=SimpleNamespace(
                        url="https://govacct.blob.core.usgovcloudapi.net"
                    ),
                    credential=SimpleNamespace(
                        get_token=lambda _s: SimpleNamespace(token="gov_tok")  # noqa: S106
                    ),
                ),
                url=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no key")),
            ),
            "az://ctr",
            "dir/c.parquet",
            "",
            "https://govacct.blob.core.usgovcloudapi.net/ctr/dir/c.parquet",
            (
                ("Authorization", "Bearer gov_tok"),
                ("x-ms-version", "2020-10-02"),
            ),
        ),
    ],
)
def test_resolve_http_access_bearer_clouds(
    client, source, path, version, expected_url, expected_hdrs
):
    acc, err = resolve_http_access(
        _fake_file(client, source=source, path=path, version=version)  # type: ignore[arg-type]
    )
    assert err is None and acc is not None
    assert acc.url == expected_url
    assert acc.headers == expected_hdrs
    assert expected_hdrs[0][1].split()[-1] not in repr(acc)


@pytest.mark.parametrize(
    ("client", "source"),
    [
        (
            SimpleNamespace(
                PREFIX="https://",
                name="example.com",
                fs=SimpleNamespace(kwargs={}),
                url=lambda *a, **kw: "https://user:pass@example.com/a.parquet",
            ),
            "https://example.com",
        ),
        (
            SimpleNamespace(
                PREFIX="https://",
                name="example.com",
                fs=SimpleNamespace(kwargs={}),
                url=lambda *a, **kw: "https://example.com/a*.parquet",
            ),
            "https://example.com",
        ),
        (
            SimpleNamespace(
                PREFIX="https://",
                name="example.com",
                fs=SimpleNamespace(client_kwargs={"headers": {"X-Api-Key": "k"}}),
                url=lambda *a, **kw: "https://example.com/a.parquet",
            ),
            "https://example.com",
        ),
        (
            SimpleNamespace(
                PREFIX="gs://",
                name="rp-bkt",
                fs=SimpleNamespace(requester_pays=True),
                url=lambda *a, **kw: "https://storage.googleapis.com/rp-bkt/a.parquet",
            ),
            "gs://rp-bkt",
        ),
    ],
)
def test_resolve_http_access_rejects_unsafe_configs(client, source):
    acc, err = resolve_http_access(_fake_file(client, source=source))  # type: ignore[arg-type]
    assert acc is None and err is not None


def test_duckdb_insert_parquet_remote_http_head403_and_bearer(monkeypatch):
    wh = DuckDBWarehouse(in_memory=True)
    try:
        monkeypatch.setenv("DATACHAIN_DUCKDB_HTTPFS", "off")
        assert ensure_httpfs(wh) is False
        monkeypatch.delenv("DATACHAIN_DUCKDB_HTTPFS", raising=False)
        if not ensure_httpfs(wh):
            pytest.skip("DuckDB httpfs extension not installed in this environment")

        blob1, blob2 = _parquet_bytes([1, 2]), _parquet_bytes([3, 4])

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, format: str, *args) -> None:
                pass

            def _denied(self, p: str) -> bool:
                return p.startswith("/bearer/") and (
                    self.headers.get("Authorization") != "Bearer tok_xyz"
                    or self.headers.get("x-ms-version") != "2020-10-02"
                )

            def do_HEAD(self) -> None:
                p = urlsplit(self.path).path
                if p.startswith("/getonly/") or self._denied(p):
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                blob = blob1 if p.endswith("1.parquet") else blob2
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self) -> None:
                p = urlsplit(self.path).path
                if self._denied(p):
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                blob = blob1 if p.endswith("1.parquet") else blob2
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

        class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        srv = _Srv(("127.0.0.1", 0), _Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        origin = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            plan = ParquetPlan(
                columns=(
                    ParquetColumn("id", "id", dc_types.Int64()),
                    ParquetColumn("tag", "tag", dc_types.String()),
                ),
                hive=(),
            )
            tbl = wh.create_udf_table(
                [sa.Column("id", dc_types.Int64()), sa.Column("tag", dc_types.String())]
            )
            b1 = ParquetBatch(
                files=(
                    ParquetFile(
                        uri=f"{origin}/getonly/1.parquet?X-Amz-Signature=sig1",
                        is_remote=True,
                    ),
                ),
                origin=origin,
                is_remote=True,
            )
            b2 = ParquetBatch(
                files=(ParquetFile(uri=f"{origin}/bearer/2.parquet", is_remote=True),),
                headers=(
                    ("Authorization", "Bearer tok_xyz"),
                    ("x-ms-version", "2020-10-02"),
                ),
                origin=origin,
                is_remote=True,
            )
            assert wh.insert_parquet(tbl, plan, b1, first_id=1) == 2
            assert wh.insert_parquet(tbl, plan, b2, first_id=3) == 2
            rows = sorted(wh.db.execute(sa.select(tbl.c.sys__id, tbl.c.id, tbl.c.tag)))
            assert rows == [(1, 1, "v1"), (2, 2, "v2"), (3, 3, "v3"), (4, 4, "v4")]
            secrets = list(wh.db.execute_str("SELECT name FROM duckdb_secrets()"))
            assert not any(r[0] == "__dc_http_hdr" for r in secrets)
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        wh.close_on_exit()
