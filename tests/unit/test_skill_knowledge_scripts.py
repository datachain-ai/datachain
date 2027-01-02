"""Tests for knowledge skill scripts (pure utility functions)."""

import importlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

# Insert the scripts directory so bare imports work (matches runtime behavior).
SCRIPTS_DIR = str(
    Path(__file__).resolve().parents[2] / "src/datachain/skill/knowledge/scripts"
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from changes import build_changes, compute_dep_changes  # noqa: E402
from render_index import render_index  # noqa: E402
from schema import parse_dataset_name, type_name  # noqa: E402
from utils import (  # noqa: E402
    bucket_file_path,
    dataset_file_path,
    dedupe_previous_scripts,
    dep_entry,
    drop_unchanged_scripts,
    escape_table_cell,
    extract_description,
    human_size,
    is_sys_column,
    local_db_files,
    parse_semver,
    parse_uri,
    read_frontmatter,
    read_json_data,
    read_json_metadata,
    read_json_versions,
    serialize,
    source_to_https,
    split_frontmatter,
)


@pytest.mark.parametrize("override", [None, "DATACHAIN_DIR", "DATACHAIN_ROOT_DIR"])
def test_local_db_files_follow_project_and_env(tmp_path, monkeypatch, override):
    (tmp_path / ".git").mkdir()
    state = tmp_path / ".datachain"
    if override:
        # Glob metacharacters in explicit paths must remain literal.
        destination = tmp_path / "override[1]"
        monkeypatch.setenv(override, str(destination))
        state = (
            destination if override == "DATACHAIN_DIR" else destination / ".datachain"
        )
    state.mkdir(parents=True)
    db = state / "db"
    wal = state / "db-wal"
    db.touch()
    wal.touch()
    nested = tmp_path / "scripts"
    nested.mkdir()
    monkeypatch.chdir(nested)

    assert set(local_db_files()) == {str(db), str(wal)}
    assert not (nested / ".datachain").exists()


def test_local_db_files_does_not_create_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert local_db_files() == []
    assert not (tmp_path / ".datachain").exists()


def test_parse_semver_valid():
    assert parse_semver("1.2.3") == (1, 2, 3)


def test_parse_semver_normalizes_length():
    assert parse_semver("1") == (1, 0, 0)
    assert parse_semver("1.0") == (1, 0, 0)
    assert parse_semver("1.0") == parse_semver("1.0.0")


def test_parse_semver_invalid_string():
    assert parse_semver("bad") == (-1, -1, -1)


def test_parse_semver_none():
    assert parse_semver(None) == (-1, -1, -1)


def test_parse_semver_garbage_sorts_below_zero():
    assert parse_semver("bad") < parse_semver("0.0.0")


def test_extract_description_paragraph_after_heading():
    body = "# Title\n\nFirst paragraph.\nSecond line.\n\n## Schema\nignored"
    assert extract_description(body.split("\n")) == "First paragraph. Second line."


def test_extract_description_no_heading_falls_back_to_first_prose():
    assert (
        extract_description(["no heading here", "just text"])
        == "no heading here just text"
    )


def test_extract_description_h1_without_prose_skips_tables():
    lines = ["# Title", "", "## Schema", "| a | b |", "| 1 | 2 |"]
    assert extract_description(lines) == ""


def test_extract_description_fallback_skips_ordered_list():
    # No H1, so it falls back to the first prose paragraph. Ordered list
    # items must be skipped just like unordered ones.
    lines = ["1. first step", "2) second step", "", "Actual prose summary."]
    assert extract_description(lines) == "Actual prose summary."


def test_escape_table_cell():
    assert escape_table_cell("a | b") == "a \\| b"
    assert escape_table_cell("line1\nline2") == "line1 line2"
    assert escape_table_cell(42) == "42"


def test_is_sys_column():
    assert is_sys_column("sys")
    assert is_sys_column("sys.id")
    assert is_sys_column("sys__rand")
    assert not is_sys_column("file")
    assert not is_sys_column("system")


def test_dedupe_previous_scripts():
    versions = [
        {"query_script": "s0", "changes": None},
        {"query_script": "s1", "changes": {"previous_script": "s0"}},
        {"query_script": None, "changes": {"previous_script": "s1"}},
        {"query_script": "s3", "changes": {"previous_script": "s2"}},
    ]
    dedupe_previous_scripts(versions)
    # Nulled: the previous entry already renders its own query_script.
    assert versions[1]["changes"]["previous_script"] is None
    assert versions[2]["changes"]["previous_script"] is None
    # Kept: the previous entry (v2) omitted its script, so the diff would be lost.
    assert versions[3]["changes"]["previous_script"] == "s2"


def test_drop_unchanged_scripts():
    versions = [
        {"query_script": "s0", "changes": None},
        {"query_script": "s1", "changes": {"script_changed": True}},
        {"query_script": "s1", "changes": {"script_changed": False}},
        {"query_script": "s2", "changes": {"script_changed": False}},
    ]
    drop_unchanged_scripts(versions)
    # Initial (changes None) and the script-changed version keep their script.
    assert versions[0]["query_script"] == "s0"
    assert versions[1]["query_script"] == "s1"
    # An unchanged older version drops its script (prompt renders no code block).
    assert versions[2]["query_script"] is None
    # The latest entry keeps its script even when unchanged.
    assert versions[3]["query_script"] == "s2"


def test_dep_entry_storage_uri_without_trailing_slash():
    # A legacy bare-URI listing name (no trailing slash) still routes to a bucket doc.
    entry = dep_entry("s3://my-bucket", "1.0.0", "storage")
    assert entry["file_path"] == "buckets/s3/my_bucket"


def test_dep_entry_dataset_links_to_dataset_doc():
    entry = dep_entry("ns.proj.my_ds", "1.0.0", "dataset")
    assert entry["file_path"] == "datasets/ns/proj/my_ds"


def test_read_frontmatter_normal(tmp_path):
    p = tmp_path / "test.md"
    p.write_text("---\nname: foo\ndescription: bar\n---\n# body\n")
    fm = read_frontmatter(str(p))
    assert fm["name"] == "foo"
    assert fm["description"] == "bar"


def test_read_frontmatter_no_frontmatter(tmp_path):
    p = tmp_path / "test.md"
    p.write_text("# Just a heading\n")
    assert read_frontmatter(str(p)) == {}


def test_read_frontmatter_empty_file(tmp_path):
    p = tmp_path / "test.md"
    p.write_text("")
    assert read_frontmatter(str(p)) == {}


def test_read_frontmatter_missing_file():
    assert read_frontmatter("/nonexistent/path.md") == {}


def test_read_frontmatter_colon_in_value(tmp_path):
    p = tmp_path / "test.md"
    p.write_text("---\ndescription: Use for: things\n---\n")
    fm = read_frontmatter(str(p))
    assert fm["description"] == "Use for: things"


def test_read_frontmatter_quoted_value(tmp_path):
    p = tmp_path / "test.md"
    p.write_text('---\nname: "quoted"\n---\n')
    fm = read_frontmatter(str(p))
    assert fm["name"] == "quoted"


def test_split_frontmatter_returns_dict_and_body():
    fm, body = split_frontmatter("---\nname: foo\n---\n# Heading\n\nProse.")
    assert fm == {"name": "foo"}
    assert body == "# Heading\n\nProse."


def test_split_frontmatter_no_frontmatter():
    fm, body = split_frontmatter("# Just prose\n")
    assert fm == {}
    assert body == "# Just prose"


def test_split_frontmatter_strips_outer_markdown_fence():
    fm, body = split_frontmatter("```markdown\n---\nname: foo\n---\n# Heading\n```")
    assert fm == {"name": "foo"}
    assert body == "# Heading"


def test_split_frontmatter_strips_fence_without_frontmatter():
    fm, body = split_frontmatter("```markdown\n# Heading\n\nProse.\n```")
    assert fm == {}
    assert body == "# Heading\n\nProse."


def test_split_frontmatter_empty():
    assert split_frontmatter("") == ({}, "")


def test_split_frontmatter_keeps_leading_code_block():
    # A document that legitimately starts with a language-tagged code fence
    # is NOT a wrapper — it must be left intact, language tag and all.
    content = "```python\nprint(1)\n```"
    assert split_frontmatter(content) == ({}, content)


def test_split_frontmatter_keeps_inner_code_block_when_outer_fence_omitted():
    # Wrapped doc whose body ends in a fenced code block, with the outer
    # closing fence omitted: the code block's own ``` must survive intact.
    fm, body = split_frontmatter(
        "```markdown\n---\nname: foo\n---\n# T\n\n```python\nprint(1)\n```"
    )
    assert fm == {"name": "foo"}
    assert body == "# T\n\n```python\nprint(1)\n```"


def test_split_frontmatter_strips_outer_fence_around_code_block():
    # Same body, but the outer wrapper close is present: strip only it.
    fm, body = split_frontmatter(
        "```markdown\n---\nname: foo\n---\n# T\n\n```python\nprint(1)\n```\n```"
    )
    assert fm == {"name": "foo"}
    assert body == "# T\n\n```python\nprint(1)\n```"


def test_split_frontmatter_keeps_glued_closing_backticks():
    # The body's last line glues ``` to text (not a standalone closing fence):
    # it must NOT be chopped, even with an odd wrapper-fence count.
    fm, body = split_frontmatter(
        "```markdown\n---\nname: foo\n---\n# T\n\n```python\nx = 1```"
    )
    assert fm == {"name": "foo"}
    assert body == "# T\n\n```python\nx = 1```"


def test_parse_uri_s3():
    result = parse_uri("s3://my-bucket/")
    assert result == {"scheme": "s3", "bucket": "my-bucket", "prefix": ""}


def test_parse_uri_gs_with_prefix():
    result = parse_uri("gs://demo/dogs-cats/")
    assert result == {"scheme": "gs", "bucket": "demo", "prefix": "dogs-cats/"}


def test_parse_uri_az():
    result = parse_uri("az://container/path/to/data")
    assert result["scheme"] == "az"
    assert result["bucket"] == "container"
    assert result["prefix"] == "path/to/data"


def test_bucket_file_path_basic():
    assert bucket_file_path("s3://my-bucket/") == "buckets/s3/my_bucket"


def test_bucket_file_path_with_prefix():
    result = bucket_file_path("gs://demo/dogs-cats/")
    assert result == "buckets/gs/demo/dogs_cats"


def test_bucket_file_path_nested_prefix():
    result = bucket_file_path("gs://demo/dogs-cats/annotations/")
    assert result == "buckets/gs/demo/dogs_cats__annotations"


def test_bucket_file_path_special_chars():
    result = bucket_file_path("s3://My.Bucket-Name/")
    assert result == "buckets/s3/my_bucket_name"


def test_dataset_file_path_local():
    assert dataset_file_path("my_dataset", "local") == "datasets/my_dataset"


def test_dataset_file_path_studio():
    result = dataset_file_path("ns.proj.my_ds", "studio")
    assert result == "datasets/ns/proj/my_ds"


def test_dataset_file_path_local_with_dots():
    result = dataset_file_path("my.dataset", "local")
    assert result == "datasets/my_dataset"


def test_human_size_bytes():
    assert human_size(500) == "500 B"


def test_human_size_kb():
    assert human_size(1536) == "1.5 KB"


def test_human_size_mb():
    assert human_size(5 * 1024 * 1024) == "5.0 MB"


def test_human_size_gb():
    assert human_size(2.5 * 1024**3) == "2.5 GB"


def test_human_size_zero():
    assert human_size(0) == "0 B"


def test_serialize_primitives():
    assert serialize("hello") == "hello"
    assert serialize(42) == 42
    assert serialize(3.14) == 3.14
    assert serialize(True) is True
    assert serialize(None) is None


def test_serialize_object():
    result = serialize(datetime(2024, 1, 1, tzinfo=UTC))
    assert isinstance(result, str)


def test_read_json_versions_valid(tmp_path):
    p = tmp_path / "ds.json"
    p.write_text(json.dumps({"versions": [{"version": "1.0.0"}, {"version": "2.0.0"}]}))
    assert read_json_versions(str(p)) == ["1.0.0", "2.0.0"]


def test_read_json_versions_empty(tmp_path):
    p = tmp_path / "ds.json"
    p.write_text(json.dumps({"versions": []}))
    assert read_json_versions(str(p)) == []


def test_read_json_versions_missing_file():
    assert read_json_versions("/nonexistent.json") == []


def test_read_json_metadata_valid(tmp_path):
    p = tmp_path / "ds.json"
    p.write_text(json.dumps({"versions": [{"version": "1.0.0", "records": 42}]}))
    result = read_json_metadata(str(p))
    assert result["last_version"] == "1.0.0"
    assert result["records"] == "42"


def test_read_json_metadata_empty(tmp_path):
    p = tmp_path / "ds.json"
    p.write_text(json.dumps({"versions": []}))
    assert read_json_metadata(str(p)) == {}


def test_read_json_data_valid(tmp_path):
    p = tmp_path / "data.json"
    p.write_text(json.dumps({"key": "value"}))
    assert read_json_data(str(p)) == {"key": "value"}


def test_read_json_data_missing():
    assert read_json_data("/nonexistent.json") is None


def test_source_to_https_s3():
    assert source_to_https("s3://my-bucket") == "https://my-bucket.s3.amazonaws.com"


def test_source_to_https_s3_trailing_slash():
    assert source_to_https("s3://my-bucket/") == "https://my-bucket.s3.amazonaws.com"


def test_source_to_https_gs():
    assert source_to_https("gs://demo") == "https://storage.googleapis.com/demo"


def test_source_to_https_az():
    assert (
        source_to_https("az://account/container")
        == "https://account.blob.core.windows.net/container"
    )


def test_source_to_https_local_returns_none():
    assert source_to_https("file:///home/user/data") is None


def test_source_to_https_empty_returns_none():
    assert source_to_https("") is None


def test_compute_dep_changes_added():
    result = compute_dep_changes(
        [{"name": "a", "version": "1.0"}],
        [],
    )
    assert result["deps_added"] == [{"name": "a", "version": "1.0"}]
    assert result["deps_removed"] == []
    assert result["deps_updated"] == []


def test_compute_dep_changes_removed():
    result = compute_dep_changes(
        [],
        [{"name": "a", "version": "1.0"}],
    )
    assert result["deps_removed"] == [{"name": "a", "version": "1.0"}]


def test_compute_dep_changes_updated():
    result = compute_dep_changes(
        [{"name": "a", "version": "2.0"}],
        [{"name": "a", "version": "1.0"}],
    )
    assert len(result["deps_updated"]) == 1
    assert result["deps_updated"][0]["version_from"] == "1.0"
    assert result["deps_updated"][0]["version_to"] == "2.0"


def test_compute_dep_changes_unchanged():
    deps = [{"name": "a", "version": "1.0"}]
    result = compute_dep_changes(deps, deps)
    assert result["deps_added"] == []
    assert result["deps_removed"] == []
    assert result["deps_updated"] == []


def test_compute_dep_changes_empty():
    result = compute_dep_changes([], [])
    assert result == {
        "deps_added": [],
        "deps_removed": [],
        "deps_updated": [],
    }


def test_build_changes_script_changed():
    result = build_changes(
        query_script="new code",
        prev_version_str="1.0.0",
        prev_script="old code",
        curr_deps=[],
        prev_deps=[],
    )
    assert result["script_changed"] is True
    assert result["previous_script"] == "old code"
    assert result["previous_version"] == "1.0.0"


def test_build_changes_script_unchanged():
    result = build_changes(
        query_script="same",
        prev_version_str="1.0.0",
        prev_script="same",
        curr_deps=[],
        prev_deps=[],
    )
    assert result["script_changed"] is False
    assert result["previous_script"] is None


def test_merge_versions_no_duplicates():
    from dataset_all import _merge_versions

    existing = [{"version": "1.0.0"}, {"version": "1.0.1"}]
    # The fetch returns every version; only 1.0.2 is in the plan. A version present in
    # both the file and the fetch must not be duplicated.
    new = [{"version": "1.0.0"}, {"version": "1.0.1"}, {"version": "1.0.2"}]
    merged = _merge_versions(existing, new, versions_to_fetch=["1.0.2"])
    assert [v["version"] for v in merged] == ["1.0.0", "1.0.1", "1.0.2"]


@pytest.mark.parametrize("qualified", [False, True])
def test_fetch_all_versions_overlays_live_enrichment_on_latest(
    test_session, monkeypatch, qualified, requests_mock
):
    import dataset
    import dataset_all
    import summary

    from datachain.dataset import DatasetStatus

    metastore = test_session.catalog.metastore
    record = metastore.create_dataset(name="my_ds", attrs=["pets"], description="pets")
    for version, script in [("1.0.0", "a"), ("1.0.1", "b")]:
        record, _ = metastore.create_dataset_version(
            record,
            version,
            status=DatasetStatus.COMPLETE,
            feature_schema={"stored": "str"},
            query_script=script,
        )
    upstream = metastore.create_dataset(name="upstream")
    upstream, _ = metastore.create_dataset_version(
        upstream, "1.0.0", status=DatasetStatus.COMPLETE
    )
    metastore.add_dataset_dependency(record, "1.0.1", upstream, "1.0.0")
    reads = []

    def read_dataset(name):
        reads.append(name)
        return object()

    monkeypatch.setattr(dataset, "get_catalog", lambda: test_session.catalog)
    monkeypatch.setattr(
        dataset, "dc_import", lambda: SimpleNamespace(read_dataset=read_dataset)
    )
    monkeypatch.setattr(
        dataset,
        "extract_schema",
        lambda chain: {"col": {"type": "str", "fields": None}},
    )
    monkeypatch.setattr(
        dataset,
        "extract_preview",
        lambda chain: {"columns": ["col"], "rows": [["v"]]},
    )
    monkeypatch.setattr(
        summary, "dataset_summary_from_chain", lambda chain: {"overview": "1 items"}
    )
    full_name = (
        f"{metastore.default_namespace_name}.{metastore.default_project_name}.my_ds"
    )
    snap = dataset_all._fetch_all_versions(full_name if qualified else "my_ds")

    assert snap["name"] == "my_ds"
    assert snap["source"] == "local"
    oldest, latest = snap["versions"]
    assert latest["version"] == "1.0.1"
    assert latest["schema"] == {"col": {"type": "str", "fields": None}}
    assert latest["preview"] == {"columns": ["col"], "rows": [["v"]]}
    assert latest["summary"] == {"overview": "1 items"}
    assert latest["dependencies"][0]["name"] == "upstream"
    assert latest["dependencies"][0]["file_path"] == "datasets/upstream"
    assert oldest["schema"] == {}
    assert oldest["preview"] is None
    assert oldest["summary"] is None
    assert reads == [f"{full_name}@1.0.1"]
    assert not requests_mock.called


def test_fetch_version_data_preserves_metadata_when_rows_are_unavailable(
    test_session, monkeypatch
):
    import dataset

    from datachain.dataset import DatasetStatus

    metastore = test_session.catalog.metastore
    record = metastore.create_dataset(name="metadata_only")
    for version, script in [
        ("1.0.0", "a"),
        ("2.0.0", "b"),
        ("3.0.0", "b"),
        ("4.0.0", "c"),
    ]:
        record, _ = metastore.create_dataset_version(
            record,
            version,
            status=DatasetStatus.COMPLETE,
            feature_schema={"stored": "str"},
            query_script=script,
        )
    reads = []

    def unavailable(name):
        reads.append(name)
        raise FileNotFoundError("rows unavailable")

    monkeypatch.setattr(dataset, "get_catalog", lambda: test_session.catalog)
    monkeypatch.setattr(
        dataset, "dc_import", lambda: SimpleNamespace(read_dataset=unavailable)
    )
    selected = dataset.fetch_version_data("metadata_only@2.0.0")
    assert selected["schema"] == {"stored": {"type": "str", "fields": None}}
    assert selected["query_script"] == "b"
    assert selected["changes"]["previous_version"] == "1.0.0"
    assert selected["changes"]["previous_script"] == "a"
    assert selected["changes"]["script_changed"] is True
    assert any("rows unavailable" in warning for warning in selected["warnings"])
    assert len(reads) == 1 and reads[0].endswith("@2.0.0")
    unchanged = dataset.fetch_version_data("metadata_only@3.0.0")
    assert unchanged["query_script"] == "b"
    assert unchanged["changes"]["previous_script"] is None
    assert unchanged["changes"]["script_changed"] is False
    changed = dataset.fetch_version_data("metadata_only@4.0.0")
    assert changed["changes"]["previous_script"] == "b"
    assert changed["changes"]["script_changed"] is True


@pytest.mark.parametrize("studio", [False, True])
def test_dataset_all_retains_complete_planned_history(
    test_session, monkeypatch, requests_mock, tmp_path, studio
):
    import dataset
    import dataset_all

    from datachain.dataset import DatasetStatus

    monkeypatch.setenv("DATACHAIN_IS_STUDIO", "false")
    metastore = test_session.catalog.metastore
    record = metastore.create_dataset(name="long_history")
    versions = [f"{i}.0.0" for i in range(1, 26)]
    for version in versions:
        record, _ = metastore.create_dataset_version(
            record, version, status=DatasetStatus.COMPLETE, query_script=version
        )
    name = "long_history"
    if studio:
        payload = metastore.get_dataset(name, versions=None).to_dict()
        payload["project"]["name"] = "analytics"
        payload["project"]["namespace"]["name"] = "remote"
        payload = json.loads(json.dumps(payload, default=lambda v: v.isoformat()))
        monkeypatch.setenv("DATACHAIN_STUDIO_URL", "https://studio.test")
        monkeypatch.setenv("DATACHAIN_STUDIO_TOKEN", "test-token")
        monkeypatch.setenv("DATACHAIN_STUDIO_TEAM", "team")
        requests_mock.get(
            "https://studio.test/api/datachain/datasets/info", json=payload
        )
        name = "remote.analytics.long_history"

    def unavailable(name):
        raise FileNotFoundError("rows unavailable")

    monkeypatch.setattr(dataset, "get_catalog", lambda: test_session.catalog)
    monkeypatch.setattr(
        dataset, "dc_import", lambda: SimpleNamespace(read_dataset=unavailable)
    )
    bounded = dataset.fetch_dataset_snapshot(name)
    assert len(bounded["versions"]) == 20
    assert any("truncated" in w for w in bounded["warnings"])

    plan_path = tmp_path / "plan.json"
    output_path = tmp_path / "dataset.json"
    for planned in [versions, versions[:5]]:
        plan_path.write_text(
            json.dumps({"datasets": [{"name": name, "versions_to_fetch": planned}]})
        )
        dataset_all.cmd_dataset_all(name, str(plan_path), str(output_path))
        saved = json.loads(output_path.read_text())
        assert [v["version"] for v in saved["versions"]] == versions
        assert not any("truncated" in w for w in saved.get("warnings", []))


@pytest.mark.parametrize("script", ["dataset", "dataset_all"])
def test_dataset_scripts_report_metadata_errors_as_json(
    test_session, monkeypatch, capsys, script
):
    import dataset

    monkeypatch.setattr(dataset, "get_catalog", lambda: test_session.catalog)
    monkeypatch.setattr(sys, "argv", [script, "missing"])

    with pytest.raises(SystemExit) as exc:
        importlib.import_module(script).main()

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "missing" in json.loads(captured.err)["error"]


def test_type_name_primitives():
    assert type_name(str) == "str"
    assert type_name(int) == "int"
    assert type_name(float) == "float"


def test_type_name_none_type():
    assert type_name(type(None)) == "None"


def test_type_name_list():
    assert type_name(list[str]) == "list[str]"


def test_type_name_dict():
    assert type_name(dict[str, int]) == "dict"


def test_type_name_union():
    result = type_name(str | None)
    assert "str" in result
    assert "None" in result


def test_type_name_optional():
    from typing import Optional

    result = type_name(Optional[int])  # noqa: UP045
    assert "int" in result
    assert "None" in result


def test_parse_dataset_name_local():
    assert parse_dataset_name("my_dataset") == (None, None, "my_dataset")


def test_parse_dataset_name_dot_separated():
    assert parse_dataset_name("ns.proj.name") == ("ns", "proj", "name")


def test_parse_dataset_name_slash_separated():
    assert parse_dataset_name("ns/proj/name") == ("ns", "proj", "name")


def test_render_index_local_datasets():
    plan = {
        "db_last_updated": "2024-01-01T00:00:00Z",
        "datasets": [
            {
                "name": "test_ds",
                "source": "local",
                "file_path": "datasets/test_ds",
            },
        ],
        "buckets": [],
    }
    result = render_index(plan)
    assert "db_last_updated: 2024-01-01T00:00:00Z" in result
    assert "## Datasets" in result
    assert "test_ds" in result
    assert "| Name | Updated | Records | Dependencies | Summary |" in result
    # Removed columns
    assert "| Last Ver |" not in result
    assert "| # Vers |" not in result
    assert "| Count |" not in result
    assert "| Scope |" not in result
    assert "| Parents |" not in result
    assert "## Buckets" not in result


def test_render_index_empty_plan():
    result = render_index({"datasets": [], "buckets": []})
    assert "generated:" in result
    assert "## Datasets" not in result
    assert "## Buckets" not in result


def test_render_index_frontmatter_counts():
    plan = {
        "datasets": [
            {"name": "a", "source": "local", "file_path": "datasets/a"},
            {"name": "b.ns.proj", "source": "studio", "file_path": "datasets/b"},
        ],
        "buckets": [],
    }
    result = render_index(plan)
    assert "datasets: 2" in result


def test_render_index_studio_namespace_subsections():
    plan = {
        "datasets": [
            {
                "name": "ns.proj.ds_a",
                "source": "studio",
                "file_path": "datasets/ns/proj/ds_a",
            },
            {
                "name": "ns.proj.ds_b",
                "source": "studio",
                "file_path": "datasets/ns/proj/ds_b",
            },
            {
                "name": "other.team.ds_c",
                "source": "studio",
                "file_path": "datasets/other/team/ds_c",
            },
        ],
        "buckets": [],
    }
    result = render_index(plan)
    assert "## Studio" in result
    assert "### ns.proj" in result
    assert "### other.team" in result
    # Namespace stripped from name column
    assert "| [ds_a](" in result
    assert "| [ds_b](" in result
    assert "| [ds_c](" in result
    # Full qualified name should NOT appear in table cells
    assert "ns.proj.ds_a" not in result.split("### ns.proj")[1].split("###")[0]
    # Namespaces ordered alphabetically
    ns_proj_pos = result.index("### ns.proj")
    other_team_pos = result.index("### other.team")
    assert ns_proj_pos < other_team_pos


def test_render_index_mixed_local_and_studio():
    plan = {
        "datasets": [
            {
                "name": "local_ds",
                "source": "local",
                "file_path": "datasets/local_ds",
            },
            {
                "name": "ns.proj.studio_ds",
                "source": "studio",
                "file_path": "datasets/ns/proj/studio_ds",
            },
        ],
        "buckets": [],
    }
    result = render_index(plan)
    assert "## Datasets" in result
    assert "## Local" not in result
    assert "## Studio" in result
    assert "### ns.proj" in result


def test_render_index_all_metadata_from_md(tmp_path, monkeypatch):
    import render_index as ri

    monkeypatch.setattr(ri, "BASE_DIR", str(tmp_path))
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    (ds_dir / "my_ds.md").write_text(
        "---\nname: my_ds\nlast_version: 3.0.0\n"
        "records: 12000\nupdated: 2025-04-01T10:00:00Z\n"
        "known_versions: [1.0.0, 2.0.0, 3.0.0]\n---\n\n"
        "# my_ds\n\n"
        "Image metadata with EXIF and GPS for 12k photos.\n\n"
        "## Dependencies\n\n"
        "- raw_images\n"
        "- labels\n\n"
        "## Schema\n"
    )
    plan = {
        "datasets": [
            {
                "name": "my_ds",
                "source": "local",
                "file_path": "datasets/my_ds",
            },
        ],
        "buckets": [],
    }
    result = ri.render_index(plan)
    # Description from md body
    assert "Image metadata with EXIF and GPS for 12k photos." in result
    # Updated and records from frontmatter
    assert "2025-04-01" in result
    assert "12000" in result
    # Dependencies from the md body
    assert "raw_images" in result
    assert "labels" in result


def test_render_index_escapes_pipe_in_table_cell(tmp_path, monkeypatch):
    import render_index as ri

    monkeypatch.setattr(ri, "BASE_DIR", str(tmp_path))
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    (ds_dir / "piped.md").write_text(
        "---\nname: piped\n---\n\n"
        "# piped\n\n"
        "Columns a | b | c split by pipes.\n\n"
        "## Dependencies\n\n"
        "- a | b\n\n"
        "## Schema\n"
    )
    plan = {
        "datasets": [
            {"name": "piped", "source": "local", "file_path": "datasets/piped"},
        ],
        "buckets": [],
    }
    result = ri.render_index(plan)
    # Pipes in description and parents are escaped so they don't break columns.
    assert "Columns a \\| b \\| c split by pipes." in result
    assert "Columns a | b | c" not in result
    assert "a \\| b" in result


def test_dataset_summary_from_chain(test_session, monkeypatch):
    import summary

    import datachain as dc
    from datachain.lib.file import File

    n = 25
    chain = dc.read_values(
        file=[
            File(source="s3://bucket", path=f"f{i}.jpg", size=(i + 1) * 100)
            for i in range(n)
        ],
        score=[float(i) if i % 5 != 0 else None for i in range(n)],
        created=[datetime(2025, 1, (i % 28) + 1, tzinfo=UTC) for i in range(n)],
        flag=[None if i == 0 else (i % 2 == 0) for i in range(n)],
        label=["cat" if i < 15 else "dog" for i in range(n)],
        uid=[f"id-{i:04d}" for i in range(n)],
        all_null_str=[None for _ in range(n)],
        tags=[None if i == 0 else ["t"] * (i % 4) for i in range(n)],
        output={
            "file": File,
            "score": float | None,
            "created": datetime,
            "flag": bool | None,
            "label": str,
            "uid": str,
            "all_null_str": str | None,
            "tags": list[str] | None,
        },
        session=test_session,
    )

    fetched_cols: list[str] = []
    orig_fetch = summary._fetch_column_values

    def spy_fetch(working, col_paths):
        fetched_cols.extend(col_paths)
        return orig_fetch(working, col_paths)

    monkeypatch.setattr(summary, "_fetch_column_values", spy_fetch)
    snap = summary.dataset_summary_from_chain(chain)
    assert snap["warnings"] == []
    assert snap["total_rows"] == n
    assert snap["sampled"] is False

    # SQL-pushed categories skip Python fetches; file.size is fetched for p50.
    assert not ({"flag", "uid", "all_null_str", "created"} & set(fetched_cols))
    assert {"score", "file.size", "label", "tags"} <= set(fetched_cols)

    cols = snap["columns"]
    assert cols["score"]["stats"]["min"] == 1.0
    assert cols["score"]["stats"]["max"] == float(n - 1)
    assert cols["score"]["stats"]["null_pct"] == 20.0
    assert cols["file.size"]["stats"] == {
        "min": 100,
        "max": n * 100,
        "p50": 1300,
        "sum": sum((i + 1) * 100 for i in range(n)),
        "null_pct": 0.0,
    }
    assert "p50=" in cols["file.size"]["line"]
    assert "2025-01-01" in cols["created"]["stats"]["min"]
    assert "2025-01-25" in cols["created"]["stats"]["max"]
    assert cols["flag"]["stats"] == {"true_pct": 50.0, "null_pct": 4.0}
    assert cols["label"]["category"] == "string_low_card"
    assert cols["label"]["stats"]["unique_count"] == 2
    assert cols["uid"]["category"] == "string_high_card"
    assert cols["uid"]["stats"]["unique_count"] == n
    assert cols["uid"]["stats"]["avg_len"] == 7.0
    assert cols["all_null_str"]["stats"]["null_pct"] == 100.0
    assert cols["tags"]["stats"]["len_min"] == 0
    assert cols["tags"]["stats"]["len_max"] == 3
    # ClickHouse Array columns are non-nullable (None round-trips as []),
    # while SQLite and DuckDB preserve SQL NULL for Optional[list[str]].
    expected_tags_null_pct = (
        0.0 if test_session.catalog.warehouse.db.dialect.name == "clickhouse" else 4.0
    )
    assert cols["tags"]["stats"]["null_pct"] == expected_tags_null_pct


def test_dataset_summary_sampled_preserves_full_file_size_and_p50(
    test_session, monkeypatch
):
    import summary

    import datachain as dc
    from datachain.lib.file import File

    monkeypatch.setattr(summary, "SAMPLE_THRESHOLD", 10)
    monkeypatch.setattr(summary, "SAMPLE_SIZE", 5)

    chain = dc.read_values(
        file=[File(source="s3://b", path=f"f{i}.bin", size=1000) for i in range(20)],
        output={"file": File},
        session=test_session,
    )
    snap = summary.dataset_summary_from_chain(chain)
    assert snap["warnings"] == []
    assert snap["sampled"] is True
    assert snap["total_rows"] == 20
    assert snap["columns"]["file.size"]["stats"]["sum"] == 20_000
    assert snap["columns"]["file.size"]["stats"]["p50"] == 1000


def test_dataset_summary_edge_cases_and_partial_agg_fallback(test_session, monkeypatch):
    import math

    import summary

    import datachain as dc
    from datachain.lib.file import File
    from datachain.lib.utils import DataChainColumnError

    empty = dc.read_values(score=[1.0], session=test_session).filter(dc.C("score") < 0)
    empty_snap = summary.dataset_summary_from_chain(empty)
    assert empty_snap["total_rows"] == 0
    assert empty_snap["columns"] == {}
    assert empty_snap["warnings"] == []

    chain = dc.read_values(
        c0_min=[1.0, 2.0],
        _dc_s0_min=[3.0, 4.0],
        all_nan=[float("nan"), float("nan")],
        opt_file=[File(source="s3://b", path="a.txt", size=512), None],
        output={
            "c0_min": float,
            "_dc_s0_min": float,
            "all_nan": float,
            "opt_file": File | None,
        },
        session=test_session,
    )
    snap = summary.dataset_summary_from_chain(chain)
    assert snap["warnings"] == []
    assert snap["columns"]["c0_min"]["stats"]["min"] == 1.0
    assert snap["columns"]["_dc_s0_min"]["stats"]["max"] == 4.0
    assert snap["columns"]["all_nan"]["line"] == ""
    assert snap["columns"]["opt_file.size"]["category"] == "file_size"
    assert snap["columns"]["opt_file.size"]["stats"]["sum"] == 512
    assert snap["columns"]["opt_file.size"]["stats"]["p50"] == 512
    assert snap["columns"]["opt_file.size"]["stats"]["null_pct"] == 50.0
    assert summary._sig(float("nan")) == "nan"
    assert summary._sig(math.inf) == "inf"

    # A failing column aggregate falls back per column without losing other SQL stats.
    orig_run = summary._run_agg_batch

    def flaky_run(working, col_specs):
        if any(col == "c0_min" for col, _ in col_specs):
            raise DataChainColumnError("c0_min", "unsupported")
        return orig_run(working, col_specs)

    monkeypatch.setattr(summary, "_run_agg_batch", flaky_run)
    partial_snap = summary.dataset_summary_from_chain(chain)
    assert any("c0_min" in w for w in partial_snap["warnings"])
    assert partial_snap["columns"]["_dc_s0_min"]["stats"]["max"] == 4.0
    assert partial_snap["columns"]["c0_min"]["stats"]["min"] == 1.0


def test_bucket_scan_metadata_and_stratified_sampling(test_session, tmp_path):
    import bucket_scan
    import pyarrow as pa
    import pyarrow.parquet as pq

    import datachain as dc

    (tmp_path / "empty.txt").write_bytes(b"")
    for i in range(6):
        (tmp_path / f"doc_{i}.txt").write_text(f"hello {i}")
    (tmp_path / "PHOTO.JPG").write_bytes(b"\x00" * 16)
    (tmp_path / "README").write_text("no ext")
    sub = tmp_path / "nested"
    sub.mkdir()
    pq.write_table(
        pa.table({"id": [1, 2, 3], "label": ["a", "b", "c"]}), sub / "data.parquet"
    )

    chain = dc.read_storage(tmp_path.as_uri(), session=test_session)
    snap = bucket_scan.compute_bucket_metadata(
        chain, f"file://{tmp_path}/", is_anon=False, sampled=True
    )

    ext_map = {e["ext"]: e for e in snap["extensions"]}
    assert ext_map[".txt"]["count"] == 7
    assert ext_map[".JPG"]["count"] == 1
    assert ext_map[".parquet"]["count"] == 1
    assert ext_map[""]["count"] == 1

    dir_map = {d["path"]: d for d in snap["directories"]}
    assert dir_map[""]["files"] == 9
    assert dir_map["nested/"]["files"] == 1
    assert dir_map["nested/"]["depth"] == 1

    assert snap["total_files"] == 10
    assert snap["total_size_bytes"] == sum(e["total_bytes"] for e in snap["extensions"])
    assert snap["max_depth"] == 1
    assert snap["size_distribution"]["min_bytes"] == 0
    assert snap["size_distribution"]["empty_count"] == 1
    assert "median_bytes" in snap["size_distribution"]
    assert snap["time_range"]["oldest"] <= snap["time_range"]["newest"]

    assert len(snap["samples"][".txt"]["files"]) == bucket_scan.SAMPLES_PER_EXT
    assert snap["samples"][".parquet"]["files"][0]["columns"] == ["id", "label"]
    assert snap["samples"][".parquet"]["files"][0]["row_count"] == 3
    assert "" not in snap["samples"]

    empty_snap = bucket_scan.compute_bucket_metadata(
        chain.filter(dc.C("file.size") < 0),
        f"file://{tmp_path}/",
        is_anon=False,
        sampled=True,
    )
    assert empty_snap["total_files"] == 0
    assert empty_snap["total_size_bytes"] == 0
    assert empty_snap["size_distribution"] is None
    assert empty_snap["time_range"] is None
    assert empty_snap["samples"] == {}


def test_bucket_scan_parquet_footer_range_read(test_session, tmp_path, monkeypatch):
    import bucket_scan
    import pyarrow as pa
    import pyarrow.parquet as pq

    import datachain as dc
    from datachain.lib.file import File

    pq.write_table(pa.table({"x": [10, 20], "y": ["u", "v"]}), tmp_path / "t.parquet")
    file_obj = dc.read_storage(tmp_path.as_uri(), session=test_session).to_values(
        "file"
    )[0]

    open_calls: list[int | None] = []
    orig_open = File.open

    def spy_open(self, mode="rb", *, block_size=None, **kwargs):
        open_calls.append(block_size)
        return orig_open(self, mode, block_size=block_size, **kwargs)

    monkeypatch.setattr(File, "open", spy_open)
    monkeypatch.setattr(
        File, "read", lambda *a, **kw: pytest.fail("should range-read via open()")
    )

    info: dict = {}
    bucket_scan._enrich_structured(file_obj, "PARQUET", info)
    assert open_calls == [0]
    assert info == {"columns": ["x", "y"], "row_count": 2}


def test_bucket_scan_propagates_timeout_and_totals_error(
    test_session, tmp_path, monkeypatch
):
    import bucket_scan

    import datachain as dc
    from datachain.lib.file import File

    (tmp_path / "a.txt").write_text("hello")
    chain = dc.read_storage(tmp_path.as_uri(), session=test_session)

    class _BoomChain:
        def __init__(self, exc):
            self._exc = exc

        def mutate(self, **kwargs):
            return self

        def filter(self, *args):
            return self

        def sample(self, *args, **kwargs):
            return self

        def group_by(self, **kwargs):
            return self

        def to_list(self, *cols):
            raise self._exc

        def to_iter(self, *cols):
            raise self._exc

    with pytest.raises(RuntimeError, match="db down"):
        bucket_scan.compute_bucket_metadata(
            _BoomChain(RuntimeError("db down")),
            f"file://{tmp_path}/",
            is_anon=False,
            sampled=True,
        )

    timeout_chain = _BoomChain(bucket_scan.ScanTimeoutError())
    with pytest.raises(bucket_scan.ScanTimeoutError):
        bucket_scan.compute_extensions(timeout_chain)
    with pytest.raises(bucket_scan.ScanTimeoutError):
        bucket_scan.compute_directories(timeout_chain)
    with pytest.raises(bucket_scan.ScanTimeoutError):
        bucket_scan.sample_files(
            timeout_chain,
            [
                {
                    "ext": ".txt",
                    "count": 1,
                    "total_bytes": 5,
                    "pct_count": 100.0,
                    "pct_bytes": 100.0,
                }
            ],
        )

    file_obj = chain.to_values("file")[0]

    def _timeout_read(self, *args, **kwargs):
        raise bucket_scan.ScanTimeoutError

    monkeypatch.setattr(File, "read_text", _timeout_read)
    with pytest.raises(bucket_scan.ScanTimeoutError):
        bucket_scan._enrich_sample(file_obj, "txt", "text", {})
