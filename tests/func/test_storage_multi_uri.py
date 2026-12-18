from collections import Counter

import datachain as dc
from datachain.client.local import FileClient
from datachain.lib.listing import parse_listing_uri


def test_brace_range_and_explicit_uris_produce_the_same_files(test_session, tmp_path):
    uris = []
    for i in range(1, 33):
        folder = tmp_path / f"{i:02d}"
        folder.mkdir()
        (folder / f"{i}.txt").write_text(str(i))
        uris.append(f"{folder}/")
    brace = f"{tmp_path}/{{01..32}}/"
    expected = {f"{i}.txt": len(str(i)) for i in range(1, 33)}
    for sources in (uris, brace):
        rows = dc.list_storage(sources, session=test_session).to_list()
        assert sorted((r.path, r.size) for r in rows) == sorted(expected.items())

    chain = dc.read_storage(brace, session=test_session)
    selected = chain.filter(dc.C("file.path").glob("*1.txt") & (dc.C("file.size") == 2))
    assert sorted(selected.to_iter("file.path", "file.size")) == [
        ("11.txt", 2),
        ("21.txt", 2),
        ("31.txt", 2),
    ]
    assert sorted(chain.to_iter("file.path", "file.size")) == sorted(expected.items())


def test_mixed_cached_and_cold_prefixes_refresh_independently(
    test_session, tmp_path, monkeypatch
):
    uris = []
    for name in ("a", "b", "c"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / name).touch()
        uris.append(f"{folder}/")
    dc.read_storage(uris[0], session=test_session).count()
    (tmp_path / "a" / "new").touch()

    scans = Counter()
    scandir = FileClient.scandir

    def counted(self, *args, **kwargs):
        scans[self.name.rsplit("/", 1)[-1]] += 1
        return scandir(self, *args, **kwargs)

    monkeypatch.setattr(FileClient, "scandir", counted)
    chain = dc.read_storage(uris, session=test_session)
    assert sorted(chain.to_values("file.path")) == ["a", "b", "c"]
    assert scans == {"b": 1, "c": 1}

    refreshed = dc.read_storage(uris, update=True, session=test_session)
    assert sorted(refreshed.to_values("file.path")) == ["a", "b", "c", "new"]
    assert scans == {"a": 1, "b": 2, "c": 2}
    for uri, version in zip(uris, ["2.0.0", "1.0.0", "1.0.0"], strict=True):
        name, *_ = parse_listing_uri(uri)
        dataset = test_session.catalog.get_dataset(name, versions=None)
        assert dataset.latest_version == version
