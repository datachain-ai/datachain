import io
import json
import os
from collections.abc import Sequence
from typing import Any

import pytest
from mcap.writer import CompressionType, IndexType
from mcap.writer import Writer as McapWriter

import datachain as dc
from datachain import checks, evals
from datachain.lib.mcap import McapEpisodeMeta, McapFile, McapSlice, McapSummary
from datachain.lib.model_store import BUILTIN_MODELS

T0 = 1_700_000_000_000_000_000
SEC = 1_000_000_000
NO_SUMMARY_OPTS: dict = {
    "index_types": IndexType.NONE,
    "repeat_channels": False,
    "repeat_schemas": False,
    "use_statistics": False,
    "use_summary_offsets": False,
}


def build_mcap(
    *,
    a_times: Sequence[int] | None = None,
    b_times: Sequence[int] | None = None,
    finish: bool = True,
    metadata: Sequence[tuple[str, dict[str, str]]] = (),
    payload_size: int = 16,
    **writer_options,
) -> bytes:
    a_ts = [T0 + i * SEC for i in range(6)] if a_times is None else list(a_times)
    b_ts = [T0 + i * 2 * SEC for i in range(3)] if b_times is None else list(b_times)
    buf = io.BytesIO()
    w = McapWriter(
        buf, chunk_size=writer_options.pop("chunk_size", 64), **writer_options
    )
    w.start()
    for name, data in metadata:
        w.add_metadata(name, data)
    schema = w.register_schema("A", "jsonschema", b"{}")
    a = w.register_channel("/a", "json", schema)
    b = w.register_channel("/b", "raw", 0)
    msgs = [(t, a, (b"a%d" % i).ljust(payload_size, b".")) for i, t in enumerate(a_ts)]
    msgs += [(t, b, (b"b%d" % i).ljust(payload_size, b".")) for i, t in enumerate(b_ts)]
    for t, ch, payload in sorted(msgs):
        w.add_message(ch, log_time=t, data=payload, publish_time=t + 1)
    if finish:
        w.finish()
    return buf.getvalue()


def ep(start_s: int = 0, end_s: int = 6, **fields: Any) -> dict[str, Any]:
    return {
        "start_log_time_ns": T0 + start_s * SEC,
        "end_log_time_ns": T0 + end_s * SEC,
        **fields,
    }


def write_sidecar(
    path,
    episodes: Sequence[dict[str, Any]],
    *,
    schema: str | None = "eval_sidecar_v1",
    time_basis: str | None = "log_time",
) -> None:
    payload: dict[str, Any] = {"episodes": list(episodes)}
    if schema is not None:
        payload["schema"] = schema
    if time_basis is not None:
        payload["time_basis"] = time_basis
    path.write_text(json.dumps(payload))


def test_mcap_episode_meta_export_and_model_store(tmp_dir, test_session):
    assert dc.McapEpisodeMeta is McapEpisodeMeta
    assert BUILTIN_MODELS["McapEpisodeMeta"] == "datachain.lib.mcap"

    ep_meta = McapEpisodeMeta(
        episode_seq=0,
        start_log_time_ns=T0,
        end_log_time_ns=T0 + 3 * SEC,
        topic_counts={"/a": 3, "/b": 2},
        task="pick_cube",
        policy_checkpoint="ckpt-100",
        success=True,
        reward=1.0,
        n_steps=90,
        safety_events=[],
    )
    (tmp_dir / "ep.mcap").write_bytes(build_mcap())
    write_sidecar(tmp_dir / "ep.json", [ep_meta.model_dump()])

    dc.read_mcap(tmp_dir.as_uri(), meta="{stem}.json", session=test_session).save(
        "mcap_ep_meta_roundtrip"
    )
    rows = dc.read_dataset("mcap_ep_meta_roundtrip", session=test_session).to_list(
        "meta", "outcome", "issues"
    )
    assert rows == [(ep_meta, evals.Outcome(status="success"), [])]


def test_read_mcap_single_episode_default_and_multi_path(tmp_dir, test_session):
    dir_a = tmp_dir / "camp_a"
    dir_b = tmp_dir / "camp_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "ep1.mcap").write_bytes(build_mcap())
    (dir_b / "ep2.mcap").write_bytes(build_mcap())

    chain = dc.read_mcap((dir_a.as_uri(), dir_b.as_uri()), session=test_session)
    assert set(chain.schema) == {
        "uid",
        "source_name",
        "task",
        "mcap",
        "summary",
        "meta",
        "outcome",
        "issues",
    }

    rows = chain.order_by("uid").to_list(
        "uid", "source_name", "task", "mcap", "summary", "meta", "outcome", "issues"
    )
    assert len(rows) == 2
    uids = [r[0] for r in rows]
    assert uids[0].endswith("/ep1.mcap")
    assert uids[1].endswith("/ep2.mcap")
    assert [r[1] for r in rows] == ["camp_a", "camp_b"]
    assert [r[2] for r in rows] == [None, None]
    assert all(type(r[3]) is McapSlice for r in rows)
    assert all(isinstance(r[4], McapSummary) and r[4].messages == 9 for r in rows)
    assert all(r[5] is None for r in rows)
    assert all(r[6] == evals.Outcome(status="incomplete") for r in rows)
    assert all(r[7] == [] for r in rows)

    assert (
        dc.read_mcap((dir_a.as_uri(), dir_b.as_uri()), session=test_session)
        .order_by("uid")
        .to_values("uid")
        == uids
    )

    bare_rows = (
        dc.read_mcap([str(dir_a), str(dir_b)], session=test_session)
        .order_by("uid")
        .to_list("source_name", "mcap")
    )
    assert [(src, m.mcap.path) for src, m in bare_rows] == [
        ("camp_a", "ep1.mcap"),
        ("camp_b", "ep2.mcap"),
    ]


def test_read_mcap_native_metadata_multi_episode(tmp_dir, test_session):
    native_meta = [
        (
            "eval_episode_v1",
            {
                "episode_seq": "0",
                "start_log_time_ns": str(T0),
                "end_log_time_ns": str(T0 + 3 * SEC),
                "topic_counts": json.dumps({"/a": 3, "/b": 2}),
                "task": "pick",
                "policy_checkpoint": "ckpt-1",
                "success": "true",
                "reward": "1.0",
                "n_steps": "30",
            },
        ),
        (
            "eval_episode_v1",
            {
                "episode_seq": "1",
                "start_log_time_ns": str(T0 + 3 * SEC),
                "end_log_time_ns": str(T0 + 6 * SEC),
                "topic_counts": json.dumps({"/a": 3, "/b": 1}),
                "task": "place",
                "policy_checkpoint": "ckpt-1",
                "success": "false",
                "reward": "0.0",
                "n_steps": "25",
                "safety_events": json.dumps(["collision"]),
            },
        ),
    ]
    (tmp_dir / "multi.mcap").write_bytes(build_mcap(metadata=native_meta))

    rows = (
        dc.read_mcap(tmp_dir.as_uri(), session=test_session)
        .order_by("meta.episode_seq")
        .to_list("uid", "task", "mcap", "summary", "meta", "outcome", "issues")
    )
    assert len(rows) == 2
    assert rows[0][0].endswith("/multi.mcap:ep:0")
    assert rows[1][0].endswith("/multi.mcap:ep:1")
    assert [r[1] for r in rows] == ["pick", "place"]
    assert all(type(r[2]) is McapSlice for r in rows)
    assert (rows[0][2].start, rows[0][2].end) == (T0, T0 + 3 * SEC)
    assert (rows[1][2].start, rows[1][2].end) == (T0 + 3 * SEC, T0 + 6 * SEC)

    ep0_msgs = list(rows[0][2].messages())
    ep1_msgs = list(rows[1][2].messages())
    assert len(ep0_msgs) == 5
    assert len(ep1_msgs) == 4
    assert all(T0 <= m.log_time < T0 + 3 * SEC for m in ep0_msgs)
    assert all(T0 + 3 * SEC <= m.log_time < T0 + 6 * SEC for m in ep1_msgs)
    assert all(r[3].messages == 9 for r in rows)
    assert rows[0][4] == McapEpisodeMeta(
        episode_seq=0,
        start_log_time_ns=T0,
        end_log_time_ns=T0 + 3 * SEC,
        topic_counts={"/a": 3, "/b": 2},
        task="pick",
        policy_checkpoint="ckpt-1",
        success=True,
        reward=1.0,
        n_steps=30,
        safety_events=[],
    )
    assert rows[0][5] == evals.Outcome(status="success")
    assert rows[1][5] == evals.Outcome(
        status="failure", cause="safety.collision", detail="collision"
    )
    assert rows[0][6] == [] and rows[1][6] == []


def test_read_mcap_sidecar_v1_multi_episode(tmp_dir, test_session):
    sub = tmp_dir / "nested"
    sub.mkdir()
    (sub / "rollout.mcap").write_bytes(build_mcap())
    write_sidecar(
        sub / "rollout.json",
        [
            ep(
                0,
                3,
                episode_seq=0,
                topic_counts={"/a": 3, "/b": 2},
                task="grasp",
                success=True,
                reward=1.0,
                n_steps=10,
            ),
            ep(
                3,
                6,
                episode_seq=1,
                topic_counts={"/a": 3, "/b": 1},
                task="drop",
                success=False,
                reward=0.0,
                n_steps=12,
            ),
        ],
    )

    rows = (
        dc.read_mcap(tmp_dir.as_uri(), meta="{stem}.json", session=test_session)
        .order_by("meta.episode_seq")
        .to_list("uid", "task", "mcap", "outcome", "issues")
    )
    assert len(rows) == 2
    assert rows[0][0].endswith("/nested/rollout.mcap:ep:0")
    assert rows[1][0].endswith("/nested/rollout.mcap:ep:1")
    assert [r[1] for r in rows] == ["grasp", "drop"]
    assert all(type(r[2]) is McapSlice for r in rows)
    assert len(list(rows[0][2].messages())) == 5
    assert len(list(rows[1][2].messages())) == 4
    assert rows[0][3] == evals.Outcome(status="success")
    assert rows[1][3] == evals.Outcome(status="failure", cause="task.failed")
    assert rows[0][4] == [] and rows[1][4] == []


def test_read_mcap_native_metadata_takes_precedence_over_sidecar(
    tmp_dir, test_session, mocker
):
    native_meta = [
        (
            "eval_episode_v1",
            {
                "episode_seq": "0",
                "start_log_time_ns": str(T0),
                "end_log_time_ns": str(T0 + 6 * SEC),
                "task": "from_native",
                "success": "true",
            },
        )
    ]
    (tmp_dir / "both.mcap").write_bytes(build_mcap(metadata=native_meta))
    write_sidecar(
        tmp_dir / "both.json",
        [ep(episode_seq=99, task="from_sidecar", success=False)],
    )

    client_cls = type(test_session.catalog.get_client(tmp_dir.as_uri()))
    spy = mocker.spy(client_cls, "open_object")

    [(task, meta, outcome, issues)] = dc.read_mcap(
        tmp_dir.as_uri(), meta="{stem}.json", session=test_session
    ).to_list("task", "meta", "outcome", "issues")
    assert task == "from_native"
    assert meta.episode_seq == 0
    assert outcome == evals.Outcome(status="success")
    assert issues == []
    # Sidecar JSON must not be opened when native metadata is present.
    opened_paths = [call.args[1].path for call in spy.call_args_list]
    assert any(p.endswith("both.mcap") for p in opened_paths)
    assert all(not p.endswith(".json") for p in opened_paths)


def test_read_mcap_no_summary_emits_issue_and_zero_payload_bytes(
    tmp_dir, test_session, mocker
):
    raw = build_mcap(
        **NO_SUMMARY_OPTS,
        payload_size=32 * 1024,
        chunk_size=64 * 1024,
        compression=CompressionType.NONE,
    )
    assert len(raw) > 100_000
    (tmp_dir / "nosum.mcap").write_bytes(raw)

    client_cls = type(test_session.catalog.get_client(tmp_dir.as_uri()))
    orig_open = client_cls.open_object
    mcap_bytes_read: list[int] = []

    def counting_open(self, file_obj, *args, **kwargs):
        f = orig_open(self, file_obj, *args, **kwargs)
        if file_obj.path.endswith(".mcap"):
            idx = len(mcap_bytes_read)
            mcap_bytes_read.append(0)
            orig_read = f.read

            def read(n=-1):
                data = orig_read(n)
                mcap_bytes_read[idx] += len(data)
                return data

            f.read = read
        return f

    mocker.patch.object(client_cls, "open_object", counting_open)

    [(mcap, summary, meta, outcome, issues)] = dc.read_mcap(
        tmp_dir.as_uri(), session=test_session
    ).to_list("mcap", "summary", "meta", "outcome", "issues")
    assert type(mcap) is McapSlice
    assert (mcap.start, mcap.end) == (0, 0)
    assert summary is None
    assert meta is None
    assert outcome == evals.Outcome(
        status="error",
        cause="data.no_summary",
        detail="MCAP file has no complete summary",
    )
    assert [i.kind for i in issues] == ["no_summary"]
    assert mcap_bytes_read and all(n < len(raw) // 2 for n in mcap_bytes_read)


def test_read_mcap_allow_full_scan(tmp_dir, test_session):
    nosum_dir = tmp_dir / "nosum"
    unfin_dir = tmp_dir / "unfin"
    nosum_dir.mkdir()
    unfin_dir.mkdir()
    (nosum_dir / "nosum.mcap").write_bytes(build_mcap(**NO_SUMMARY_OPTS))

    native_meta = [
        (
            "eval_episode_v1",
            {
                "episode_seq": "0",
                "start_log_time_ns": str(T0),
                "end_log_time_ns": str(T0 + 6 * SEC),
                "task": "recovered",
                "success": "true",
            },
        )
    ]
    (unfin_dir / "unfin.mcap").write_bytes(
        build_mcap(finish=False, metadata=native_meta)
    )

    [(mcap, summary)] = dc.read_mcap(
        nosum_dir.as_uri(), session=test_session, allow_full_scan=True
    ).to_list("mcap", "summary")
    assert type(mcap) is McapSlice and type(mcap.mcap) is McapFile
    assert (summary.messages, summary.start, summary.end, summary.duration) == (
        9,
        T0,
        T0 + 5 * SEC,
        5.0,
    )
    assert dc.read_mcap(
        nosum_dir.as_uri(), topics="/b", session=test_session, allow_full_scan=True
    ).to_values("summary.messages") == [3]

    slices = (
        dc.read_mcap(
            nosum_dir.as_uri(), duration=3, session=test_session, allow_full_scan=True
        )
        .order_by("mcap.start")
        .to_values("mcap")
    )
    assert len(slices) == 2
    assert all(type(s) is McapSlice for s in slices)
    assert sum(len(list(s.messages())) for s in slices) == 9

    [(task, rec_summary, meta, outcome, issues)] = dc.read_mcap(
        unfin_dir.as_uri(), allow_full_scan=True, session=test_session
    ).to_list("task", "summary", "meta", "outcome", "issues")
    assert task == "recovered"
    assert rec_summary is not None and rec_summary.messages > 0
    assert meta is not None and meta.task == "recovered"
    assert outcome == evals.Outcome(status="success")
    assert issues == []


def test_read_mcap_duration_slicing_and_no_summary_lossless(tmp_dir, test_session):
    (tmp_dir / "ok.mcap").write_bytes(build_mcap())
    (tmp_dir / "nosum.mcap").write_bytes(build_mcap(**NO_SUMMARY_OPTS))

    rows = (
        dc.read_mcap(tmp_dir.as_uri(), duration=3, session=test_session)
        .order_by("uid")
        .to_list("uid", "mcap", "summary", "outcome", "issues")
    )
    assert len(rows) == 3
    nosum_rows = [r for r in rows if r[2] is None]
    ok_rows = [r for r in rows if r[2] is not None]
    assert len(nosum_rows) == 1
    assert [i.kind for i in nosum_rows[0][4]] == ["no_summary"]
    assert nosum_rows[0][3].status == "error"
    assert len(ok_rows) == 2
    assert all(type(r[1]) is McapSlice for r in ok_rows)
    assert sum(len(list(r[1].messages())) for r in ok_rows) == 9


def test_read_mcap_sidecar_error_handling_non_fatal(tmp_dir, test_session, mocker):
    (tmp_dir / "missing_sc.mcap").write_bytes(build_mcap())
    (tmp_dir / "bad_json.mcap").write_bytes(build_mcap())
    (tmp_dir / "bad_json.json").write_text("{not valid json")
    (tmp_dir / "bad_basis.mcap").write_bytes(build_mcap())
    write_sidecar(
        tmp_dir / "bad_basis.json",
        [ep(0, 1, episode_seq=0)],
        time_basis="header_stamp",
    )
    (tmp_dir / "read_err.mcap").write_bytes(build_mcap())
    (tmp_dir / "read_err.json").write_text("{}")

    orig_read_bytes = dc.File.read_bytes

    def fail_read_err(self):
        if self.path.endswith("read_err.json"):
            raise PermissionError("access denied")
        return orig_read_bytes(self)

    mocker.patch.object(dc.File, "read_bytes", fail_read_err)

    rows = (
        dc.read_mcap(tmp_dir.as_uri(), meta="{stem}.json", session=test_session)
        .order_by("mcap.mcap.path")
        .to_list("mcap", "issues")
    )
    by_path = {m.mcap.path: [i.kind for i in issues] for m, issues in rows}
    assert by_path == {
        "bad_basis.mcap": ["unsupported_time_basis"],
        "bad_json.mcap": ["invalid_sidecar"],
        "missing_sc.mcap": ["missing_sidecar"],
        "read_err.mcap": ["sidecar_read_error"],
    }


def test_read_mcap_e2e_checks_sensors_with_meta_and_no_summary(tmp_dir, test_session):
    (tmp_dir / "nosum_multi.mcap").write_bytes(build_mcap(**NO_SUMMARY_OPTS))
    write_sidecar(
        tmp_dir / "nosum_multi.json",
        [
            ep(
                0,
                10,
                episode_seq=0,
                topic_counts={"/a": 100, "/b": 50},
                task="pick",
                success=True,
            ),
            ep(
                10,
                20,
                episode_seq=1,
                topic_counts={"/a": 100, "/b": 10},
                task="pick",
                success=False,
                safety_events=["camera_drop"],
            ),
        ],
    )

    chain = dc.read_mcap(
        tmp_dir.as_uri(), meta="{stem}.json", session=test_session
    ).map(
        sensors=checks.sensors(
            "summary",
            expect={"/a": 10.0, "/b": 5.0},
            tolerance=0.1,
            meta_col="meta",
        )
    )

    rows = chain.order_by("meta.episode_seq").to_list(
        "summary", "meta", "sensors", "outcome", "issues"
    )
    assert len(rows) == 2
    assert rows[0][0] is None and rows[1][0] is None
    assert [i.kind for i in rows[0][4]] == ["no_summary"]
    assert [i.kind for i in rows[1][4]] == ["no_summary"]
    assert rows[0][2].passed is True and rows[0][2].findings == []
    assert rows[1][2].passed is False
    assert [f.rule for f in rows[1][2].findings] == ["rate_out_of_tolerance"]
    assert [r[3] for r in rows] == [
        evals.Outcome(status="success"),
        evals.Outcome(
            status="failure", cause="safety.camera_drop", detail="camera_drop"
        ),
    ]
    causes = dict(
        chain.group_by(count=dc.func.count(), partition_by="outcome.cause").to_list(
            "outcome.cause", "count"
        )
    )
    assert causes["safety.camera_drop"] == 1


def test_read_mcap_delta_sidecar_modify_add_delete(tmp_dir, test_session):
    ds_name = "mcap_delta_sidecar_lifecycle"
    (tmp_dir / "ep1.mcap").write_bytes(build_mcap())
    (tmp_dir / "ep2.mcap").write_bytes(build_mcap())
    sc1 = tmp_dir / "ep1.json"
    sc2 = tmp_dir / "ep2.json"

    def _run(*cols: str):
        dc.read_mcap(
            tmp_dir.as_uri(), meta="{stem}.json", delta=True, session=test_session
        ).save(ds_name)
        return (
            dc.read_dataset(ds_name, session=test_session)
            .order_by("uid")
            .to_list(*cols)
        )

    write_sidecar(sc1, [ep(0, 3, episode_seq=0, task="v1", success=False)])
    rows1 = _run("uid", "task", "outcome", "issues")
    assert len(rows1) == 2
    assert rows1[0][1] == "v1" and rows1[0][2].status == "failure"
    assert [i.kind for i in rows1[1][3]] == ["missing_sidecar"]

    write_sidecar(
        sc1,
        [
            ep(0, 3, episode_seq=0, task="v2_a", success=True),
            ep(3, 6, episode_seq=1, task="v2_b", success=True),
        ],
    )
    st = sc1.stat()
    os.utime(sc1, (st.st_atime + 2, st.st_mtime + 2))
    write_sidecar(sc2, [ep(0, 6, episode_seq=0, task="ep2_new", success=True)])
    rows2 = _run("uid", "task", "outcome", "issues")
    assert [r[1] for r in rows2] == ["v2_a", "v2_b", "ep2_new"]
    assert all(r[2].status == "success" and r[3] == [] for r in rows2)

    sc2.unlink()
    rows3 = _run("uid", "task", "issues")
    assert len(rows3) == 3
    ep2_row = next(r for r in rows3 if "ep2.mcap" in r[0])
    assert ep2_row[1] is None
    assert [i.kind for i in ep2_row[2]] == ["missing_sidecar"]


def test_read_mcap_sidecar_cache_invalidates_on_overwrite(tmp_dir, test_session):
    (tmp_dir / "ep.mcap").write_bytes(build_mcap())
    sc = tmp_dir / "ep.json"
    write_sidecar(sc, [ep(0, 3, episode_seq=0, task="cached_v1")], time_basis=None)

    assert dc.read_mcap(
        tmp_dir.as_uri(),
        meta="{stem}.json",
        session=test_session,
        settings={"cache": True},
    ).to_values("task") == ["cached_v1"]

    write_sidecar(sc, [ep(0, 3, episode_seq=0, task="cached_v2")], time_basis=None)
    st = sc.stat()
    os.utime(sc, (st.st_atime + 2, st.st_mtime + 2))

    assert dc.read_mcap(
        tmp_dir.as_uri(),
        meta="{stem}.json",
        session=test_session,
        settings={"cache": True},
    ).to_values("task") == ["cached_v2"]


def test_read_mcap_single_open_and_corrupt_trailing_magic(
    tmp_dir, test_session, mocker
):
    raw_ok = build_mcap()
    (tmp_dir / "ok.mcap").write_bytes(raw_ok)
    (tmp_dir / "bad_tail.mcap").write_bytes(raw_ok[:-8] + b"\x00" * 8)

    client_cls = type(test_session.catalog.get_client(tmp_dir.as_uri()))
    spy = mocker.spy(client_cls, "open_object")

    rows = (
        dc.read_mcap(tmp_dir.as_uri(), session=test_session)
        .order_by("mcap.mcap.path")
        .to_list("mcap", "summary", "issues")
    )
    by_path = {m.mcap.path: (s, [i.kind for i in iss]) for m, s, iss in rows}
    assert by_path["ok.mcap"][0] is not None and by_path["ok.mcap"][1] == []
    assert by_path["bad_tail.mcap"] == (None, ["no_summary"])

    mcap_opens = [
        call.args[1].path
        for call in spy.call_args_list
        if call.args[1].path.endswith(".mcap")
    ]
    assert sorted(mcap_opens) == ["bad_tail.mcap", "ok.mcap"]


@pytest.mark.parametrize("use_sidecar", [False, True])
def test_read_mcap_multi_root_delta_add_and_delete(
    tmp_dir, test_session, mocker, use_sidecar
):
    dir_a = tmp_dir / "camp_a"
    dir_b = tmp_dir / "camp_b"
    dir_a.mkdir()
    dir_b.mkdir()
    meta_arg = "{stem}.json" if use_sidecar else None
    ds_name = f"mcap_multi_root_delta_{int(use_sidecar)}"

    def write_ep(directory, name: str, task: str) -> None:
        (directory / f"{name}.mcap").write_bytes(build_mcap())
        if use_sidecar:
            write_sidecar(
                directory / f"{name}.json",
                [ep(0, 3, episode_seq=0, task=task, success=True)],
                time_basis=None,
            )

    write_ep(dir_a, "ep1", "t1")
    write_ep(dir_b, "ep2", "t2")

    roots = [dir_a.as_uri(), dir_b.as_uri()]
    dc.read_mcap(roots, meta=meta_arg, delta=True, session=test_session).save(ds_name)
    assert dc.read_dataset(ds_name, session=test_session).count() == 2

    (dir_a / "ep1.mcap").unlink()
    if use_sidecar:
        (dir_a / "ep1.json").unlink()
    write_ep(dir_b, "ep3", "t3")

    client_cls = type(test_session.catalog.get_client(dir_b.as_uri()))
    spy = mocker.spy(client_cls, "open_object")

    dc.read_mcap(roots, meta=meta_arg, delta=True, session=test_session).save(ds_name)

    opened = [call.args[1].path for call in spy.call_args_list]
    assert any("ep3.mcap" in p for p in opened)
    assert all("ep2" not in p for p in opened)

    rows = (
        dc.read_dataset(ds_name, session=test_session)
        .order_by("uid")
        .to_list("uid", "source_name")
    )
    assert len(rows) == 2
    assert all(src == "camp_b" for _, src in rows)
    assert any("ep2.mcap" in u for u, _ in rows)
    assert any("ep3.mcap" in u for u, _ in rows)


def test_read_mcap_duplicate_and_implicit_episode_seq(tmp_dir, test_session):
    (tmp_dir / "dup.mcap").write_bytes(build_mcap())
    write_sidecar(
        tmp_dir / "dup.json",
        [
            ep(0, 2, episode_seq=1),
            # Omitted episode_seq must not collide with explicit 1
            ep(2, 4),
            ep(4, 6, episode_seq=1),
        ],
        time_basis=None,
    )

    rows = dc.read_mcap(
        tmp_dir.as_uri(), meta="{stem}.json", session=test_session
    ).to_list("uid", "meta", "issues")
    uids = [r[0] for r in rows]
    assert len(uids) == len(set(uids)) == 3
    assert sorted(r[1].episode_seq for r in rows) == [0, 1, 1]
    assert any("duplicate_episode_seq" in [i.kind for i in r[2]] for r in rows)


def test_read_mcap_safety_events_orthogonal_to_outcome(tmp_dir, test_session):
    (tmp_dir / "safe.mcap").write_bytes(build_mcap())
    write_sidecar(
        tmp_dir / "safe.json",
        [
            ep(
                0,
                1,
                episode_seq=0,
                status="success",
                success=True,
                safety_events=["collision"],
            ),
            ep(
                1,
                2,
                episode_seq=1,
                success=True,
                safety_events=["near_miss", "speed_limit"],
            ),
            ep(
                2,
                3,
                episode_seq=2,
                status="error",
                cause="infra.timeout",
                safety_events=["collision"],
            ),
            ep(3, 4, episode_seq=3, safety_events=["collision"]),
            ep(4, 5, episode_seq=4, success=False, safety_events=["collision"]),
        ],
        time_basis=None,
    )

    chain = dc.read_mcap(
        tmp_dir.as_uri(), meta="{stem}.json", session=test_session
    ).order_by("meta.episode_seq")
    rows = chain.to_list("meta", "outcome", "issues")
    assert len(rows) == 5

    expected = [
        (evals.Outcome(status="success"), ["collision"]),
        (evals.Outcome(status="success"), ["near_miss", "speed_limit"]),
        (evals.Outcome(status="error", cause="infra.timeout"), ["collision"]),
        (evals.Outcome(status="incomplete"), ["collision"]),
        (
            evals.Outcome(
                status="failure", cause="safety.collision", detail="collision"
            ),
            ["collision"],
        ),
    ]
    assert [(r[1], r[0].safety_events) for r in rows] == expected
    assert all(r[2] == [] for r in rows)

    success_with_safety = (
        chain.filter(dc.C("outcome.status") == "success")
        .order_by("meta.episode_seq")
        .to_list("meta.episode_seq", "meta.safety_events")
    )
    assert success_with_safety == [
        (0, ["collision"]),
        (1, ["near_miss", "speed_limit"]),
    ]


def test_read_mcap_numeric_overflow_and_invalid_bounds(tmp_dir, test_session):
    (tmp_dir / "bad_vals.mcap").write_bytes(build_mcap())
    # Use raw JSON string so 10**400 is serialized as a huge JSON integer.
    huge_int = "1" + "0" * 400
    (tmp_dir / "bad_vals.json").write_text(
        '{"schema":"eval_sidecar_v1","episodes":['
        f'{{"episode_seq":0,"start_log_time_ns":{T0},"end_log_time_ns":{T0 + SEC},'
        f'"reward":{huge_int}}},'
        '{"episode_seq":1,"start_log_time_ns":-2,"end_log_time_ns":-1},'
        f'{{"episode_seq":2,"start_log_time_ns":{T0},"end_log_time_ns":{T0}}},'
        f'{{"episode_seq":3,"start_log_time_ns":{T0},"end_log_time_ns":{1 << 63}}}'
        "]}"
    )

    [(meta, issues)] = dc.read_mcap(
        tmp_dir.as_uri(), meta="{stem}.json", session=test_session
    ).to_list("meta", "issues")
    assert meta is None
    assert len(issues) == 4
    assert all(i.kind == "invalid_sidecar" for i in issues)


def test_read_mcap_topics_filtering_and_diagnostic_row_preserved(tmp_dir, test_session):
    (tmp_dir / "clean.mcap").write_bytes(build_mcap())
    write_sidecar(
        tmp_dir / "clean.json",
        [ep(0, 3, episode_seq=0, topic_counts={"/a": 3})],
        time_basis=None,
    )
    [(uid, slc, meta, issues)] = dc.read_mcap(
        tmp_dir.as_uri(),
        topics="/absent",
        duration=1,
        meta="{stem}.json",
        session=test_session,
    ).to_list("uid", "mcap", "meta", "issues")
    assert uid.endswith("clean.mcap:ep:0")
    assert type(slc) is McapSlice
    assert list(slc.messages()) == []
    assert meta is not None and meta.episode_seq == 0
    assert issues == []

    assert (
        dc.read_mcap(
            tmp_dir.as_uri(), topics=[], duration=1, session=test_session
        ).count()
        == 0
    )

    (tmp_dir / "clean.json").write_text("{broken")
    [(err_issues,)] = dc.read_mcap(
        tmp_dir.as_uri(),
        topics="/absent",
        duration=1,
        meta="{stem}.json",
        session=test_session,
    ).to_list("issues")
    assert [i.kind for i in err_issues] == ["invalid_sidecar"]

    empty_dir = tmp_dir / "zero_msgs"
    empty_dir.mkdir()
    (empty_dir / "empty.mcap").write_bytes(build_mcap(a_times=[], b_times=[]))
    write_sidecar(
        empty_dir / "empty.json",
        [ep(0, 3, episode_seq=0, task="pick", success=False)],
    )
    [(z_uid, z_task, z_slc, z_summary, z_meta, z_outcome, z_issues)] = dc.read_mcap(
        empty_dir.as_uri(),
        duration=1,
        meta="{stem}.json",
        session=test_session,
    ).to_list("uid", "task", "mcap", "summary", "meta", "outcome", "issues")
    assert z_uid.endswith("empty.mcap:ep:0")
    assert z_task == "pick"
    assert type(z_slc) is McapSlice and (z_slc.start, z_slc.end) == (T0, T0 + 3 * SEC)
    assert list(z_slc.messages()) == []
    assert z_summary is not None and z_summary.messages == 0
    assert z_meta is not None and z_meta.episode_seq == 0
    assert z_outcome is not None and z_outcome.status == "failure"
    assert z_issues == []


def test_read_mcap_invalid_params_and_meta_pattern_resolution(tmp_dir, test_session):
    for bad in ("", "   ", "{stem.bad}.json", "{unknown}.json", "s3://b/{stem}.json"):
        with pytest.raises(ValueError):
            dc.read_mcap(tmp_dir.as_uri(), meta=bad, session=test_session)

    for bad_dur in (1e308, 1e12):
        with pytest.raises(ValueError, match="duration"):
            dc.read_mcap(tmp_dir.as_uri(), duration=bad_dur, session=test_session)

    camp = tmp_dir / "camp"
    meta_dir = camp / "meta"
    meta_dir.mkdir(parents=True)
    (camp / "rec.1.mcap").write_bytes(build_mcap())

    write_sidecar(
        camp / "rec.1.mcap.json",
        [ep(0, 3, episode_seq=0, task="by_path")],
        time_basis=None,
    )
    assert dc.read_mcap(
        tmp_dir.as_uri(), meta="{path}.json", session=test_session
    ).to_values("task") == ["by_path"]

    write_sidecar(
        meta_dir / "rec.1.json",
        [ep(0, 3, episode_seq=0, task="by_rel_subdir")],
        time_basis=None,
    )
    assert dc.read_mcap(
        tmp_dir.as_uri(), meta="meta/{stem}.json", session=test_session
    ).to_values("task") == ["by_rel_subdir"]


def test_read_mcap_enforces_prefetch_zero_over_user_settings(
    tmp_dir, test_session, mocker
):
    (tmp_dir / "ep.mcap").write_bytes(build_mcap())
    prefetch_spy = mocker.spy(dc.File, "_prefetch")

    chain = dc.read_mcap(
        tmp_dir.as_uri(), session=test_session, settings={"prefetch": 2}
    )
    assert chain._settings.prefetch == 2
    assert chain.count() == 1
    assert prefetch_spy.call_count == 0


def test_read_mcap_native_sidecar_time_basis_and_empty_record(tmp_dir, test_session):
    bad_meta = [
        (
            "eval_sidecar_v1",
            {
                "time_basis": "sim_time",
                "payload": json.dumps({"episodes": [ep(0, 1, episode_seq=0)]}),
            },
        ),
        ("eval_sidecar_v1", {}),
    ]
    (tmp_dir / "native_bad.mcap").write_bytes(build_mcap(metadata=bad_meta))

    [(meta, issues)] = dc.read_mcap(tmp_dir.as_uri(), session=test_session).to_list(
        "meta", "issues"
    )
    assert meta is None
    assert [i.kind for i in issues] == ["unsupported_time_basis", "invalid_metadata"]


def test_read_mcap_lazy_episode_window_slicing_limit_one(tmp_dir, test_session):
    (tmp_dir / "long.mcap").write_bytes(build_mcap())
    write_sidecar(
        tmp_dir / "long.json",
        [ep(0, 60, episode_seq=0, task="minute_ep")],
        time_basis=None,
    )

    chain = dc.read_mcap(
        tmp_dir.as_uri(),
        duration=1e-6,
        meta="{stem}.json",
        session=test_session,
    )
    gen = chain._query.steps[-1].udf.inner
    files = {
        f.path: f
        for f in dc.read_storage(tmp_dir.as_uri(), session=test_session).to_values(
            "file"
        )
    }
    first = next(gen.process(files["long.mcap"], files["long.json"]))
    assert first[2] == "minute_ep"
    assert (first[3].start, first[3].end) == (T0, T0 + 1_000)


def test_read_mcap_sidecar_strict_json_types(tmp_dir, test_session):
    (tmp_dir / "strict.mcap").write_bytes(build_mcap())
    write_sidecar(
        tmp_dir / "strict.json",
        [
            ep(0, 1, episode_seq=True),
            ep(0, 1, episode_seq=1, success="yes"),
            ep(0, 1, episode_seq=2, task=123),
        ],
        time_basis=None,
    )

    [(task, meta, issues)] = dc.read_mcap(
        tmp_dir.as_uri(), meta="{stem}.json", session=test_session
    ).to_list("task", "meta", "issues")
    assert task == "123"
    assert meta is not None and meta.episode_seq == 2
    assert [i.kind for i in issues] == ["invalid_sidecar", "invalid_sidecar"]


def test_read_mcap_delta_pinned_snapshot_ignores_newer_manifest(tmp_dir, test_session):
    (tmp_dir / "ep1.mcap").write_bytes(build_mcap())
    dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session).save(
        "mcap_pinned_ds"
    )
    assert dc.read_dataset("mcap_pinned_ds", session=test_session).count() == 1

    (tmp_dir / "ep2.mcap").write_bytes(build_mcap())
    pinned = dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session)

    # Publish a newer manifest snapshot before saving the pinned chain.
    (tmp_dir / "ep3.mcap").write_bytes(build_mcap())
    dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session)

    pinned.save("mcap_pinned_ds")
    uids = (
        dc.read_dataset("mcap_pinned_ds", session=test_session)
        .order_by("uid")
        .to_values("uid")
    )
    assert len(uids) == 2
    assert uids[0].endswith("/ep1.mcap")
    assert uids[1].endswith("/ep2.mcap")


def test_read_mcap_two_meta_patterns_in_same_job(tmp_dir, test_session):
    (tmp_dir / "ep.mcap").write_bytes(build_mcap())
    write_sidecar(
        tmp_dir / "ep.json", [ep(episode_seq=0, task="regular", success=True)]
    )
    write_sidecar(tmp_dir / "ep.alt", [ep(episode_seq=0, task="alt", success=True)])

    t1 = dc.read_mcap(
        tmp_dir.as_uri(), meta="{stem}.json", session=test_session
    ).to_values("task")
    t2 = dc.read_mcap(
        tmp_dir.as_uri(), meta="{stem}.alt", session=test_session
    ).to_values("task")
    assert t1 == ["regular"]
    assert t2 == ["alt"]


def test_read_mcap_delta_param_change_and_root_narrowing(tmp_dir, test_session):
    dir_a = tmp_dir / "camp_a"
    dir_b = tmp_dir / "camp_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "ep1.mcap").write_bytes(build_mcap())
    (dir_b / "ep2.mcap").write_bytes(build_mcap())

    dc.read_mcap(dir_a.as_uri(), topics="/a", delta=True, session=test_session).save(
        "mcap_topics_delta"
    )
    (s_a,) = dc.read_dataset("mcap_topics_delta", session=test_session).to_values(
        "summary"
    )
    assert s_a.messages == 6

    dc.read_mcap(dir_a.as_uri(), topics="/b", delta=True, session=test_session).save(
        "mcap_topics_delta"
    )
    (s_b,) = dc.read_dataset("mcap_topics_delta", session=test_session).to_values(
        "summary"
    )
    assert s_b.messages == 3

    multi = dc.read_mcap(
        [dir_a.as_uri(), dir_b.as_uri()], delta=True, session=test_session
    )
    assert multi.delta is True
    assert multi.delta_unsafe is False
    multi.save("mcap_narrow_delta")
    assert dc.read_dataset("mcap_narrow_delta", session=test_session).count() == 2

    dc.read_mcap([dir_a.as_uri()], delta=True, session=test_session).save(
        "mcap_narrow_delta"
    )
    rows = dc.read_dataset("mcap_narrow_delta", session=test_session).to_values("uid")
    assert len(rows) == 1 and rows[0].endswith("/ep1.mcap")


def test_read_mcap_delta_mixed_dir_and_single_file(tmp_dir, test_session):
    dir_a = tmp_dir / "dir_a"
    dir_b = tmp_dir / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "a.mcap").write_bytes(build_mcap())
    single = dir_b / "single.mcap"
    single.write_bytes(build_mcap())

    roots = [dir_a.as_uri(), single.as_uri()]
    dc.read_mcap(roots, delta=True, session=test_session).save("mcap_mixed_delta")
    rows = (
        dc.read_dataset("mcap_mixed_delta", session=test_session)
        .order_by("uid")
        .to_list("uid", "summary")
    )
    assert {u.rsplit("/", 1)[-1]: s.messages for u, s in rows} == {
        "a.mcap": 9,
        "single.mcap": 9,
    }

    single.write_bytes(build_mcap(a_times=[T0, T0 + SEC, T0 + 2 * SEC], b_times=[]))
    dc.read_mcap(roots, delta=True, session=test_session).save("mcap_mixed_delta")
    rows2 = (
        dc.read_dataset("mcap_mixed_delta", session=test_session)
        .order_by("uid")
        .to_list("uid", "summary")
    )
    assert {u.rsplit("/", 1)[-1]: s.messages for u, s in rows2} == {
        "a.mcap": 9,
        "single.mcap": 3,
    }


def test_read_mcap_sidecar_with_single_file_glob_and_duplicate_roots(
    tmp_dir, test_session
):
    mcap_path = tmp_dir / "x.mcap"
    mcap_path.write_bytes(build_mcap())
    write_sidecar(tmp_dir / "x.json", [ep(episode_seq=0, task="pick", success=True)])

    for target in (
        mcap_path.as_uri(),
        f"{tmp_dir.as_uri()}/*.mcap",
        [tmp_dir.as_uri(), tmp_dir.as_uri()],
    ):
        rows = dc.read_mcap(target, meta="{stem}.json", session=test_session).to_list(
            "task", "issues"
        )
        assert rows == [("pick", [])], f"failed for target={target!r}: {rows!r}"

    rows_no_meta = dc.read_mcap(
        [tmp_dir.as_uri(), tmp_dir.as_uri()], session=test_session
    ).to_values("uid")
    assert len(rows_no_meta) == 1


def test_read_mcap_delta_detects_size_change_with_same_mtime(tmp_dir, test_session):
    mcap_path = tmp_dir / "ep.mcap"
    sc_path = tmp_dir / "ep.json"
    mcap_path.write_bytes(build_mcap())
    write_sidecar(sc_path, [ep(episode_seq=0, task="old", success=True)])

    dc.read_mcap(
        tmp_dir.as_uri(), meta="{stem}.json", delta=True, session=test_session
    ).save("mcap_size_sc_delta")
    assert dc.read_dataset("mcap_size_sc_delta", session=test_session).to_values(
        "task"
    ) == ["old"]

    # Preserve mtime to verify size-only delta detection.
    st_sc = sc_path.stat()
    write_sidecar(
        sc_path, [ep(episode_seq=0, task="updated_longer_task_name", success=True)]
    )
    os.utime(sc_path, ns=(st_sc.st_atime_ns, st_sc.st_mtime_ns))

    dc.read_mcap(
        tmp_dir.as_uri(), meta="{stem}.json", delta=True, session=test_session
    ).save("mcap_size_sc_delta")
    assert dc.read_dataset("mcap_size_sc_delta", session=test_session).to_values(
        "task"
    ) == ["updated_longer_task_name"]

    dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session).save(
        "mcap_size_file_delta"
    )
    (s1,) = dc.read_dataset("mcap_size_file_delta", session=test_session).to_values(
        "summary"
    )
    assert s1.messages == 9

    st_mcap = mcap_path.stat()
    mcap_path.write_bytes(build_mcap(a_times=[T0, T0 + SEC, T0 + 2 * SEC], b_times=[]))
    os.utime(mcap_path, ns=(st_mcap.st_atime_ns, st_mcap.st_mtime_ns))

    dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session).save(
        "mcap_size_file_delta"
    )
    (s2,) = dc.read_dataset("mcap_size_file_delta", session=test_session).to_values(
        "summary"
    )
    assert s2.messages == 3


def test_mcap_slice_empty_topics_vs_none(tmp_dir, test_session):
    (tmp_dir / "ep.mcap").write_bytes(build_mcap())
    write_sidecar(tmp_dir / "ep.json", [ep(episode_seq=0, task="pick", success=True)])

    dc.read_mcap(
        tmp_dir.as_uri(), topics=[], meta="{stem}.json", session=test_session
    ).save("mcap_empty_topics")
    [(slc, summary)] = dc.read_dataset(
        "mcap_empty_topics", session=test_session
    ).to_list("mcap", "summary")
    assert type(slc) is McapSlice
    assert slc.topics == []
    assert summary.messages == 0
    assert len(list(slc.messages())) == 9
    assert list(slc.messages(topics=[])) == []

    (slc_all,) = dc.read_mcap(
        tmp_dir.as_uri(), topics=None, meta="{stem}.json", session=test_session
    ).to_values("mcap")
    assert slc_all.topics is None
    assert len(list(slc_all.messages())) == 9


def test_read_mcap_delta_reuses_unchanged_manifest_version(tmp_dir, test_session):
    (tmp_dir / "ep1.mcap").write_bytes(build_mcap())
    metastore = test_session.catalog.metastore

    def _index_versions() -> list[str]:
        datasets = [
            ds
            for ds in test_session.catalog.ls_datasets(
                include_listing=True,
                project=metastore.listing_project,
            )
            if ds.name.startswith("_mcap_index_")
        ]
        assert len(datasets) == 1
        return [v.version for v in datasets[0].versions]

    dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session).save("mcap_reuse")
    v1 = _index_versions()
    assert len(v1) == 1

    dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session).save("mcap_reuse")
    dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session)
    assert _index_versions() == v1

    ep2 = tmp_dir / "ep2.mcap"
    ep2.write_bytes(build_mcap())
    dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session).save("mcap_reuse")
    v2 = _index_versions()
    assert len(v2) == 2
    dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session)
    assert _index_versions() == v2

    # Returning to earlier content must still publish a new manifest version for delta.
    ep2.unlink()
    dc.read_mcap(tmp_dir.as_uri(), delta=True, session=test_session).save("mcap_reuse")
    assert len(_index_versions()) == 3
    assert dc.read_dataset("mcap_reuse", session=test_session).count() == 1


def test_read_mcap_corrupt_metadata_index_emits_issue(tmp_dir, test_session):
    from mcap.opcode import Opcode
    from mcap.reader import make_reader

    raw = bytearray(
        build_mcap(
            metadata=[
                (
                    "eval_episode_v1",
                    {
                        "start_log_time_ns": "1000",
                        "end_log_time_ns": "2000",
                        "task": "pick",
                        "success": "true",
                    },
                )
            ]
        )
    )
    with io.BytesIO(raw) as buf:
        s = make_reader(buf).get_summary()
        assert s is not None and len(s.metadata_indexes) == 1
        orig_idx = s.metadata_indexes[0]

    # MetadataIndex wire format: op (1B) + len (8B) + offset (8B LE) + length (8B LE)
    needle = (
        bytes([Opcode.METADATA_INDEX])
        + (len(orig_idx.name.encode()) + 4 + 16).to_bytes(8, "little")
        + orig_idx.offset.to_bytes(8, "little")
        + orig_idx.length.to_bytes(8, "little")
    )
    pos = raw.rfind(needle)
    assert pos != -1, "expected MetadataIndex bytes in MCAP footer"
    raw[pos + 9 : pos + 17] = (len(raw) + 4096).to_bytes(8, "little")

    mcap_path = tmp_dir / "corrupt_meta_idx.mcap"
    mcap_path.write_bytes(bytes(raw))

    [(summary, meta, outcome, issues)] = dc.read_mcap(
        mcap_path.as_uri(), session=test_session
    ).to_list("summary", "meta", "outcome", "issues")
    assert summary is not None
    assert meta is None
    assert outcome.status == "incomplete"
    assert any(iss.kind == "invalid_metadata" for iss in issues)

    [(rec_meta, rec_outcome, rec_issues)] = dc.read_mcap(
        mcap_path.as_uri(), allow_full_scan=True, session=test_session
    ).to_list("meta", "outcome", "issues")
    assert rec_meta is not None and rec_meta.task == "pick"
    assert rec_outcome.status == "success"
    assert rec_issues == []
