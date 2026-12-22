import ast
import os
import re
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mcap.writer import IndexType
from mcap.writer import Writer as McapWriter
from PIL import Image
from pydantic import BaseModel

import datachain as dc
from datachain.cli.commands.skill import _skills_src
from datachain.client.fsspec import Client
from datachain.llm import engine as llm_engine
from tests.func.test_read_lerobot import TOP, VIDEO_PATH, WRIST, _make_dataset
from tests.llm_fakes import FakeLiteLLM


def _doc(rel: str) -> str:
    return (_skills_src() / rel).read_text(encoding="utf-8")


def _recipes(
    heading: str,
    uri: str | None = None,
    src=None,
    doc: str = "datachain/SDK.md",
    *,
    level: int = 2,
) -> list[str]:
    prefix = "#" * level
    section = _doc(doc).split(f"{prefix} {heading}", 1)[1].split("\n## ", 1)[0]
    section = section.split("\n### ", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    if uri is not None and src is not None:
        return [block.replace(uri.rstrip("/"), src.as_uri()) for block in blocks]
    return blocks


def _recipe(
    heading: str,
    uri: str | None = None,
    src=None,
    *,
    doc: str = "datachain/SDK.md",
    contains: str | None = None,
    level: int = 2,
) -> str:
    blocks = _recipes(heading, uri, src, doc=doc, level=level)
    if contains is not None:
        blocks = [b for b in blocks if contains in b]
    (block,) = blocks
    return block


def test_skill_inference_function_loads_once_and_saves_each_image(
    test_session, tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    calls = {"setup": 0, "batches": []}

    class Encoder:
        def eval(self):
            return self

        def encode_image(self, images):
            assert torch.is_inference_mode_enabled()
            calls["batches"].append(len(images))
            return images

    def preprocess(image):
        return torch.tensor(np.array(image), dtype=torch.float32).mean(dim=(0, 1))

    def load(*args, **kwargs):
        calls["setup"] += 1
        return Encoder(), None, preprocess

    open_clip = ModuleType("open_clip")
    open_clip.create_model_and_transforms = load
    monkeypatch.setitem(sys.modules, "open_clip", open_clip)
    recipe = ModuleType("datachain_test_inference_recipe")
    monkeypatch.setitem(sys.modules, recipe.__name__, recipe)
    block = _recipe("Batched model inference")
    definitions = ast.Module(
        body=[
            node
            for node in ast.parse(block).body
            if isinstance(
                node, ast.Import | ast.ImportFrom | ast.FunctionDef | ast.ClassDef
            )
        ],
        type_ignores=[],
    )
    exec(compile(definitions, "skill recipe", "exec"), recipe.__dict__)  # noqa: S102
    for index, color in enumerate(["red", "lime", "blue"]):
        Image.new("RGB", (index + 2, index + 3), color).save(tmp_path / f"{index}.png")

    previous_threads = torch.get_num_threads()
    try:
        result = (
            dc.read_storage(tmp_path.as_uri(), type="image", session=test_session)
            .setup(encoder=recipe.load_encoder)
            .batch_map(img=recipe.embed_images, batch=2)
            .save("recipe_embeddings")
            .order_by("file.path")
        )
        rows = result.to_list("img.embedding")
        assert result.to_list("img.width", "img.height") == [(2, 3), (3, 4), (4, 5)]
    finally:
        torch.set_num_threads(previous_threads)
    assert calls == {"setup": 1, "batches": [2, 1]}
    assert rows == [([1.0, 0.0, 0.0],), ([0.0, 1.0, 0.0],), ([0.0, 0.0, 1.0],)]


def test_skill_changes_recipe_reports_added_modified_deleted(
    test_session, tmp_path, capsys
):
    src = tmp_path / "data"
    src.mkdir()
    for name in ("kept", "changed", "deleted"):
        (src / name).write_text(name)
    recipe = _recipe("What changed since the last run", "s3://bucket/prefix/", src)

    def run() -> list:
        with patch(
            "datachain.lib.listing.write_listing",
            wraps=dc.lib.listing.write_listing,
        ) as write_listing:
            exec(recipe, {})  # noqa: S102
        assert write_listing.call_count == 1
        out = capsys.readouterr().out.strip().splitlines()
        return sorted(ast.literal_eval(out[-1])) if out else []

    assert run() == []
    (src / "changed").write_text("changed again")
    os.utime(src / "changed", (1, 1))
    (src / "deleted").unlink()
    (src / "added").write_text("added")
    assert run() == [("A", "added"), ("D", "deleted"), ("M", "changed")]
    assert run() == []


def test_skill_inventory_recipes_count_files_and_bytes_from_one_listing(
    test_session, tmp_path, capsys
):
    src = tmp_path / "data"
    (src / "logs").mkdir(parents=True)
    (src / "logs" / "a.txt").write_text("12345")
    (src / "logs" / "b.txt").write_text("123")
    (src / "c.bin").write_bytes(b"12")
    listed: dict = {}
    saved: dict = {}
    one_off, reusable = _recipes("Bucket inventory", "s3://bucket/prefix/", src)

    with patch(
        "datachain.lib.listing.write_listing", wraps=dc.lib.listing.write_listing
    ) as write_listing:
        exec(one_off, listed)  # noqa: S102
        assert write_listing.call_count == 0
        exec(reusable, saved)  # noqa: S102
        assert write_listing.call_count == 1

    assert (listed["n"], listed["total_bytes"]) == (3, 10)
    by_ext = ast.literal_eval(capsys.readouterr().out.strip().splitlines()[-1])
    assert sorted(by_ext) == [("bin", 1, 2), ("txt", 2, 8)]
    assert (saved["n"], saved["total_bytes"]) == (3, 10)

    empty = tmp_path / "empty"
    empty.mkdir()
    totals: dict = {}
    exec(reusable.replace(src.as_uri(), empty.as_uri()), totals)  # noqa: S102
    assert totals["n"] == 0
    assert not totals["total_bytes"]


def _write_video(path, seconds):
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=1)
        stream.codec_context.width = stream.codec_context.height = 16
        stream.codec_context.pix_fmt = "yuv420p"
        for _ in range(seconds):
            container.mux(stream.encode(av.VideoFrame(16, 16, "yuv420p")))
        container.mux(stream.encode())


def test_skill_reuse_recipe_queries_the_dataset_the_media_recipe_saved(
    test_session_tmpfile, tmp_path, capsys
):
    videos = tmp_path / "videos"
    videos.mkdir()
    _write_video(videos / "short.mp4", 5)
    _write_video(videos / "long.mp4", 62)
    reuse = _recipe(
        "Reuse saved results",
        "s3://bucket/videos/",
        videos,
        doc="datachain/SKILL.md",
    )
    media = _recipe(
        "Per-file media metadata",
        "s3://bucket/videos/",
        videos,
        contains="def info(",
    )

    exec(media, {})  # noqa: S102
    exec(reuse, {})  # noqa: S102

    long_videos = ast.literal_eval(capsys.readouterr().out.strip().splitlines()[-1])
    assert long_videos == [("long.mp4", 62.0)]


def test_skill_header_read_recipe_reads_parquet_footer_in_exact_ranges(
    test_session, tmp_path, mocker
):
    block = _recipe(
        "Per-file media metadata",
        "s3://bucket/videos/",
        tmp_path,
        contains="def parquet_rows(",
    )
    recipe: dict = {}
    exec(block, recipe)  # noqa: S102
    pq.write_table(pa.table({"a": [1, 2, 3]}), tmp_path / "t.parquet")

    chain = dc.read_storage(tmp_path.as_uri(), session=test_session)
    spy = mocker.spy(Client, "open_object")
    download = mocker.spy(Client, "download")
    rows = chain.settings(prefetch=0).map(rows=recipe["parquet_rows"])

    assert rows.to_values("rows") == [3]
    assert [call.kwargs["block_size"] for call in spy.call_args_list] == [0]
    assert download.call_count == 0


def _write_mcap(path, seconds_by_topic, metadata=(), **writer_options):
    with open(path, "wb") as f:
        writer = McapWriter(f, **writer_options)
        writer.start()
        for topic, seconds in seconds_by_topic.items():
            channel = writer.register_channel(topic, "json", schema_id=0)
            for second in seconds:
                stamp = second * 1_000_000_000
                writer.add_message(channel, stamp, b"{}", stamp)
        for name, data in metadata:
            writer.add_metadata(name=name, data=data)
        writer.finish()


def test_skill_mcap_recipe_saves_logs_with_the_topic_and_their_time_windows(
    test_session_tmpfile, tmp_path
):
    logs = tmp_path / "logs"
    logs.mkdir()
    joints = {"/joint_states": range(12)}
    _write_mcap(logs / "arm.mcap", {"/joint_states": range(15), "/camera": range(15)})
    _write_mcap(logs / "camera_only.mcap", {"/camera": range(15)})
    _write_mcap(logs / "unchunked.mcap", joints, use_chunking=False)
    _write_mcap(logs / "unindexed.mcap", joints, index_types=IndexType.NONE)

    mcap_recipe = _recipe(
        "MCAP robot logs",
        "s3://bucket/logs/",
        logs,
        doc="datachain/references/robotics.md",
        contains="def message_count(",
    )
    exec(mcap_recipe, {})  # noqa: S102

    saved = dc.read_dataset("joint_logs", session=test_session_tmpfile)
    assert saved.order_by("mcap.path").to_list(
        "mcap.path", "summary.messages", "summary.duration"
    ) == [
        ("arm.mcap", 15, 14.0),
        ("unchunked.mcap", 12, 11.0),
        ("unindexed.mcap", 12, 11.0),
    ]
    windows = dc.read_dataset("joint_windows", session=test_session_tmpfile)
    assert windows.order_by("mcap.mcap.path", "mcap.start").to_list(
        "mcap.mcap.path", "n"
    ) == [
        ("arm.mcap", 10),
        ("arm.mcap", 5),
        ("unchunked.mcap", 10),
        ("unchunked.mcap", 2),
        ("unindexed.mcap", 10),
        ("unindexed.mcap", 2),
    ]


def test_skill_lerobot_qa_recipe_records_evidence_and_keeps_skipped_episodes(
    test_session_tmpfile, tmp_path, monkeypatch
):
    root = tmp_path / "dataset"
    _make_dataset(root)
    monkeypatch.chdir(tmp_path)
    recipe: dict = {}

    lerobot_recipe = _recipe(
        "LeRobot datasets",
        "s3://bucket/dataset",
        root,
        doc="datachain/references/robotics.md",
    )
    exec(lerobot_recipe, recipe)  # noqa: S102

    assert not recipe["root"].endswith("/")
    rows = (
        dc.read_dataset("episode_qa", session=test_session_tmpfile)
        .order_by("episode_index")
        .to_list("uid", "qa")
    )
    assert len(rows) == 3
    camera_rules = ("frozen_camera:", "black_camera:", "blur_camera:")
    for uid, qa in rows:
        assert isinstance(qa, dc.checks.RoboticsCheck)
        assert all(
            w.uid == uid
            and isinstance(w.file, dc.File)
            and Path(w.file.get_fs_path()).resolve().is_relative_to(root.resolve())
            for w in qa.windows
        )
        # Every camera decodes, and the fixture's spatially uniform frames are blurry.
        assert not [a for a in qa.abstained if a.startswith(camera_rules)]
        blur = [w for w in qa.windows if w.reason == "blur_camera"]
        assert {s for w in blur for s in w.streams} == {TOP, WRIST}
        # The fixture frames lack kinematic columns, so those checks abstain.
        assert any(a.startswith("idle_tail:") for a in qa.abstained)
        assert qa.status == "fail"
    # Failures with abstentions are coverage gaps that status == "error" misses.
    assert recipe["incomplete"].count() == 3
    assert recipe["qa"].filter(dc.C("qa.status") == "error").count() == 0
    assert recipe["clean"].count() == 0
    assert len(recipe["windows"]) == sum(len(qa.windows) for _, qa in rows)
    uid0 = rows[0][0]
    uid0_windows = [w for w in recipe["windows"] if w.uid == uid0]
    assert any(w.reason == "blur_camera" for w in uid0_windows)
    assert {s for w in uid0_windows for s in w.streams} >= {TOP, WRIST}

    (root / VIDEO_PATH.format(video_key=WRIST, chunk_index=0, file_index=1)).unlink()
    (call,) = re.findall(
        r"`(dc\.read_parquet\(\S+meta/episodes/\S+\))`",
        _doc("datachain/references/robotics.md"),
    )
    episodes = eval(call, recipe)  # noqa: S307

    assert dc.read_lerobot(recipe["root"], update=True, missing="skip").count() == 2
    with pytest.raises(FileNotFoundError):
        dc.read_lerobot(recipe["root"], update=True).count()
    assert dc.read_lerobot(recipe["root"], update=True, missing="keep").count() == 3
    assert episodes.order_by("episode_index").to_list(
        "episode_index", "stats_action_mean"
    ) == [(0, [1.0, 2.0]), (1, [3.0, 4.0]), (2, [5.0, 6.0])]


def test_skill_mcap_slice_episodes_recipe(test_session_tmpfile, tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_mcap(
        logs / "ep.mcap",
        {"/joint_states": range(25)},
        metadata=[
            (
                "episode",
                {
                    "start_ns": str(0),
                    "end_ns": str(15 * 1_000_000_000),
                },
            ),
            (
                "episode",
                {
                    "start_ns": str(20 * 1_000_000_000),
                    "end_ns": str(25 * 1_000_000_000),
                },
            ),
        ],
    )

    recipe = _recipe(
        "MCAP robot logs",
        "s3://bucket/logs/",
        logs,
        doc="datachain/references/robotics.md",
        contains="def slice_episodes(",
    )
    exec(recipe, {})  # noqa: S102

    saved = dc.read_dataset("mcap_episode_windows", session=test_session_tmpfile)
    assert "summary" not in saved.signals_schema.values
    assert saved.order_by("mcap.start").to_list("mcap.start", "mcap.end") == [
        (0, 10_000_000_000),
        (10_000_000_000, 15_000_000_000),
        (20_000_000_000, 25_000_000_000),
    ]


def test_skill_search_embeddings_recipe(test_session):
    class ImgEmb(BaseModel):
        embedding: list[float]

    dc.read_values(
        img=[
            ImgEmb(embedding=[1.0, 0.0]),
            ImgEmb(embedding=[0.0, 1.0]),
            ImgEmb(embedding=[]),
        ],
        session=test_session,
    ).save("image_embeddings")

    recipe = _recipe("Search saved embeddings")
    ns: dict = {}
    exec(recipe, ns)  # noqa: S102

    assert ns["top"].count() == 2
    assert len(ns["q"]) == 2


def test_skill_reshape_sample_backfill_recipe(test_session):
    recipe = _recipe("Reshape, sample, and backfill")
    ns: dict = {}
    exec(recipe, ns)  # noqa: S102

    assert ns["flat"].count() == 5
    assert ns["runs"].to_list("run_id", "start", "end", "duration", "count") == [
        ("r1", 1.0, 2.0, 1.0, 2)
    ]
    assert ns["split"].count() >= 1
    assert ns["filled"].order_by("run_id", "ts").to_list("run_id", "ts", "score") == [
        ("r1", 0.0, 1.0),
        ("r1", 1.0, 0.0),
        ("r1", 2.0, 0.0),
        ("r2", 0.0, 0.9),
    ]


def test_skill_evals_screening_recipe_skips_flagged_rows_and_retries_errors(
    test_session, monkeypatch
):
    class ScreeningFakeLLM(FakeLiteLLM):
        def completion(self, **kwargs):
            text = str(kwargs.get("messages", ""))
            assert "ghp_1234567890abcdef1234567890abcdef1234" not in text
            if "TRIGGER_ERROR" in text and kwargs.get("model") == "openai/gpt-4o-mini":
                self.calls.append(kwargs)
                raise RuntimeError("transient error")
            if "REGRESSED_CANDIDATE" in text:
                self.calls.append(kwargs)
                from tests.llm_fakes import _response

                resp = _response('{"verdict": "fail", "reason": "regressed"}')
            else:
                resp = super().completion(**kwargs)
            resp.usage.cost_usd = 0.01
            return resp

    fake = ScreeningFakeLLM()
    monkeypatch.setattr(llm_engine, "_litellm", lambda: fake)

    dc.read_values(
        task_id=["t1", "t2", "t3", "t1", "t2", "t3"],
        arm=["v1", "v1", "v1", "v2", "v2", "v2"],
        transcript=[
            "secret ghp_1234567890abcdef1234567890abcdef1234",
            "TRIGGER_ERROR needs fallback",
            "clean v1 transcript",
            "clean v2 t1 transcript",
            "clean v2 t2 transcript",
            "REGRESSED_CANDIDATE v2 t3 transcript",
        ],
        task=["do 1", "do 2", "do 3", "do 1", "do 2", "do 3"],
        human_label=[True, True, True, True, True, False],
        split=["dev", "dev", "dev", "dev", "dev", "dev"],
        session=test_session,
    ).save("agent_runs")

    recipe = _recipe(
        "Judging, Backfill, Comparison & Calibration (`dc.evals`)",
        doc="datachain/references/evals.md",
        contains='dc.read_dataset("agent_runs")',
    ).replace(", parallel=4", "")

    ns: dict = {}
    exec(recipe, ns)  # noqa: S102

    saved = dc.read_dataset("agent_judged", session=test_session)
    assert saved.count() == 6
    rows = saved.order_by("arm", "task_id").to_list(
        "arm", "task_id", "leak.status", "grade.status"
    )
    assert rows == [
        ("v1", "t1", "fail", None),
        ("v1", "t2", "pass", "ok"),
        ("v1", "t3", "pass", "ok"),
        ("v2", "t1", "pass", "ok"),
        ("v2", "t2", "pass", "ok"),
        ("v2", "t3", "pass", "ok"),
    ]
    assert any(c.get("model") == "anthropic/claude-haiku-4-5" for c in fake.calls)
    assert ns["known_usd"] == pytest.approx(0.05)
    assert ns["regressions"].to_list("task_id", "change") == [("t3", "regressed")]
    assert ns["grade_summary"].count() == 2
    assert ns["leak_summary"].count() == 2
    assert ns["calibration"].count() == 1


def test_skill_evals_checks_screening_recipe(test_session_tmpfile, tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "clean.txt").write_text("all clear, placeholder sk-test-placeholder only")
    (logs / "secret.txt").write_text(
        "token ghp_1234567890abcdef1234567890abcdef1234 leaked"
    )
    (logs / "pii.txt").write_text("contact alice@acme-corp.io for details")

    recipe = _recipe(
        "Zero-Token Checks (`dc.checks`)",
        "s3://bucket/logs/",
        logs,
        doc="datachain/references/evals.md",
    ).replace(".settings(parallel=True)", "")

    ns: dict = {}
    exec(recipe, ns)  # noqa: S102

    saved = dc.read_dataset("screened_logs", session=test_session_tmpfile)
    assert saved.count() == 3
    assert sorted(ns["flagged"].to_values("file.path")) == ["pii.txt", "secret.txt"]
    assert ns["incomplete"].count() == 0


def test_skill_evals_pair_by_and_pass_at_k_recipe(test_session):
    from datachain.evals import Score

    judged = dc.read_values(
        task_id=["t1", "t1", "t2", "t2"],
        transcript=["bad t1", "good t1", "bad t2", "tie t2"],
        grade=[
            Score(value=0.2, status="ok", reason="low"),
            Score(value=0.9, status="ok", reason="high"),
            Score(value=0.5, status="ok", reason="tie"),
            Score(value=0.5, status="ok", reason="tie"),
        ],
        session=test_session,
    )
    trials = dc.read_values(
        arm=["v1"] * 5 + ["v2"] * 5,
        task_id=["t1"] * 5 + ["t1"] * 5,
        solved=[1, 0, 1, 0, 0, 1, 1, 1, 1, 1],
        session=test_session,
    )

    recipe = _recipe(
        "Judging, Backfill, Comparison & Calibration (`dc.evals`)",
        doc="datachain/references/evals.md",
        contains="dc.evals.pair_by",
    )

    ns: dict = {"judged": judged, "trials": trials}
    exec(recipe, ns)  # noqa: S102

    assert ns["pairs"].to_list("task_id", "high", "low") == [
        ("t1", "good t1", "bad t1")
    ]
    by_arm = {
        arm: (p5, ph4)
        for arm, p5, ph4 in ns["task_pass"]
        .order_by("arm")
        .to_list("arm", "pass_at_5", "pass_hat_4")
    }
    assert by_arm["v1"] == pytest.approx((1.0, 0.0))
    assert by_arm["v2"] == pytest.approx((1.0, 1.0))


def test_skill_lerobot_pytorch_recipe(test_session_tmpfile, tmp_path):
    pytest.importorskip("torch")
    from tests.func.test_to_lerobot import _campaign

    class QA(BaseModel):
        status: str
        abstained: list[str] = []

    def qa(episode_index: int) -> QA:
        return QA(status="fail" if episode_index == 2 else "pass")

    root = tmp_path / "lerobot"
    _campaign(root)
    dc.read_lerobot(root.as_uri(), session=test_session_tmpfile).map(qa=qa).save(
        "episode_qa"
    )

    recipe = _recipe(
        "PyTorch training (`DataChain.to_pytorch_lerobot`)",
        doc="datachain/references/robotics.md",
        level=3,
    )

    ns: dict = {}
    exec(recipe, ns)  # noqa: S102

    assert ns["fps"] == 10
    assert len(ns["ds"]) == 4  # the failed episode's 2 frames are excluded
    batch = next(iter(ns["loader"]))
    assert tuple(batch["observation.state"].shape) == (4, 2, 1)


def _make_mixed_lerobot_v3(
    root, av, cam_key: str, fps: int = 10, n_frames: int = 20, n_episodes: int = 5
) -> dict[int, list[list[float]]]:
    import json

    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / f"videos/{cam_key}/chunk-000").mkdir(parents=True)
    data_tpl = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    video_tpl = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": fps,
                "total_episodes": n_episodes,
                "total_frames": n_episodes * n_frames,
                "data_path": data_tpl,
                "video_path": video_tpl,
                "features": {
                    "observation.state": {"dtype": "float32", "shape": [2]},
                    "action": {"dtype": "float32", "shape": [2]},
                    cam_key: {
                        "dtype": "video",
                        "shape": [64, 64, 3],
                        "names": ["height", "width", "channels"],
                        "info": {
                            "video.fps": float(fps),
                            "video.height": 64,
                            "video.width": 64,
                            "video.channels": 3,
                            "video.codec": "h264",
                            "video.pix_fmt": "yuv420p",
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table({"__index_level_0__": ["pick"], "task_index": [0]}),
        root / "meta/tasks.parquet",
    )
    ep_rows = []
    states_by_ep: dict[int, list[list[float]]] = {}
    rng = np.random.default_rng(42)
    base_tex = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for ep in range(n_episodes):
        states = [
            [float(ep * 10 + 0.2 * i), float(0.15 * i + ep)] for i in range(n_frames)
        ]
        actions = [
            [float(ep * 10 + 0.2 * (i + 1)), float(0.15 * (i + 1) + ep)]
            for i in range(n_frames)
        ]
        states_by_ep[ep] = states
        pq.write_table(
            pa.table(
                {
                    "index": [ep * n_frames + i for i in range(n_frames)],
                    "episode_index": [ep] * n_frames,
                    "frame_index": list(range(n_frames)),
                    "timestamp": [i / fps for i in range(n_frames)],
                    "task_index": [0] * n_frames,
                    "observation.state": states,
                    "action": actions,
                }
            ),
            root / f"data/chunk-000/file-{ep:03d}.parquet",
        )
        vid = root / f"videos/{cam_key}/chunk-000/file-{ep:03d}.mp4"
        with av.open(str(vid), "w") as container:
            stream = container.add_stream("libx264", rate=fps)
            stream.codec_context.width = stream.codec_context.height = 64
            stream.codec_context.pix_fmt = "yuv420p"
            for i in range(n_frames):
                arr = (
                    np.zeros((64, 64, 3), dtype=np.uint8)
                    if ep == n_episodes - 1
                    else np.roll(base_tex, shift=(i * 3, i * 2), axis=(0, 1))
                )
                container.mux(stream.encode(av.VideoFrame.from_ndarray(arr, "rgb24")))
            container.mux(stream.encode())
        ep_rows.append(
            {
                "episode_index": ep,
                "length": n_frames,
                "tasks": ["pick"],
                "data/chunk_index": 0,
                "data/file_index": ep,
                "dataset_from_index": ep * n_frames,
                "dataset_to_index": (ep + 1) * n_frames,
                f"videos/{cam_key}/chunk_index": 0,
                f"videos/{cam_key}/file_index": ep,
                f"videos/{cam_key}/from_timestamp": 0.0,
                f"videos/{cam_key}/to_timestamp": float(n_frames / fps),
            }
        )
    pq.write_table(
        pa.Table.from_pylist(ep_rows),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )
    return states_by_ep


def test_readme_quickstart_end_to_end(test_session_tmpfile, tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    torch = pytest.importorskip("torch")

    root = tmp_path / "mixed_lerobot"
    cam_key = "observation.images.front"
    n_frames = 20
    states_by_ep = _make_mixed_lerobot_v3(root, av, cam_key, n_frames=n_frames)

    readme_path = Path(__file__).resolve().parents[2] / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    heading = "## Quickstart — audit and split robot episodes"
    section = readme.split(heading, 1)[1].split("\n## ", 1)[0]
    (quickstart,) = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    quickstart = quickstart.replace(
        '"s3://robolake/droid/droid_100/", anon=True, ',
        f"{root.as_uri()!r}, ",
    ).replace(
        "train_test_split(clean, [0.8, 0.2], seed=42)",
        "train_test_split(clean, [0.8, 0.2], seed=42, exact=True)",
    )

    monkeypatch.chdir(tmp_path)
    ns: dict = {}
    exec(quickstart, ns)  # noqa: S102

    clean_eps = sorted(ns["clean"].to_values("episode_index"))
    assert clean_eps == [0, 1, 2, 3]
    assert len(ns["windows"]) >= 1
    assert any(w.uid == f"{root.as_uri()}:4" for w in ns["windows"])

    train_eps = sorted(ns["train"].to_values("episode_index"))
    val_eps = sorted(ns["val"].to_values("episode_index"))
    assert len(train_eps) >= 1
    assert len(val_eps) >= 1
    assert set(train_eps).isdisjoint(val_eps)
    assert set(train_eps) | set(val_eps) == {0, 1, 2, 3}
    assert (tmp_path / "manifests" / "train").exists()

    ds = ns["dataset"]
    assert len(ds) == len(train_eps) * n_frames
    expected_arr = np.asarray(
        [row for ep in train_eps for row in states_by_ep[ep]], dtype=np.float64
    )
    stats = ds.meta.stats["observation.state"]
    assert np.allclose(stats["mean"], expected_arr.mean(axis=0), atol=1e-4)
    assert np.allclose(stats["min"], expected_arr.min(axis=0), atol=1e-4)
    assert np.allclose(stats["max"], expected_arr.max(axis=0), atol=1e-4)
    assert int(np.asarray(stats["count"]).item()) == len(expected_arr)

    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert tuple(batch["observation.state"].shape) == (4, 2)
    assert tuple(batch[cam_key].shape) == (4, 3, 64, 64)
