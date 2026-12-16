import ast
import os
import re
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mcap.writer import IndexType
from mcap.writer import Writer as McapWriter
from PIL import Image

import datachain as dc
from datachain.cli.commands.skill import _skills_src
from datachain.client.fsspec import Client
from tests.func.test_read_lerobot import VIDEO_PATH, WRIST, _make_dataset


@pytest.mark.parametrize("document", ["datachain/SKILL.md", "core/SDK.md"])
def test_skill_inference_function_loads_once_and_saves_each_image(
    test_session, tmp_path, monkeypatch, document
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
    skill = (_skills_src() / document).read_text(encoding="utf-8")
    (block,) = [
        block
        for block in re.findall(r"```python\n(.*?)```", skill, re.DOTALL)
        if "def load_encoder(" in block
    ]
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
        chain = dc.read_storage(
            tmp_path.as_uri(), type="image", session=test_session
        ).setup(encoder=recipe.load_encoder)
        if document == "core/SDK.md":
            result = chain.map(emb=recipe.encode)
            expected_batches = [1, 1, 1]
            embedding = "emb"
        else:
            result = chain.batch_map(img=recipe.embed_images, batch=2)
            expected_batches = [2, 1]
            embedding = "img.embedding"
        result = result.save("recipe_embeddings").order_by("file.path")
        rows = result.to_list(embedding)
        if document == "datachain/SKILL.md":
            assert result.to_list("img.width", "img.height") == [(2, 3), (3, 4), (4, 5)]
    finally:
        torch.set_num_threads(previous_threads)
    assert calls == {"setup": 1, "batches": expected_batches}
    assert rows == [([1.0, 0.0, 0.0],), ([0.0, 1.0, 0.0],), ([0.0, 0.0, 1.0],)]


def _skill() -> str:
    return (_skills_src() / "datachain" / "SKILL.md").read_text(encoding="utf-8")


def _recipes(heading: str, uri: str, src) -> list[str]:
    section = _skill().split(f"## {heading}", 1)[1].split("\n### ", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    return [block.replace(uri.rstrip("/"), src.as_uri()) for block in blocks]


def _recipe(heading: str, uri: str, src) -> str:
    (block,) = _recipes(heading, uri, src)
    return block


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

    assert listed["n"] == {("logs", "txt"): 2, (".", "bin"): 1}
    assert listed["size"] == {("logs", "txt"): 8, (".", "bin"): 2}
    assert listed["big"] == []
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
    (reuse,) = _recipes("Reuse saved results", "s3://bucket/videos/", videos)
    media, _ = _recipes("Per-file media metadata", "s3://bucket/videos/", videos)

    exec(media, {})  # noqa: S102
    exec(reuse, {})  # noqa: S102

    long_videos = ast.literal_eval(capsys.readouterr().out.strip().splitlines()[-1])
    assert long_videos == [("long.mp4", 62.0)]


def test_skill_header_read_recipe_reads_parquet_footer_in_exact_ranges(
    test_session, tmp_path, mocker
):
    _, block = _recipes("Per-file media metadata", "s3://bucket/videos/", tmp_path)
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


def _write_mcap(path, seconds_by_topic, **writer_options):
    with open(path, "wb") as f:
        writer = McapWriter(f, **writer_options)
        writer.start()
        for topic, seconds in seconds_by_topic.items():
            channel = writer.register_channel(topic, "json", schema_id=0)
            for second in seconds:
                stamp = second * 1_000_000_000
                writer.add_message(channel, stamp, b"{}", stamp)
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

    exec(_recipe("MCAP robot logs", "s3://bucket/logs/", logs), {})  # noqa: S102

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


def test_skill_lerobot_recipe_scores_episodes_and_its_episode_table_keeps_skipped_ones(
    test_session_tmpfile, tmp_path
):
    root = tmp_path / "dataset"
    _make_dataset(root)
    recipe: dict = {}

    exec(_recipe("LeRobot datasets", "s3://bucket/dataset", root), recipe)  # noqa: S102

    assert not recipe["root"].endswith("/")
    scored = dc.read_dataset("episode_scores", session=test_session_tmpfile)
    # Frame i has brightness 20 * i; episode 1 starts at frame 5 of the shared mp4.
    assert scored.order_by("episode_index").to_values("brightness") == pytest.approx(
        [0, 100, 0], abs=5
    )

    (root / VIDEO_PATH.format(video_key=WRIST, chunk_index=0, file_index=1)).unlink()
    (call,) = re.findall(r"`(dc\.read_parquet\(\S+meta/episodes/\S+\))`", _skill())
    episodes = eval(call, recipe)  # noqa: S307

    assert dc.read_lerobot(recipe["root"], update=True, missing="skip").count() == 2
    with pytest.raises(FileNotFoundError):
        dc.read_lerobot(recipe["root"], update=True)
    assert dc.read_lerobot(recipe["root"], update=True, missing="keep").count() == 3
    assert episodes.order_by("episode_index").to_list(
        "episode_index", "stats_action_mean"
    ) == [(0, [1.0, 2.0]), (1, [3.0, 4.0]), (2, [5.0, 6.0])]
