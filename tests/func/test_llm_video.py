import base64
from fractions import Fraction
from io import BytesIO

import av
import numpy as np
import pytest
from PIL import Image as PILImage

import datachain as dc
from datachain import llm
from datachain.lib.file import FileError, VideoFile, VideoFragment
from datachain.lib.settings import Settings
from datachain.lib.udf import BindContext
from datachain.llm import engine
from datachain.llm.content import Image, Text, _video_content, build_messages
from datachain.llm.types import Usage
from tests.llm_fakes import FakeLiteLLM


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLiteLLM()
    monkeypatch.setattr(engine, "_litellm", lambda: fake)
    return fake


@pytest.fixture
def clip(tmp_path, test_session) -> VideoFile:
    path = tmp_path / "clip.mp4"
    container = av.open(str(path), "w")
    stream = container.add_stream("mpeg4", rate=10)
    stream.codec_context.width = 64
    stream.codec_context.height = 32
    stream.codec_context.pix_fmt = "yuv420p"
    stream.time_base = Fraction(1, 10)
    try:
        for i in range(10):
            pixels = np.full((32, 64, 3), i * 20, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = i
            frame.time_base = Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return VideoFile.at(str(path), session=test_session)


def _missing_fragment(tmp_path, test_session, start=0.0, end=1.0) -> VideoFragment:
    return VideoFragment(
        video=VideoFile.at(str(tmp_path / "gone.mp4"), session=test_session),
        start=start,
        end=end,
    )


def _decoded_jpeg(part: dict) -> PILImage.Image:
    url = part["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    return PILImage.open(BytesIO(base64.b64decode(url.split(",", 1)[1])))


def test_video_content_interleaves_labels_and_resized_jpegs(clip):
    parts = _video_content(VideoFragment(video=clip, start=0.0, end=1.0), frames=4)
    assert [type(p) for p in parts] == [Text, Image] * 4
    labels = [p.text for p in parts if isinstance(p, Text)]
    times = ["0.10", "0.30", "0.60", "0.80"]
    assert labels == [f"[video t={t}s]" for t in times]


def test_video_content_samples_within_fragment(clip):
    parts = _video_content(
        VideoFragment(video=clip, start=0.5, end=0.9), frames=2, label="top"
    )
    assert [p.text for p in parts if isinstance(p, Text)] == [
        "[top t=0.60s]",
        "[top t=0.80s]",
    ]


def test_video_content_sends_repeated_frames_once(clip):
    parts = _video_content(VideoFragment(video=clip, start=0.0, end=0.05), frames=8)
    assert len(parts) == 2


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (1.0, 1.0),
        (2.0, 1.0),
        (-1.0, 1.0),
        (float("nan"), 1.0),
        (0.0, float("nan")),
        (0.0, float("inf")),
        (float("-inf"), 1.0),
    ],
)
def test_video_content_rejects_invalid_range(tmp_path, test_session, start, end):
    fragment = _missing_fragment(tmp_path, test_session, start=start, end=end)
    with pytest.raises(engine.LLMError, match="invalid video fragment range"):
        _video_content(fragment)


@pytest.mark.parametrize("field", ["frames", "max_edge"])
def test_video_content_validates_sampling(tmp_path, test_session, field):
    fragment = _missing_fragment(tmp_path, test_session)
    with pytest.raises(ValueError, match=f"{field} must be a positive int"):
        _video_content(fragment, **{field: True})


def test_video_content_rejects_fragment_past_eof_but_allows_last_frame_slice(clip):
    past_eof = VideoFragment(video=clip, start=5.0, end=6.0)
    with pytest.raises(engine.LLMError, match="past the end"):
        _video_content(past_eof, frames=2)

    last_slice = VideoFragment(video=clip, start=0.92, end=1.0)
    parts = _video_content(last_slice, frames=2)
    assert len(parts) == 2
    assert parts[0] == Text("[video t=0.90s]")


def test_video_content_uses_video_stream_duration_not_longer_audio(
    tmp_path, test_session
):
    path = tmp_path / "short_video_long_audio.mp4"
    container = av.open(str(path), "w")
    audio_stream = container.add_stream("aac", rate=16000)
    audio_stream.codec_context.layout = "mono"
    video_stream = container.add_stream("mpeg4", rate=10)
    video_stream.codec_context.width = 64
    video_stream.codec_context.height = 32
    video_stream.codec_context.pix_fmt = "yuv420p"
    video_stream.time_base = Fraction(1, 10)
    try:
        for i in range(10):
            pixels = np.full((32, 64, 3), i * 20, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = i
            frame.time_base = Fraction(1, 10)
            for packet in video_stream.encode(frame):
                container.mux(packet)
        for packet in video_stream.encode():
            container.mux(packet)

        for sample_offset in range(0, 32000, 1024):
            samples = min(1024, 32000 - sample_offset)
            audio_frame = av.AudioFrame(format="s16", layout="mono", samples=samples)
            audio_frame.sample_rate = 16000
            audio_frame.pts = sample_offset
            audio_frame.time_base = Fraction(1, 16000)
            audio_frame.planes[0].update(b"\x00" * samples * 2)
            for packet in audio_stream.encode(audio_frame):
                container.mux(packet)
        for packet in audio_stream.encode():
            container.mux(packet)
    finally:
        container.close()

    video = VideoFile.at(str(path), session=test_session)
    with av.open(str(path)) as check:
        assert check.duration is not None and check.duration / 1_000_000 >= 1.9
        vs = check.streams.video[0]
        assert vs.duration is not None and vs.time_base is not None
        assert float(vs.duration * vs.time_base) < 1.1

    with pytest.raises(engine.LLMError, match="past the end"):
        _video_content(VideoFragment(video=video, start=1.25, end=1.75), frames=2)


def test_video_content_does_not_reopen_or_decode_rotation_on_tail_or_eof(
    clip, monkeypatch
):
    from datachain.lib import video as video_module

    opens = 0
    orig_open = VideoFile.open

    def counting_open(self, *args, **kwargs):
        nonlocal opens
        opens += 1
        return orig_open(self, *args, **kwargs)

    def forbid(*_a, **_kw):
        raise AssertionError("should not be called")

    monkeypatch.setattr(VideoFile, "open", counting_open)
    monkeypatch.setattr(VideoFile, "get_info", forbid)
    monkeypatch.setattr(video_module, "_video_stream_rotation", forbid)

    tail = _video_content(VideoFragment(video=clip, start=0.92, end=1.0), frames=2)
    assert tail[0] == Text("[video t=0.90s]")
    assert opens == 1

    opens = 0
    monkeypatch.setattr(video_module, "_seek_pick", forbid)
    monkeypatch.setattr(video_module, "_pick_frames", forbid)
    with pytest.raises(engine.LLMError, match="past the end"):
        _video_content(VideoFragment(video=clip, start=5.0, end=6.0), frames=2)
    assert opens == 1


def test_default_video_label_does_not_leak_filename(
    fake_llm, clip, tmp_path, test_session
):
    import shutil

    failed = tmp_path / "failed-grasp.mp4"
    passed = tmp_path / "success-grasp.mp4"
    shutil.copyfile(clip.get_fs_path(), failed)
    shutil.copyfile(clip.get_fs_path(), passed)

    f1 = VideoFragment(
        video=VideoFile.at(str(failed), session=test_session), start=0.0, end=1.0
    )
    f2 = VideoFragment(
        video=VideoFile.at(str(passed), session=test_session), start=0.0, end=1.0
    )
    fn = llm.complete("clip", "judge", frames=2).bind(
        BindContext(settings=Settings(llm="m"), target=None)
    )
    fn(f1)
    fn(f2)

    msg1 = fake_llm.calls[-2]["messages"][0]["content"]
    msg2 = fake_llm.calls[-1]["messages"][0]["content"]
    assert msg1 == msg2
    texts = [p["text"] for p in msg1 if p["type"] == "text"]
    assert all("grasp" not in t for t in texts)
    assert any(t.startswith("[video t=") for t in texts)


def test_build_messages_resizes_video_frames_without_upscaling(clip):
    fragment = VideoFragment(video=clip, start=0.0, end=1.0)
    content = build_messages("judge", fragment, frames=3, max_edge=16)[0]["content"]
    assert content[0] == {"type": "text", "text": "judge"}
    images = [p for p in content if p["type"] == "image_url"]
    assert len(images) == 3
    assert all(_decoded_jpeg(p).size == (16, 8) for p in images)

    unscaled = build_messages(None, fragment, frames=1)[0]["content"]
    assert _decoded_jpeg(unscaled[1]).size == (64, 32)


def test_video_fragment_with_type_text_is_not_decoded(tmp_path, test_session):
    fragment = _missing_fragment(tmp_path, test_session)
    content = build_messages(None, fragment, type_="text")[0]["content"]
    assert '"start":0.0' in content


def test_llm_spec_samples_default_frames(fake_llm, clip):
    fragment = VideoFragment(video=clip, start=0.0, end=1.0)
    spec = llm.classify("clip", into=["ok", "unsafe"])
    f = spec.bind(BindContext(settings=Settings(llm="m"), target=None))
    assert f(fragment) == "ok"
    content = fake_llm.calls[-1]["messages"][0]["content"]
    assert sum(p["type"] == "image_url" for p in content) == 8


def test_chain_on_error_null_keeps_rows_with_missing_video(
    fake_llm, clip, tmp_path, test_session
):
    fake_llm.text_response = "a robot arm"
    missing = _missing_fragment(tmp_path, test_session)
    ok = VideoFragment(video=clip, start=0.0, end=1.0)
    spec = llm.complete(
        "clip", "describe", frames=2, include_usage=True, on_error="null"
    )
    chain = (
        dc.read_values(idx=[0, 1], clip=[missing, ok], session=test_session)
        .settings(llm="m")
        .map(spec, output={"desc": str | None, "tok": Usage})
        .order_by("idx")
    )
    rows = chain.to_list("desc", "tok")
    assert rows[0] == (None, Usage())
    assert rows[1][0] == "a robot arm"
    assert rows[1][1].input_tokens == 11
    assert len(fake_llm.calls) == 1


def test_chain_on_error_raise_fails_on_missing_video(fake_llm, tmp_path, test_session):
    missing = _missing_fragment(tmp_path, test_session)
    chain = (
        dc.read_values(clip=[missing], session=test_session)
        .settings(llm="m")
        .map(desc=llm.complete("clip"))
    )
    with pytest.raises(FileError):
        chain.to_values("desc")


def test_chain_multi_camera_and_notes_with_optional_nulls(fake_llm, clip, test_session):
    top = VideoFragment(video=clip, start=0.0, end=0.5)
    wrist = VideoFragment(video=clip, start=0.5, end=1.0)
    chain = (
        dc.read_values(
            idx=[0, 1, 2],
            top=[top, top, None],
            wrist=[wrist, None, None],
            notes=["grasp attempt", None, None],
            session=test_session,
        )
        .settings(llm="m")
        .map(
            verdict=llm.classify(
                {"top": "top", "wrist": "wrist", "notes": "notes"},
                into=["ok", "unsafe"],
                frames=2,
            )
        )
        .order_by("idx")
    )
    assert chain.to_values("verdict") == ["ok", "ok", None]
    assert len(fake_llm.calls) == 2

    row0 = fake_llm.calls[0]["messages"][0]["content"]
    row0_texts = [p["text"] for p in row0 if p["type"] == "text"]
    assert sum(p["type"] == "image_url" for p in row0) == 4
    assert any(t.startswith("[top t=") for t in row0_texts)
    assert any(t.startswith("[wrist t=") for t in row0_texts)
    assert "[notes]\ngrasp attempt" in row0_texts

    row1 = fake_llm.calls[1]["messages"][0]["content"]
    row1_texts = [p["text"] for p in row1 if p["type"] == "text"]
    assert sum(p["type"] == "image_url" for p in row1) == 2
    assert any(t.startswith("[top t=") for t in row1_texts)
    assert not any("[wrist" in t or "[notes]" in t for t in row1_texts)


def test_chain_multi_col_dotted_paths_and_multi_signal_map(
    fake_llm, clip, test_session
):
    class Cameras(dc.DataModel):
        top: VideoFragment
        wrist: VideoFragment

    cams = Cameras(
        top=VideoFragment(video=clip, start=0.0, end=0.5),
        wrist=VideoFragment(video=clip, start=0.5, end=1.0),
    )
    chain = (
        dc.read_values(videos=[cams], notes=["check grasp"], session=test_session)
        .settings(llm="m")
        .map(
            verdict=llm.classify(
                ["videos.top", "videos.wrist"], into=["ok", "unsafe"], frames=1
            ),
            summary=llm.complete({"cam": "videos.top", "notes": "notes"}, frames=1),
        )
    )
    assert chain.to_list("verdict", "summary") == [("ok", "hello")]
    verdict_texts = [
        p["text"]
        for p in fake_llm.calls[0]["messages"][0]["content"]
        if p["type"] == "text"
    ]
    assert any(t.startswith("[videos.top t=") for t in verdict_texts)
    assert any(t.startswith("[videos.wrist t=") for t in verdict_texts)
    summary_texts = [
        p["text"]
        for p in fake_llm.calls[1]["messages"][0]["content"]
        if p["type"] == "text"
    ]
    assert any(t.startswith("[cam t=") for t in summary_texts)
    assert "[notes]\ncheck grasp" in summary_texts
