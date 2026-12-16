import math
import types
from collections.abc import Iterator
from unittest import mock

import cloudpickle
import pytest
from pydantic import BaseModel, create_model

from datachain import llm
from datachain.lib.file import (
    AudioFile,
    File,
    ImageFile,
    TextFile,
    VideoFile,
    VideoFragment,
    VideoFrame,
)
from datachain.lib.settings import Settings
from datachain.lib.udf import BindContext
from datachain.llm import engine
from datachain.llm.content import (
    Document,
    Image,
    Text,
    build_messages,
    build_multi_messages,
    resolve,
    to_text,
)
from datachain.llm.spec import LLMConfigError
from datachain.llm.types import Usage
from tests.llm_fakes import FakeLiteLLM


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLiteLLM()
    monkeypatch.setattr(engine, "_litellm", lambda: fake)
    return fake


class Scene(BaseModel):
    objects: list[str]
    risk: float


class Chunk(BaseModel):
    text: str


GEN = types.SimpleNamespace(is_output_batched=True, is_input_batched=False)  # .gen()


def bind(spec, target=None, **settings_kwargs):
    return spec.bind(BindContext(settings=Settings(**settings_kwargs), target=target))


def test_complete_default_output_is_str():
    assert llm.complete("text").output_type() is str


def test_complete_schema_output_is_model():
    assert llm.complete("text", schema=Scene).output_type() is Scene


def test_complete_list_schema_annotation_depends_on_verb():
    spec = llm.complete("text", schema=list[Chunk])
    assert spec.output_type() == list[Chunk]
    assert spec.return_annotation() == (list[Chunk] | None)  # .map(): list column
    assert spec.return_annotation(to_many=True) == Iterator[Chunk]  # .gen(): fan out


def test_classify_output_is_str():
    assert llm.classify("text", into=["a", "b"]).output_type() is str


def test_score_output_is_float():
    assert llm.score("text").output_type() is float


def test_embed_output_is_list_float():
    assert llm.embed("text").output_type() == list[float]


def test_spec_declares_input_column_and_return_type():
    import inspect

    spec = llm.complete("file", schema=Scene)
    assert spec.input_columns() == ["file"]
    f = bind(spec, llm="m")
    assert inspect.signature(f).return_annotation == (Scene | None)


def test_spec_declares_context_column():
    assert llm.complete("file", context="meta").input_columns() == ["file", "meta"]


def test_nested_column_name_is_supported():
    assert llm.complete("file.path").input_columns() == ["file.path"]


def test_per_call_model_overrides_settings(fake_llm):
    bind(llm.complete("t", llm="call/m"), llm="settings/m")("hi")
    assert fake_llm.calls[-1]["model"] == "call/m"


def test_settings_model_used(fake_llm):
    bind(llm.complete("t"), llm="settings/m")("hi")
    assert fake_llm.calls[-1]["model"] == "settings/m"


def test_missing_model_raises():
    with pytest.raises(LLMConfigError, match="no model configured"):
        bind(llm.complete("t"))


def test_llm_params_dict_forwarded(fake_llm):
    bind(llm.complete("t"), llm="m", llm_params={"api_key": "K", "api_base": "B"})("hi")
    assert fake_llm.calls[-1]["api_key"] == "K"
    assert fake_llm.calls[-1]["api_base"] == "B"


def test_llm_params_callable_resolved_at_call_time(fake_llm):
    resolved = []

    def factory():
        resolved.append(1)
        return {"api_key": "LAZY"}

    f = bind(llm.complete("t"), llm="m", llm_params=factory)
    assert not resolved  # not called at bind time
    f("hi")
    assert fake_llm.calls[-1]["api_key"] == "LAZY"
    assert resolved == [1]


def test_llm_params_callable_resolved_once_per_worker(fake_llm):
    resolved = []

    def factory():
        resolved.append(1)
        return {"api_key": "K"}

    f = bind(llm.complete("t"), llm="m", llm_params=factory)
    f("a")
    f("b")
    f("c")
    assert resolved == [1]  # resolved once, not once per row


def test_per_call_params_override_settings_params(fake_llm):
    f = bind(
        llm.complete("t", temperature=0.0),
        llm="m",
        llm_params={"temperature": 1.0},
    )
    f("hi")
    assert fake_llm.calls[-1]["temperature"] == 0.0


def test_fallback_forwarded(fake_llm):
    bind(llm.complete("t", fallback="openai/x"), llm="m")("hi")
    assert fake_llm.calls[-1]["fallbacks"] == ["openai/x"]


def test_fallback_list_forwarded(fake_llm):
    bind(llm.complete("t", fallback=["a", "b"]), llm="m")("hi")
    assert fake_llm.calls[-1]["fallbacks"] == ["a", "b"]


def test_structured_raises_on_unparsable_output(fake_llm):
    fake_llm.invalid_json_attempts = 1
    with pytest.raises(engine.LLMError, match="could not be parsed"):
        bind(llm.complete("t", schema=Scene), llm="m")("hi")
    assert len(fake_llm.calls) == 1


def test_retries_delegated_to_litellm(fake_llm):
    bind(llm.complete("t", retries=4), llm="m")("hi")
    assert fake_llm.calls[-1]["num_retries"] == 4


def test_complete_text(fake_llm):
    fake_llm.text_response = "a summary"
    assert bind(llm.complete("t", "summarize"), llm="m")("doc") == "a summary"


def test_classify_returns_a_category(fake_llm):
    out = bind(llm.classify("t", into=["accident", "normal"]), llm="m")("x")
    assert out in {"accident", "normal"}
    schema = fake_llm.calls[-1]["response_format"]
    assert schema.model_fields["category"].annotation.__args__ == ("accident", "normal")


def test_score_returns_float(fake_llm):
    out = bind(llm.score("t", "risk 0..1"), llm="m")("x")
    assert isinstance(out, float)


def test_score_rejects_non_finite(fake_llm):
    fake_llm.structured_overrides["LLMScore"] = '{"score": "nan"}'
    with pytest.raises(engine.LLMError):
        bind(llm.score("t", "x"), llm="m")("v")


def test_embed_returns_vector(fake_llm):
    fake_llm.embedding_response = [1.0, 2.0]
    out = bind(llm.embed("t"), llm="m")("x")
    assert out == [1.0, 2.0]
    assert fake_llm.embedding_calls[-1]["input"] == ["x"]


def test_complete_list_schema_returns_list(fake_llm):
    out = bind(llm.complete("t", schema=list[Chunk], prompt="split"), llm="m")("doc")
    assert isinstance(out, list)
    assert all(isinstance(c, Chunk) for c in out)


def test_list_schema_tolerates_bare_array_response(fake_llm):
    fake_llm.structured_overrides["LLMListOutput"] = '[{"text": "a"}, {"text": "b"}]'
    out = bind(llm.complete("t", schema=list[Chunk]), llm="m")("doc")
    assert [c.text for c in out] == ["a", "b"]


def test_list_schema_tolerates_double_encoded_items(fake_llm):
    fake_llm.structured_overrides["LLMListOutput"] = (
        '{"items": "[\\n  {\\"text\\": \\"a\\"},\\n  {\\"text\\": \\"b\\"}\\n]"}'
    )
    out = bind(llm.complete("t", schema=list[Chunk]), llm="m")("doc")
    assert [c.text for c in out] == ["a", "b"]


def test_list_schema_raises_on_invalid_double_encoded_items(fake_llm):
    fake_llm.structured_overrides["LLMListOutput"] = '{"items": "[{\\"nope\\": 1}]"}'
    with pytest.raises(engine.LLMError, match=r"list\[Chunk\]"):
        bind(llm.complete("t", schema=list[Chunk], retries=0), llm="m")("doc")


def test_list_schema_raises_on_unparsable_output(fake_llm):
    fake_llm.structured_overrides["LLMListOutput"] = "not a json list"
    with pytest.raises(engine.LLMError, match=r"list\[Chunk\]"):
        bind(llm.complete("t", schema=list[Chunk], retries=0), llm="m")("doc")


def test_classify_requires_categories():
    with pytest.raises(ValueError, match="non-empty list of strings"):
        llm.classify("t", into=[])


def test_classify_rejects_non_string_categories():
    with pytest.raises(ValueError, match="non-empty list of strings"):
        llm.classify("t", into=[1, 2])


def test_classify_rejects_duplicate_categories():
    with pytest.raises(ValueError, match="distinct"):
        llm.classify("t", into=["a", "a"])


def test_classify_rejects_string_into():
    with pytest.raises(ValueError, match="not a single string"):
        llm.classify("t", into="yes")


def test_complete_with_schema_kind():
    spec = llm.complete("t", schema=Scene)
    assert spec.kind == "complete"
    assert spec.schema is Scene


def _png() -> bytes:
    import io

    from PIL import Image as PILImage

    buf = io.BytesIO()
    PILImage.new("RGB", (2, 2), (1, 2, 3)).save(buf, format="PNG")
    return buf.getvalue()


def test_str_resolves_to_text():
    assert resolve("hi") == Text("hi")


def test_model_resolves_to_json_text():
    assert resolve(Scene(objects=["c"], risk=0.1)) == Text(
        '{"objects":["c"],"risk":0.1}'
    )


def test_text_file_resolves_to_text():
    tf = TextFile(path="a.txt", source="s3://x")
    with mock.patch.object(TextFile, "read_text", return_value="contents"):
        assert resolve(tf) == Text("contents")


def test_image_file_resolves_to_image_with_mime():
    img = ImageFile(path="a/pic.png", source="s3://x")
    with mock.patch.object(ImageFile, "read_bytes", return_value=b"PNGDATA"):
        c = resolve(img)
    assert isinstance(c, Image)
    assert c.mime == "image/png"


def test_image_file_without_extension_sniffed_from_bytes():
    img = ImageFile(path="snapshot", source="s3://x")
    with mock.patch.object(ImageFile, "read_bytes", return_value=_png()):
        assert resolve(img).mime == "image/png"


def test_image_file_unrecognized_bytes_rejected():
    img = ImageFile(path="snapshot", source="s3://x")
    with mock.patch.object(ImageFile, "read_bytes", return_value=b"x"):
        with pytest.raises(engine.LLMError, match="not a recognized image"):
            resolve(img)


def test_video_frame_resolves_to_jpeg_image():
    frame = VideoFrame(
        video=VideoFile(path="v.mp4", source="s3://x"), frame=0, timestamp=0.0
    )
    with mock.patch.object(VideoFrame, "read_bytes", return_value=b"JPG"):
        c = resolve(frame)
    assert isinstance(c, Image)
    assert c.mime == "image/jpeg"


def test_explicit_text_type_never_guessed_as_image():
    tf = TextFile(path="report.png", source="s3://x")  # image-looking name, but text
    with mock.patch.object(TextFile, "read_text", return_value="body"):
        assert resolve(tf) == Text("body")


def test_untyped_file_defaults_to_text_not_image():
    f = File(path="x.png", source="s3://x")  # untyped: no image auto-detection
    with mock.patch.object(File, "read_text", return_value="textual"):
        assert resolve(f) == Text("textual")


def test_audio_and_video_files_require_decoding():
    for f in (
        AudioFile(path="a.mp3", source="s3://x"),
        VideoFile(path="v.mp4", source="s3://x"),
    ):
        with pytest.raises(LLMConfigError, match="decode it"):
            resolve(f)
        for media_type in ("text", "image", "document"):
            with pytest.raises(LLMConfigError, match="decode it"):
                resolve(f, type_=media_type)  # type: ignore[arg-type]


def test_binary_file_as_text_errors():
    err = UnicodeDecodeError("utf-8", b"\x89", 0, 1, "bad")
    with mock.patch.object(File, "read_text", side_effect=err):
        with pytest.raises(engine.LLMError, match="looks binary"):
            resolve(File(path="data.bin", source="s3://x"))


def test_binary_bytes_as_text_errors():
    with pytest.raises(engine.LLMError, match="binary"):
        resolve(b"\x00\x01\xff not text")


def test_utf8_bytes_resolve_to_text():
    assert resolve(b"hello") == Text("hello")


def test_binary_error_hint_depends_on_context():
    # resolve() (complete) may set type; to_text() (embed/context) cannot
    with pytest.raises(engine.LLMError, match="type="):
        resolve(b"\x00\xff")
    with pytest.raises(engine.LLMError) as exc:
        to_text(b"\x00\xff")
    assert "type=" not in str(exc.value)


def test_type_image_on_bytes_sniffs_format():
    c = resolve(_png(), type_="image")
    assert isinstance(c, Image)
    assert c.mime == "image/png"


def test_type_image_on_non_image_bytes_errors():
    with pytest.raises(engine.LLMError, match="not a recognized image"):
        resolve(b"\x00\x01 not an image", type_="image")


def test_type_image_on_untyped_file_sniffs_bytes():
    f = File(path="blob", source="s3://x")  # no image extension -> sniff bytes
    with mock.patch.object(File, "read_bytes", return_value=_png()):
        c = resolve(f, type_="image")
    assert isinstance(c, Image)
    assert c.mime == "image/png"


def test_type_image_on_untyped_file_rejects_non_image():
    f = File(path="blob", source="s3://x")
    with mock.patch.object(File, "read_bytes", return_value=b"raw"):
        with pytest.raises(engine.LLMError, match="not a recognized image"):
            resolve(f, type_="image")


def test_type_document_on_pdf_bytes():
    c = resolve(b"%PDF-1.7\nbody", type_="document")
    assert isinstance(c, Document)
    part = c.as_part()
    assert part["type"] == "file"
    assert part["file"]["format"] == "application/pdf"
    assert part["file"]["file_data"].startswith("data:application/pdf;base64,")


def test_type_document_on_pdf_file():
    f = File(path="r.pdf", source="s3://x")
    with mock.patch.object(File, "read_bytes", return_value=b"%PDF-1.4 x"):
        c = resolve(f, type_="document")
    assert isinstance(c, Document)


def test_type_document_on_non_pdf_errors():
    with pytest.raises(engine.LLMError, match="expects a PDF"):
        resolve(b"not a pdf at all", type_="document")


def test_type_image_on_unsupported_value_type():
    for bad in (
        123,
        TextFile(path="a.txt", source="s3://x"),
        VideoFragment(
            video=VideoFile(path="v.mp4", source="s3://x"), start=0.0, end=1.0
        ),
    ):
        with pytest.raises(LLMConfigError, match="as an image"):
            resolve(bad, type_="image")


def test_type_document_on_unsupported_value_type():
    for bad in (
        "just text",
        TextFile(path="a.txt", source="s3://x"),
        ImageFile(path="a.png", source="s3://x"),
        VideoFrame(
            video=VideoFile(path="v.mp4", source="s3://x"), frame=0, timestamp=0.0
        ),
        VideoFragment(
            video=VideoFile(path="v.mp4", source="s3://x"), start=0.0, end=1.0
        ),
    ):
        with pytest.raises(LLMConfigError, match="as a document"):
            resolve(bad, type_="document")


def test_type_text_on_image_file_is_config_error():
    with pytest.raises(LLMConfigError, match="as text"):
        resolve(ImageFile(path="a.png", source="s3://x"), type_="text")


def test_build_messages_rejects_empty_input():
    with pytest.raises(engine.LLMError, match="empty message"):
        build_messages(None, "")


def test_type_text_forces_model_json():
    c = resolve(Scene(objects=[], risk=0.0), type_="text")
    assert c == Text('{"objects":[],"risk":0.0}')


def test_invalid_type_rejected_at_build_time():
    with pytest.raises(ValueError, match="type must be"):
        llm.complete("t", type="vidjo")


def test_build_messages_text_only_collapses_to_string():
    assert build_messages("hi", "world")[0]["content"] == "hi\n\nworld"


def test_build_messages_with_image_is_a_list():
    img = ImageFile(path="a/pic.jpg", source="s3://x")
    with mock.patch.object(ImageFile, "read_bytes", return_value=b"JPG"):
        msgs = build_messages("describe", img)
    assert isinstance(msgs[0]["content"], list)


def test_build_messages_appends_context():
    msgs = build_messages("p", "v", context=Scene(objects=["c"], risk=0.2))
    assert "Context:" in msgs[0]["content"]
    assert '"risk":0.2' in msgs[0]["content"]


def test_to_text_reads_text_file():
    tf = TextFile(path="a.txt", source="s3://x")
    with mock.patch.object(TextFile, "read_text", return_value="hello"):
        assert to_text(tf) == "hello"


def test_to_text_on_image_file_errors():
    with mock.patch.object(File, "read_text") as read_text:
        with pytest.raises(LLMConfigError, match="as text"):
            to_text(ImageFile(path="a.png", source="s3://x"))
    read_text.assert_not_called()


def test_document_passed_to_model(fake_llm):
    fake_llm.text_response = "summary"
    pdf = File(path="r.pdf", source="s3://x")
    with mock.patch.object(File, "read_bytes", return_value=b"%PDF-1.4 x"):
        out = bind(llm.complete("file", "summarize", type="document"), llm="m")(pdf)
    assert out == "summary"
    content = fake_llm.calls[-1]["messages"][0]["content"]
    assert any(p["type"] == "file" for p in content)


@pytest.mark.parametrize(
    "key", ["model", "messages", "input", "num_retries", "fallbacks", "response_format"]
)
def test_reserved_params_rejected(key):
    with pytest.raises(ValueError, match=r"managed by datachain\.llm"):
        llm.complete("c", **{key: "x"})


def test_col_equal_context_rejected():
    with pytest.raises(ValueError, match="different columns"):
        llm.complete("text", context="text")


def test_retries_must_be_int():
    with pytest.raises(ValueError, match="retries must be an int"):
        llm.complete("c", retries=1.5)


def test_retries_must_be_non_negative():
    with pytest.raises(ValueError, match="retries must be >= 0"):
        llm.complete("c", retries=-5)


def test_fallback_must_be_string_or_list_of_strings():
    with pytest.raises(ValueError, match="fallback must be"):
        llm.complete("c", fallback=123)
    with pytest.raises(ValueError, match="fallback must be"):
        llm.complete("c", fallback=["ok", 5])


def test_llm_params_callable_returning_non_dict_raises(fake_llm):
    f = bind(llm.complete("t"), llm="m", llm_params=lambda: ["not", "a", "dict"])
    with pytest.raises(TypeError, match="llm_params must resolve to a dict"):
        f("hi")


def test_identity_stable_across_param_dict_order():
    a = llm.complete("c", opt={"x": 1, "y": 2}).identity("m")
    b = llm.complete("c", opt={"y": 2, "x": 1}).identity("m")
    assert a == b


def test_canonical_orders_sets_and_dicts():
    from datachain.llm.spec import _canonical

    assert _canonical({"a", "b", "c"}) == _canonical({"c", "b", "a"})
    assert _canonical({"x": 1, "y": 2}) == _canonical({"y": 2, "x": 1})


def test_param_clobber_is_blocked(fake_llm):
    bind(llm.complete("t", "real prompt", temperature=0.0), llm="real/model")("hi")
    call = fake_llm.calls[-1]
    assert call["model"] == "real/model"
    assert call["messages"][0]["content"] == "real prompt\n\nhi"


def test_embed_empty_data_errors(fake_llm):
    fake_llm.embedding_empty = True
    with pytest.raises(engine.LLMError, match="no data"):
        bind(llm.embed("t"), llm="m")("x")


def test_empty_fallback_is_noop(fake_llm):
    bind(llm.complete("t", fallback=[]), llm="m")("hi")
    assert "fallbacks" not in fake_llm.calls[-1]


def test_structured_truncation_raises(fake_llm):
    fake_llm.finish_reason = "length"
    with pytest.raises(engine.LLMError, match="truncated"):
        bind(llm.complete("c", schema=Scene), llm="m")("hi")


def test_structured_accepts_fenced_json(fake_llm):
    fake_llm.structured_overrides["Scene"] = (
        '```json\n{"objects": [], "risk": 0.3}\n```'
    )
    out = bind(llm.complete("c", schema=Scene), llm="m")("hi")
    assert out.risk == 0.3


@pytest.mark.parametrize("bad", [list, dict, int, "Scene", list[int], Scene | None])
def test_invalid_schema_rejected(bad):
    with pytest.raises(TypeError, match="pydantic model"):
        llm.complete("t", schema=bad)


def test_usage_defaults():
    u = Usage()
    assert (u.input_tokens, u.output_tokens) == (0, 0)


def test_none_input_skips_model_call(fake_llm):
    assert bind(llm.complete("t", schema=Scene), llm="m")(None) is None
    assert bind(llm.score("t"), llm="m")(None) is None
    assert bind(llm.embed("t"), llm="m")(None) is None
    assert fake_llm.calls == []
    assert fake_llm.embedding_calls == []


def test_none_input_return_annotation_is_optional():
    assert llm.complete("t", schema=Scene).return_annotation() == (Scene | None)
    assert llm.score("t").return_annotation() == (float | None)


def test_none_input_with_usage_pairs_none_and_zero_usage(fake_llm):
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec = llm.complete("t", include_usage=True)
    value, usage = bind(spec, llm="m")(None)
    assert value is None
    assert (usage.input_tokens, usage.output_tokens) == (0, 0)
    assert fake_llm.calls == []


def test_none_input_in_gen_yields_no_rows(fake_llm):
    out = bind(llm.complete("t", schema=list[Chunk]), target=GEN, llm="m")(None)
    assert list(out) == []
    assert fake_llm.calls == []


def test_include_usage_return_annotation():
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        text = llm.complete("c", include_usage=True).return_annotation()
    assert text == tuple[str | None, Usage]
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        ann = llm.complete("c", schema=Scene, include_usage=True).return_annotation()
    assert ann == tuple[Scene | None, Usage]


def test_include_usage_list_return_annotation():
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec = llm.complete("c", schema=list[Scene], include_usage=True)
    assert spec.return_annotation() == tuple[list[Scene] | None, Usage]  # .map()
    gen = spec.return_annotation(to_many=True)  # .gen()
    assert gen == Iterator[tuple[Scene, Usage]]


def test_include_usage_runtime_pairs_value_and_usage(fake_llm):
    fake_llm.text_response = "hi"
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec = llm.complete("c", include_usage=True)
    value, usage = bind(spec, llm="m")("x")
    assert value == "hi"
    assert isinstance(usage, Usage)
    assert usage.input_tokens == 11
    assert usage.output_tokens == 7


def test_without_usage_returns_bare_value(fake_llm):
    fake_llm.text_response = "hi"
    assert bind(llm.complete("c"), llm="m")("x") == "hi"


def test_include_usage_gen_attributes_usage_to_first_row(fake_llm):
    fake_llm.structured_overrides["LLMListOutput"] = (
        '{"items": [{"objects": [], "risk": 0.1}, {"objects": [], "risk": 0.2}]}'
    )
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec = llm.complete("c", schema=list[Scene], include_usage=True)
    rows = bind(spec, target=GEN, llm="m")("x")  # .gen() fans out
    assert len(rows) == 2
    (i0, u0), (i1, u1) = rows
    assert isinstance(i0, Scene) and isinstance(i1, Scene)
    assert u0.input_tokens == 11
    assert (u1.input_tokens, u1.output_tokens) == (0, 0)


def test_list_schema_in_map_returns_list_value(fake_llm):
    value = bind(llm.complete("c", schema=list[Scene]), llm="m")("x")  # .map()
    assert isinstance(value, list)
    assert all(isinstance(s, Scene) for s in value)


def test_embed_usage_has_no_output_tokens(fake_llm):
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec = llm.embed("c", include_usage=True)
    _, usage = bind(spec, llm="m")("x")
    assert usage.input_tokens == 5
    assert usage.output_tokens == 0


def test_include_usage_in_identity():
    a = llm.complete("c").identity("m")
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        b = llm.complete("c", include_usage=True).identity("m")
    assert a != b


def test_context_appended_to_message():
    msgs = build_messages("p", "v", context=Scene(objects=["c"], risk=0.2))
    assert "Context:" in msgs[0]["content"]
    assert '"risk":0.2' in msgs[0]["content"]


def test_identity_changes_with_model():
    a = llm.complete("t", "p").identity("m1")
    b = llm.complete("t", "p").identity("m2")
    assert a != b


def test_identity_changes_with_prompt():
    a = llm.complete("t", "p").identity("m")
    b = llm.complete("t", "q").identity("m")
    assert a != b


def test_identity_changes_with_schema():
    class Other(BaseModel):
        a: int

    a = llm.complete("t", schema=Scene).identity("m")
    b = llm.complete("t", schema=Other).identity("m")
    assert a != b


def test_identity_changes_with_input_column():
    a = llm.complete("a", "p").identity("m")
    b = llm.complete("b", "p").identity("m")
    assert a != b


@pytest.mark.parametrize(
    ("a_spec", "b_spec"),
    [
        (llm.complete("t", "p"), llm.complete("t", "p", type="image")),
        (llm.complete("t", "p"), llm.complete("t", "p", context="ctx")),
    ],
)
def test_identity_changes_with_output_affecting_field(a_spec, b_spec):
    assert a_spec.identity("m") != b_spec.identity("m")


def test_retries_and_fallback_not_in_identity():
    base = llm.complete("t", "p").identity("m")
    assert llm.complete("t", "p", retries=5).identity("m") == base
    assert llm.complete("t", "p", fallback="x/y").identity("m") == base


def test_identity_changes_with_list_schema_fields():
    # Same class name, edited fields → must invalidate (the list[Model] path).
    a_model = create_model("Same", x=(int, ...))
    b_model = create_model("Same", x=(int, ...), y=(int, ...))
    a = llm.complete("t", schema=list[a_model]).identity("m")
    b = llm.complete("t", schema=list[b_model]).identity("m")
    assert a != b


def test_identity_changes_with_dict_llm_params():
    spec = llm.complete("t", "p")
    assert spec.identity("m", {"temperature": 0.0}) != spec.identity(
        "m", {"temperature": 1.0}
    )


def test_callable_llm_params_not_in_identity():
    # Callable llm_params is per-worker/runtime (e.g. credentials), not cache-keyed;
    # output-affecting params belong in the dict form or per-call kwargs.
    spec = llm.complete("t", "p")
    assert spec.identity("m", lambda: {"k": "v"}) == spec.identity("m")


def test_opaque_param_value_warns_about_unstable_cache_key():
    class Opaque:
        pass

    with pytest.warns(UserWarning, match="no stable repr"):
        llm.complete("t", client=Opaque()).identity("m")


def test_stable_param_values_do_not_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        llm.complete("t", temperature=0.0, opt={"a": 1}).identity("m")


def test_secret_params_not_in_identity():
    base = llm.complete("t", "p").identity("m")
    secret_keys = ("api_key", "api_token", "access_token", "client_secret")
    for k in secret_keys:
        assert llm.complete("t", "p", **{k: "SECRET"}).identity("m") == base
    # rotating a nested secret must not change the key
    a = llm.complete("t", "p", extra_headers={"Authorization": "OLD"}).identity("m")
    b = llm.complete("t", "p", extra_headers={"Authorization": "NEW"}).identity("m")
    assert a == b
    # max_tokens is output-affecting, not a secret
    assert llm.complete("t", "p", max_tokens=100).identity("m") != llm.complete(
        "t", "p", max_tokens=200
    ).identity("m")


def test_embed_object_style_data_item(fake_llm):
    fake_llm.embedding_as_object = True
    fake_llm.embedding_response = [0.1, 0.2]
    assert bind(llm.embed("c"), llm="m")("x") == [0.1, 0.2]


def test_retries_delegated_to_litellm_on_structured_path(fake_llm):
    bind(llm.complete("c", schema=Scene, retries=3), llm="m")("hi")
    assert fake_llm.calls[-1]["num_retries"] == 3


def test_provider_error_propagates(fake_llm):
    fake_llm.fatal_status = 500
    with pytest.raises(RuntimeError):
        bind(llm.complete("c", schema=Scene, retries=5), llm="m")("hi")
    assert len(fake_llm.calls) == 1


def test_fallback_engages_on_primary_failure(fake_llm):
    fake_llm.fail_models = {"primary/m"}
    fake_llm.text_response = "ok"
    out = bind(llm.complete("c", fallback="backup/m"), llm="primary/m")("x")
    assert out == "ok"
    assert fake_llm.calls[-1]["fallbacks"] == ["backup/m"]


def test_primary_failure_without_fallback_propagates(fake_llm):
    fake_llm.fail_models = {"primary/m"}
    with pytest.raises(RuntimeError):
        bind(llm.complete("c"), llm="primary/m")("x")


def test_param_value_changes_udf_hash():
    from datachain.lib.signal_schema import SignalSchema
    from datachain.lib.udf import Mapper
    from datachain.lib.udf_signature import UdfSignature

    def udf_hash(spec):
        f = bind(spec, llm="m")
        sign = UdfSignature.parse("", {"x": f}, None, None, None, False)
        return Mapper._create(sign, SignalSchema({"text": str})).hash()

    cold = udf_hash(llm.complete("text", temperature=0.0))
    hot = udf_hash(llm.complete("text", temperature=1.0))
    assert cold != hot


def test_bound_callable_is_picklable(fake_llm):
    f = bind(llm.complete("t", "p", schema=Scene), llm="m")
    restored = cloudpickle.loads(cloudpickle.dumps(f))
    assert isinstance(restored("hi"), Scene)


def test_settings_validates_llm_type():
    from datachain.lib.settings import SettingsError

    with pytest.raises(SettingsError, match="'llm' argument"):
        Settings(llm=123)


def test_settings_validates_llm_params_type():
    from datachain.lib.settings import SettingsError

    with pytest.raises(SettingsError, match="'llm_params' argument"):
        Settings(llm_params="nope")


def test_settings_llm_not_in_to_dict():
    # llm/llm_params are consumed at build time, never forwarded to the executor.
    assert "llm" not in Settings(llm="m").to_dict()
    assert "llm_params" not in Settings(llm_params={"k": 1}).to_dict()


def test_litellm_helper_returns_module():
    litellm = pytest.importorskip("litellm")
    assert engine._litellm() is litellm


def test_content_raises_on_no_choices():
    with pytest.raises(engine.LLMError, match="no choices"):
        engine._content(types.SimpleNamespace(choices=[]))


def test_content_raises_on_no_message():
    resp = types.SimpleNamespace(choices=[types.SimpleNamespace(message=None)])
    with pytest.raises(engine.LLMError, match="no message"):
        engine._content(resp)


def test_finish_reason_empty_on_no_choices():
    assert engine._finish_reason(types.SimpleNamespace(choices=[])) == ""


def test_multi_col_sequence_and_mapping_build_labeled_messages(fake_llm):
    spec = llm.complete(["q", "a"], "grade")
    assert spec.input_columns() == ["q", "a"]
    bind(spec, llm="m")("2+2", "4")
    assert fake_llm.calls[-1]["messages"] == [
        {"role": "user", "content": "grade\n\n[q]\n2+2\n\n[a]\n4"}
    ]

    png = b"\x89PNG\r\n\x1a\n"
    img = ImageFile(path="a.png", source="s3://x")
    with mock.patch.object(ImageFile, "read_bytes", return_value=png):
        msgs = build_multi_messages(
            "inspect",
            [("frame", img), ("notes", "ok"), ("empty", ""), ("missing", None)],
            context="meta",
        )
    content = msgs[0]["content"]
    assert content[0] == {"type": "text", "text": "inspect"}
    assert content[1] == {"type": "text", "text": "[frame]"}
    assert content[2]["type"] == "image_url"
    assert content[3] == {"type": "text", "text": "[notes]\nok"}
    assert content[4] == {"type": "text", "text": "[empty]\n"}
    assert content[5] == {"type": "text", "text": "Context:\nmeta"}
    assert len(content) == 6

    with pytest.raises(engine.LLMError, match="empty message"):
        build_multi_messages(None, [("a", ""), ("b", None)])
    with pytest.raises(engine.LLMError, match="empty message"):
        build_multi_messages(None, [("a", "   "), ("b", None)])


def test_multi_col_mapping_with_context_and_pickling(fake_llm):
    spec = llm.classify(
        {"question": "q", "answer": "a"}, into=["ok", "bad"], context="rubric"
    )
    assert spec.input_columns() == ["q", "a", "rubric"]
    f = bind(spec, llm="m")
    restored = cloudpickle.loads(cloudpickle.dumps(f))
    assert restored("2+2", "4", "exact match") == "ok"
    content = fake_llm.calls[-1]["messages"][0]["content"]
    assert "[question]\n2+2" in content
    assert "[answer]\n4" in content
    assert "Context:\nexact match" in content


def test_multi_col_partial_none_and_all_none(fake_llm):
    spec = llm.complete({"a": "col_a", "b": "col_b"}, "merge")
    f = bind(spec, llm="m")
    assert f("only a", None) == "hello"
    assert fake_llm.calls[-1]["messages"][0]["content"] == "merge\n\n[a]\nonly a"

    fake_llm.calls.clear()
    assert f(None, None) is None
    assert fake_llm.calls == []

    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec_usage = llm.complete(["a", "b"], include_usage=True)
    assert bind(spec_usage, llm="m")(None, None) == (None, Usage())

    spec_gen = llm.complete(["a", "b"], schema=list[Chunk])
    assert bind(spec_gen, target=GEN, llm="m")(None, None) == []


@pytest.mark.parametrize(
    ("fn", "kwargs", "match"),
    [
        (llm.complete, {"col": []}, "col sequence must not be empty"),
        (llm.complete, {"col": {}}, "col mapping must not be empty"),
        (llm.complete, {"col": b"ab"}, "col must be a column name"),
        (llm.complete, {"col": ["a", ""]}, "non-empty column names"),
        (llm.complete, {"col": {"": "a"}}, "non-empty string labels"),
        (llm.complete, {"col": {"x": ""}}, "non-empty string labels"),
        (llm.complete, {"col": ["a", "a"]}, "duplicate column names"),
        (llm.complete, {"col": {"x": "a", "y": "a"}}, "duplicate column names"),
        (llm.complete, {"col": ["a", "b"], "type": "image"}, "single column name"),
        (llm.complete, {"col": ["a", "b"], "context": "b"}, "different columns"),
        (llm.complete, {"col": ["a"], "context": ""}, "non-empty column name"),
        (llm.complete, {"col": "a", "context": ""}, "non-empty column name"),
        (llm.embed, {"col": ["a", "b"]}, "single column name"),
    ],
)
def test_multi_col_validation(fn, kwargs, match):
    with pytest.raises(ValueError, match=match):
        fn(**kwargs)


def test_multi_col_identity_order_labels_and_udf_hash():
    from datachain.lib.signal_schema import SignalSchema
    from datachain.lib.udf import Mapper
    from datachain.lib.udf_signature import UdfSignature

    cols = ["a", "b"]
    mapping = {"x": "a", "y": "b"}
    s_ab = llm.complete(cols, "p")
    s_ba = llm.complete(["b", "a"], "p")
    s_xy = llm.complete(mapping, "p")
    s_zy = llm.complete({"z": "a", "y": "b"}, "p")

    # Mutating caller containers after spec creation does not affect the spec.
    cols.append("c")
    mapping["w"] = "c"
    assert s_ab.input_columns() == ["a", "b"]
    assert s_xy.input_columns() == ["a", "b"]

    ids = {s.identity("m") for s in (s_ab, s_ba, s_xy, s_zy)}
    assert len(ids) == 4

    def udf_hash(spec):
        f = bind(spec, llm="m")
        sign = UdfSignature.parse(
            "", {"out": f}, None, spec.input_columns(), None, False
        )
        return Mapper._create(sign, SignalSchema({"a": str, "b": str})).hash()

    assert len({udf_hash(s) for s in (s_ab, s_ba, s_xy, s_zy)}) == 4


def test_multi_col_on_error_null(fake_llm):
    fake_llm.fail_models = {"m"}
    f = bind(llm.score({"a": "a", "b": "b"}, on_error="null"), llm="m")
    assert f("hello", "world") is None


def test_multi_col_equality_arity_and_bind_snapshot(fake_llm):
    import threading

    assert (
        llm.complete(["a", "b"])
        == llm.complete(("a", "b"))
        == llm.complete({"a": "a", "b": "b"})
    )

    class OpaqueClient:
        def __init__(self):
            self.lock = threading.RLock()

        def __repr__(self) -> str:
            return "OpaqueClient()"

    client = OpaqueClient()
    llm_params = {"extra_body": {"mode": "A"}}
    spec = llm.complete(
        ["a", "b"], "prompt A", temperature=0.1, extra_body={"k": [1]}, client=client
    )
    assert isinstance(spec.col, dict)
    spec.col["c"] = "extra"  # mutating live col dict must not break arity/identity
    f = bind(spec, llm="m", llm_params=llm_params)
    spec.prompt = "prompt B"
    spec.params["temperature"] = 0.9
    spec.params["extra_body"]["k"].append(2)
    llm_params["extra_body"]["mode"] = "B"

    with pytest.raises(TypeError, match="expected 2 positional arguments"):
        f("only_one")

    assert f("x", "y") == "hello"
    call = fake_llm.calls[-1]
    assert call["messages"][0]["content"].startswith("prompt A")
    assert call["temperature"] == 0.1
    assert call["extra_body"] == {"k": [1]}
    assert call["client"] is client

    # Nested llm_params dict is also snapshotted at bind time.
    llm_params2 = {"extra_body": {"mode": "A"}}
    f2 = bind(llm.complete("a"), llm="m", llm_params=llm_params2)
    llm_params2["extra_body"]["mode"] = "B"
    assert f2("x") == "hello"
    assert fake_llm.calls[-1]["extra_body"] == {"mode": "A"}


def test_multi_col_binary_bytes_error_does_not_suggest_type():
    with pytest.raises(engine.LLMError, match="decode it to text first") as exc:
        build_multi_messages(None, [("raw", b"\xff\xfe")])
    assert "type=" not in str(exc.value)


def test_on_error_null_identity_includes_retries_and_fallback():
    base_null = llm.complete("t", "p", on_error="null").identity("m")
    assert llm.complete("t", "p", on_error="null", retries=3).identity("m") != base_null
    assert (
        llm.complete("t", "p", on_error="null", fallback="backup").identity("m")
        != base_null
    )
    assert llm.complete("t", "p", on_error="null", fallback=["b1", "b2"]).identity(
        "m"
    ) != llm.complete("t", "p", on_error="null", fallback=["b2", "b1"]).identity("m")


def test_all_none_row_skips_llm_params_callback(fake_llm):
    calls = 0

    def get_creds():
        nonlocal calls
        calls += 1
        return {"api_key": "secret"}

    assert bind(llm.complete("t"), llm="m", llm_params=get_creds)(None) is None
    assert (
        bind(llm.complete(["a", "b"]), llm="m", llm_params=get_creds)(None, None)
        is None
    )
    assert calls == 0


def test_video_file_error_points_to_video_fragment():
    with pytest.raises(LLMConfigError, match="VideoFragment"):
        resolve(VideoFile(path="v.mp4", source="s3://x"))


def test_on_error_null_reraises_static_modality_mismatch(fake_llm):
    f_video = bind(llm.complete("v", on_error="null"), llm="m")
    with pytest.raises(LLMConfigError, match="VideoFragment"):
        f_video(VideoFile(path="v.mp4", source="s3://x"))

    f_audio = bind(llm.complete("a", on_error="null"), llm="m")
    with pytest.raises(LLMConfigError, match="decode it"):
        f_audio(AudioFile(path="a.mp3", source="s3://x"))

    f_img_type = bind(llm.complete("n", type="image", on_error="null"), llm="m")
    with pytest.raises(LLMConfigError, match="as an image"):
        f_img_type(123)

    f_doc_type = bind(llm.complete("s", type="document", on_error="null"), llm="m")
    with pytest.raises(LLMConfigError, match="as a document"):
        f_doc_type("not-a-file")
    assert fake_llm.calls == []


def test_embed_on_error_null_reraises_typed_media_files(fake_llm):
    f_embed = bind(llm.embed("c", on_error="null"), llm="m")
    with (
        mock.patch.object(File, "read_text") as read_text,
        mock.patch.object(File, "read_bytes") as read_bytes,
    ):
        with pytest.raises(LLMConfigError, match="as text"):
            f_embed(ImageFile(path="a.png", source="s3://x"))
        with pytest.raises(LLMConfigError, match="VideoFragment"):
            f_embed(VideoFile(path="v.mp4", source="s3://x"))
        with pytest.raises(LLMConfigError, match="decode it"):
            f_embed(AudioFile(path="a.mp3", source="s3://x"))
    read_text.assert_not_called()
    read_bytes.assert_not_called()
    assert fake_llm.embedding_calls == []


@pytest.mark.parametrize("field", ["frames", "max_edge"])
@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "8"])
def test_frames_and_max_edge_validated(field, bad):
    with pytest.raises(ValueError, match=f"{field} must be a positive int"):
        llm.complete("c", **{field: bad})


def test_on_error_validated():
    with pytest.raises(ValueError, match="on_error must be"):
        llm.complete("c", on_error="skip")  # type: ignore[arg-type]


def test_default_video_and_error_options_keep_identity_stable():
    expected = ("complete", "m", "p", None, None, "t", None, None, False, ())
    assert llm.complete("t", "p").identity("m") == expected
    assert llm.complete("t", "p", frames=8, max_edge=768).identity("m") == expected
    assert llm.complete("t", "p", on_error="raise").identity("m") == expected


@pytest.mark.parametrize(
    "kwargs", [{"frames": 4}, {"max_edge": 512}, {"on_error": "null"}]
)
def test_non_default_video_and_error_options_change_identity(kwargs):
    base = llm.complete("t", "p").identity("m")
    assert llm.complete("t", "p", **kwargs).identity("m") != base


def test_on_error_null_handles_row_failures_and_continues(fake_llm, caplog):
    fake_llm.fail_models = {"m"}
    with caplog.at_level("WARNING", logger="datachain"):
        assert (
            bind(llm.complete("c", schema=Scene, on_error="null"), llm="m")("x") is None
        )
    assert "llm.complete failed for a row" in caplog.text
    assert "RuntimeError: model m failed" in caplog.text
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        usage_spec = llm.complete("c", include_usage=True, on_error="null")
    assert bind(usage_spec, llm="m")("x") == (None, Usage())
    assert (
        bind(
            llm.complete("c", schema=list[Chunk], on_error="null"), target=GEN, llm="m"
        )("x")
        == []
    )
    fake_llm.fail_models.clear()

    f = bind(llm.classify("c", into=["a", "b"], on_error="null"), llm="m")
    fake_llm.fatal_status = 500
    assert f("x") is None
    fake_llm.fatal_status = None
    assert f("y") == "a"

    fake_llm.invalid_json_attempts = 1
    assert bind(llm.score("c", on_error="null"), llm="m")("x") is None

    fake_llm.calls.clear()
    assert bind(llm.complete("c", on_error="null"), llm="m")(b"\xff\xfe binary") is None
    assert fake_llm.calls == []
    assert bind(llm.embed("c", on_error="null"), llm="m")(b"\xff") is None
    with mock.patch.object(
        File,
        "read_text",
        side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"),
    ):
        assert (
            bind(llm.embed("c", on_error="null"), llm="m")(
                File(path="blob.bin", source="s3://x")
            )
            is None
        )
    assert fake_llm.embedding_calls == []


def test_on_error_raises_default_and_config_or_import_errors(fake_llm, monkeypatch):
    fake_llm.fail_models = {"m"}
    with pytest.raises(RuntimeError, match="model m failed"):
        bind(llm.complete("c"), llm="m")("x")

    with pytest.raises(LLMConfigError, match="no model configured"):
        bind(llm.complete("c", on_error="null"))

    def missing_litellm():
        raise ImportError("No module named 'litellm'")

    monkeypatch.setattr(engine, "_litellm", missing_litellm)
    with pytest.raises(ImportError, match="litellm"):
        bind(llm.complete("c", on_error="null"), llm="m")("x")


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 422])
def test_on_error_null_reraises_fatal_http_statuses(fake_llm, status):
    fake_llm.fatal_status = status
    for spec in (
        llm.complete("c", on_error="null"),
        llm.complete("c", schema=Scene, on_error="null"),
        llm.classify("c", into=["a", "b"], on_error="null"),
        llm.score("c", on_error="null"),
        llm.embed("c", on_error="null"),
    ):
        with pytest.raises(RuntimeError, match=f"http {status}"):
            bind(spec, llm="m")("x")

    with pytest.raises(RuntimeError, match=f"http {status}"):
        bind(
            llm.complete("c", schema=list[Chunk], on_error="null"),
            target=GEN,
            llm="m",
        )("x")


def test_on_error_null_reraises_response_status_and_named_fatal_errors(
    fake_llm, monkeypatch
):
    from datachain.lib.utils import DataChainParamsError

    class _RespError(Exception):
        def __init__(self, code: int) -> None:
            super().__init__(f"resp {code}")
            self.response = types.SimpleNamespace(status_code=code)

    fake_llm.completion = lambda **_kw: (_ for _ in ()).throw(_RespError(401))
    with pytest.raises(_RespError, match="resp 401"):
        bind(llm.complete("c", on_error="null"), llm="m")("x")

    for cls_name in (
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "BadRequestError",
        "InvalidRequestError",
        "UnprocessableEntityError",
        "BudgetExceededError",
        "UnsupportedParamsError",
        "LiteLLMUnknownProvider",
        "ModelNotMappedError",
    ):
        exc_cls = type(cls_name, (Exception,), {})
        fake_llm.completion = lambda *_a, _c=exc_cls, **_kw: (_ for _ in ()).throw(
            _c("fatal")
        )
        with pytest.raises(exc_cls, match="fatal"):
            bind(llm.complete("c", on_error="null"), llm="m")("x")

    for exc in (
        TypeError("bad kwarg type"),
        ValueError("invalid temperature"),
        LLMConfigError("bad config"),
        DataChainParamsError("bad param"),
    ):
        fake_llm.completion = lambda *_a, _e=exc, **_kw: (_ for _ in ()).throw(_e)
        with pytest.raises(type(exc)):
            bind(llm.complete("c", on_error="null"), llm="m")("x")

    # Invalid llm_params callback raises immediately even with on_error="null".
    fn = bind(
        llm.complete("c", on_error="null"), llm="m", llm_params=lambda: "not-dict"
    )
    with pytest.raises(TypeError, match="llm_params must resolve to a dict"):
        fn("x")

    # Missing input dependency (ImportError) during input prep still raises.
    monkeypatch.setattr(
        "datachain.llm.spec.build_messages",
        lambda *_a, **_kw: (_ for _ in ()).throw(ImportError("missing av")),
    )
    with pytest.raises(ImportError, match="missing av"):
        bind(llm.complete("c", on_error="null"), llm="m")("x")


def test_on_error_null_swallows_transient_provider_and_row_errors(
    fake_llm, monkeypatch
):
    from datachain import json as dc_json

    for status in (408, 429, 500, 502, 503, 504):
        fake_llm.fatal_status = status
        assert bind(llm.complete("c", on_error="null"), llm="m")("x") is None
        assert bind(llm.embed("c", on_error="null"), llm="m")("x") is None
    fake_llm.fatal_status = None

    # RateLimitError subclassing ValueError (like SyncRequestOverDeploymentTpmError)
    # and per-row BadRequest subclasses (ContextWindowExceededError) stay row errors.
    rate_limit_val_cls = type("RateLimitError", (ValueError,), {})
    sync_tpm_cls = type("SyncRequestOverDeploymentTpmError", (rate_limit_val_cls,), {})
    for cls_name, code in (
        ("RateLimitError", 429),
        ("Timeout", 408),
        ("APITimeoutError", 408),
        ("APIConnectionError", 503),
        ("InternalServerError", 500),
        ("ServiceUnavailableError", 503),
        ("BadGatewayError", 502),
        ("ContextWindowExceededError", 400),
        ("ContentPolicyViolationError", 400),
        ("ImageFetchError", 400),
    ):
        exc_cls = type(cls_name, (Exception,), {"status_code": code})
        fake_llm.completion = lambda *_a, _c=exc_cls, **_kw: (_ for _ in ()).throw(
            _c("transient/row")
        )
        assert bind(llm.complete("c", on_error="null"), llm="m")("x") is None

    fake_llm.completion = lambda **_kw: (_ for _ in ()).throw(
        sync_tpm_cls("tpm exceeded")
    )
    assert bind(llm.complete("c", on_error="null"), llm="m")("x") is None

    fake_llm.completion = lambda **_kw: (_ for _ in ()).throw(
        dc_json.JSONDecodeError[1]("bad", "x", 0)
    )
    assert bind(llm.complete("c", on_error="null"), llm="m")("x") is None

    # Per-row storage 404/403 during input reading returns None under on_error="null".
    class _StorageNotFoundError(Exception):
        status_code = 404

    monkeypatch.setattr(
        "datachain.llm.spec.build_messages",
        lambda *_a, **_kw: (_ for _ in ()).throw(_StorageNotFoundError("missing file")),
    )
    assert bind(llm.complete("c", on_error="null"), llm="m")("x") is None


def test_on_error_null_reraises_real_litellm_fatal_exceptions(fake_llm):
    httpx = pytest.importorskip("httpx")
    litellm = pytest.importorskip("litellm")
    le = litellm.exceptions

    for exc in (
        le.AuthenticationError("bad key", llm_provider="openai", model="m"),
        le.NotFoundError("unknown model", model="m", llm_provider="openai"),
        le.BadRequestError("bad request", model="m", llm_provider="openai"),
        le.UnprocessableEntityError(
            "invalid param",
            model="m",
            llm_provider="openai",
            response=httpx.Response(422, request=httpx.Request("POST", "http://x")),
        ),
        le.BudgetExceededError(10.0, 5.0, "budget exceeded"),
        le.UnsupportedParamsError("bad param", llm_provider="openai", model="m"),
        le.LiteLLMUnknownProvider(model="bogus/m"),
    ):
        fake_llm.completion = lambda *_a, _e=exc, **_kw: (_ for _ in ()).throw(_e)
        with pytest.raises(type(exc)):
            bind(llm.complete("c", on_error="null"), llm="m")("x")

    for row_exc in (
        le.RateLimitError("429", llm_provider="openai", model="m"),
        le.ContextWindowExceededError("too long", model="m", llm_provider="openai"),
        le.ContentPolicyViolationError("blocked", model="m", llm_provider="openai"),
        le.Timeout("timed out", model="m", llm_provider="openai"),
    ):
        fake_llm.completion = lambda *_a, _e=row_exc, **_kw: (_ for _ in ()).throw(_e)
        assert bind(llm.complete("c", on_error="null"), llm="m")("x") is None


def test_usage_reports_response_model(fake_llm):
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec = llm.complete("c", include_usage=True)
    _, usage_empty = bind(spec, llm="m")("x")
    assert usage_empty.model == ""
    assert (
        engine._usage(types.SimpleNamespace(model=mock.Mock(), usage=None)).model == ""
    )

    fake_llm.response_model = "backup/m-2026"
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec2 = llm.complete("c", include_usage=True)
    _, usage = bind(spec2, llm="m")("x")
    assert usage == Usage(input_tokens=11, output_tokens=7, model="backup/m-2026")
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        emb_spec = llm.embed("c", include_usage=True)
    _, emb_usage = bind(emb_spec, llm="m")("x")
    assert emb_usage.model == "backup/m-2026"


def test_include_usage_gen_reports_model_on_every_row(fake_llm):
    fake_llm.response_model = "m-1"
    fake_llm.structured_overrides["LLMListOutput"] = (
        '{"items": [{"objects": [], "risk": 0.1}, {"objects": [], "risk": 0.2}]}'
    )
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec = llm.complete("c", schema=list[Scene], include_usage=True)
    (_, u0), (_, u1) = bind(spec, target=GEN, llm="m")("x")
    assert (u0.input_tokens, u0.model) == (11, "m-1")
    assert (u1.input_tokens, u1.output_tokens, u1.model) == (0, 0, "m-1")


@pytest.mark.parametrize("v1_preregistered", [False, True])
def test_usage_v1_preserves_old_v0_signal_schema_deserialization(
    empty_model_store, v1_preregistered
):
    from datachain.lib.model_store import ModelStore
    from datachain.lib.signal_schema import SignalSchema

    old_usage = create_model(
        "Usage",
        __module__="datachain.llm.types",
        input_tokens=(int, 0),
        output_tokens=(int, 0),
    )
    old_v0_schema = SignalSchema({"tok": old_usage}).serialize()
    assert old_v0_schema["tok"] == "Usage"

    v1_schema = SignalSchema({"tok": Usage}).serialize()
    assert v1_schema["tok"] == "Usage@v1"

    ModelStore.store.clear()
    if v1_preregistered:
        ModelStore.register(Usage)

    restored_v0 = SignalSchema.deserialize(old_v0_schema).values["tok"]
    assert list(restored_v0.model_fields) == ["input_tokens", "output_tokens"]
    assert ModelStore.get("Usage", 1, module="datachain.llm.types") is Usage

    restored_v1 = SignalSchema.deserialize(v1_schema).values["tok"]
    assert restored_v1 is Usage
    assert list(restored_v1.model_fields) == [
        "input_tokens",
        "output_tokens",
        "model",
        "cache_read_tokens",
        "reasoning_tokens",
        "cost_usd",
    ]


def test_include_usage_emits_deprecation_warning():
    from datachain.lib.settings import Settings
    from datachain.lib.udf import BindContext

    for fn, args, kwargs in (
        (llm.complete, ("c",), {"include_usage": True}),
        (llm.classify, ("c", ["a", "b"]), {"include_usage": True}),
        (llm.score, ("c",), {"include_usage": True}),
        (llm.embed, ("c",), {"include_usage": True}),
    ):
        with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)") as rec:
            spec = fn(*args, **kwargs)
        assert spec.include_usage is True
        assert rec[0].filename == __file__
        # Binding snapshots via dataclasses.replace() and must not double-warn.
        spec.bind(BindContext(settings=Settings(llm="openai/gpt-4o-mini")))


def test_usage_spec_validation():
    assert llm.usage().signal is None
    assert llm.usage("grade").signal == "grade"
    assert llm.usage().output_count == 1
    assert llm.usage().input_columns() == []

    for bad in ("", 123):
        with pytest.raises(ValueError, match="non-empty column name"):
            llm.usage(bad)  # type: ignore[arg-type]


def test_sum_usage_aggregation_and_cost_propagation():
    from datachain.llm.types import _INT64_MAX, sum_usage

    assert sum_usage([]) == sum_usage([None, None]) == Usage()

    u1 = Usage(
        input_tokens=10,
        output_tokens=5,
        model="openai/gpt-4o-mini",
        cache_read_tokens=4,
        reasoning_tokens=2,
        cost_usd=0.01,
    )
    u2 = Usage(
        input_tokens=20,
        output_tokens=8,
        model="openai/gpt-4o-mini",
        cache_read_tokens=6,
        cost_usd=0.02,
    )
    same = sum_usage([u1, u2])
    assert same.cost_usd == pytest.approx(0.03)
    assert same.model_copy(update={"cost_usd": None}) == Usage(
        input_tokens=30,
        output_tokens=13,
        model="openai/gpt-4o-mini",
        cache_read_tokens=10,
        reasoning_tokens=2,
    )

    # Distinct/empty models clear .model; None cost or None slot clears cost_usd.
    u3 = Usage(input_tokens=5, output_tokens=0, model="openai/text-embedding-3-small")
    assert sum_usage([u1, u3]) == Usage(
        input_tokens=15,
        output_tokens=5,
        model="",
        cache_read_tokens=4,
        reasoning_tokens=2,
    )
    assert sum_usage([u1, None]) == Usage(
        input_tokens=10,
        output_tokens=5,
        model="openai/gpt-4o-mini",
        cache_read_tokens=4,
        reasoning_tokens=2,
    )
    assert (
        sum_usage([u1, Usage(input_tokens=3, output_tokens=1, cost_usd=0.01)]).model
        == ""
    )

    # Plain usages keep optional fields None; overflow caps tokens and clears cost.
    assert sum_usage(
        [
            Usage(input_tokens=10, output_tokens=5, model="m"),
            Usage(input_tokens=20, output_tokens=3, model="m"),
        ]
    ) == Usage(input_tokens=30, output_tokens=8, model="m")
    overflow = sum_usage(
        [
            Usage(input_tokens=_INT64_MAX, output_tokens=1, cost_usd=1e308),
            Usage(input_tokens=10, output_tokens=1, cost_usd=1e308),
        ]
    )
    assert overflow.input_tokens == _INT64_MAX and overflow.cost_usd is None


def test_usage_collector_shared_bind_pickle_and_cycle(test_session):
    import cloudpickle

    import datachain as dc
    from datachain.lib.settings import Settings
    from datachain.lib.udf import BindContext, Mapper
    from datachain.lib.utils import DataChainParamsError
    from datachain.llm.types import get_usage_collector

    # Shared collector is created once per BindContext.shared and survives cloudpickle
    # with preserved identity across sibling closures while starting with empty state.
    siblings = {"a": llm.complete("text"), "u": llm.usage()}
    shared: dict = {}
    ctx_a = BindContext(
        settings=Settings(llm="m"),
        target=Mapper,
        output_name="a",
        siblings=siblings,
        shared=shared,
    )
    ctx_u = BindContext(
        settings=Settings(llm="m"),
        target=Mapper,
        output_name="u",
        siblings=siblings,
        shared=shared,
    )
    c1 = get_usage_collector(ctx_a)
    c2 = get_usage_collector(ctx_u)
    assert c1 is not None and c1 is c2
    assert llm.usage().bind_columns(ctx_u) == ["a"]
    c1.record("a", Usage(input_tokens=5, output_tokens=2, model="m"))

    read_fn = llm.usage().bind(ctx_u)
    assert read_fn("ignored") == Usage(input_tokens=5, output_tokens=2, model="m")
    c_unpickled, read_unpickled = cloudpickle.loads(cloudpickle.dumps((c1, read_fn)))
    assert read_unpickled("ignored") == Usage()
    c_unpickled.record("a", Usage(input_tokens=9, output_tokens=1, model="m"))
    assert read_unpickled("ignored") == Usage(
        input_tokens=9, output_tokens=1, model="m"
    )

    # Without shared dict (direct BindContext misuse), UsageSpec.bind rejects cleanly.
    with pytest.raises(DataChainParamsError, match=r"only supported inside \.map"):
        llm.usage().bind(
            BindContext(
                settings=Settings(llm="m"),
                target=Mapper,
                output_name="u",
                siblings=siblings,
            )
        )

    # Cyclic dependency (producer reading usage column) is caught by _MultiSignalMapper.
    chain = dc.read_values(text=["hi"], session=test_session).settings(llm="m")
    with pytest.raises(ValueError, match="Cyclic dependency"):
        chain.map(summary=llm.complete("cost"), cost=llm.usage())


def test_engine_usage_edge_cases_and_gen_rest_cost(fake_llm, monkeypatch):
    from dataclasses import dataclass
    from types import SimpleNamespace

    from datachain.llm import engine
    from datachain.llm.types import sum_usage

    # 1) output_tokens_details fallback when completion_tokens_details lacks reasoning.
    resp1 = SimpleNamespace(
        model="m-1",
        usage={
            "prompt_tokens": 54,
            "completion_tokens": 15,
            "completion_tokens_details": {"audio_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 8},
        },
        _hidden_params={"response_cost": 0.002},
    )
    assert engine._usage(resp1) == Usage(
        input_tokens=54,
        output_tokens=15,
        model="m-1",
        reasoning_tokens=8,
        cost_usd=0.002,
    )

    # 2) input_tokens/output_tokens fallback + dict validation of bad values.
    resp2 = SimpleNamespace(
        model="m-2",
        usage={
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "input_tokens": 54,
            "output_tokens": 15,
            "input_tokens_details": {"cached_tokens": 8},
        },
    )
    assert engine._usage(resp2) == Usage(
        input_tokens=54, output_tokens=15, model="m-2", cache_read_tokens=8
    )
    bad = SimpleNamespace(
        model="m",
        usage={
            "prompt_tokens": -3,
            "completion_tokens": True,
            "cache_read_tokens": -1,
            "reasoning_tokens": 10**400,
            "cost_usd": -0.5,
        },
    )
    assert engine._usage(bad) == Usage(input_tokens=0, output_tokens=0, model="m")

    # 3) Deprecated .gen(include_usage=True) sets cost_usd=0.0 on rows 1..N-1.
    orig_completion = fake_llm.completion

    def _costed_completion(**kw):
        resp = orig_completion(**kw)
        resp._hidden_params = {"response_cost": 0.01}
        return resp

    fake_llm.response_model = "m-1"
    fake_llm.structured_overrides["LLMListOutput"] = (
        '{"items": [{"objects": [], "risk": 0.1}, {"objects": [], "risk": 0.2}]}'
    )
    monkeypatch.setattr(fake_llm, "completion", _costed_completion)
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec = llm.complete("c", schema=list[Scene], include_usage=True)
    (_, u0), (_, u1) = bind(spec, target=GEN, llm="m")("x")
    assert u0.cost_usd == 0.01 and u1.cost_usd == 0.0
    assert sum_usage([u0, u1]).cost_usd == pytest.approx(0.01)

    # 4) embed() normalizes output_tokens to 0; malformed responses attach usage.
    def _fake_embed(**_kw):
        return SimpleNamespace(
            data=[{"embedding": [0.5, 0.25]}],
            model="hf/embed",
            usage={"prompt_tokens": 2, "completion_tokens": 2},
        )

    monkeypatch.setattr(
        engine, "_litellm", lambda: SimpleNamespace(embedding=_fake_embed)
    )
    vec, emb_u = engine.embed("hf/embed", "hi", 0, None, {})
    assert vec == [0.5, 0.25]
    assert emb_u == Usage(input_tokens=2, output_tokens=0, model="hf/embed")

    bad_resp = SimpleNamespace(
        choices=[],
        data=[],
        usage=SimpleNamespace(prompt_tokens=45, completion_tokens=0),
        model="m-1",
        _hidden_params={"response_cost": 0.42},
    )
    monkeypatch.setattr(
        engine,
        "_litellm",
        lambda: SimpleNamespace(
            completion=lambda **_kw: bad_resp, embedding=lambda **_kw: bad_resp
        ),
    )
    for fn, args in (
        (
            engine.complete_text,
            ("m-1", [{"role": "user", "content": "hi"}], 0, None, {}),
        ),
        (engine.embed, ("m-1", "hi", 0, None, {})),
    ):
        with pytest.raises(llm.LLMError) as exc_info:
            fn(*args)
        err_u = getattr(exc_info.value, "usage", None)
        assert isinstance(err_u, Usage)
        assert err_u.input_tokens == 45 and err_u.cost_usd == pytest.approx(0.42)

    # 5) Frozen exception is never masked by _attach_usage().
    @dataclass(frozen=True)
    class _FrozenError(Exception):
        msg: str

    ok_resp = SimpleNamespace(
        model="m-1",
        usage={"prompt_tokens": 3, "completion_tokens": 1},
        choices=[
            SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="x"))
        ],
    )
    monkeypatch.setattr(
        engine, "_litellm", lambda: SimpleNamespace(completion=lambda **_kw: ok_resp)
    )
    with pytest.raises(_FrozenError):
        engine._complete_and_parse(
            {}, lambda _c: (_ for _ in ()).throw(_FrozenError("boom")), "x"
        )

    # 6) _UsageCollector unpickles on protocol 0; pricing keys stay hashed.
    import pickle

    from datachain.llm.types import _UsageCollector

    c0 = pickle.loads(pickle.dumps(_UsageCollector(), protocol=0))  # noqa: S301
    c0.reset("a")
    c0.record("a", Usage(input_tokens=3))
    assert c0.read(["a"]).input_tokens == 3
    s1 = llm.complete("c", prompt="p", input_cost_per_token=0.01)
    s2 = llm.complete("c", prompt="p", input_cost_per_token=0.02)
    assert s1.identity("m") != s2.identity("m")


def test_usage_compat_v0_model_store_resolution(empty_model_store):
    from datachain.lib.data_model import DataModel
    from datachain.lib.model_store import ModelStore
    from datachain.lib.signal_schema import SignalSchema
    from datachain.llm.types import _UsageV0

    ModelStore.register(Usage)
    assert issubclass(Usage, DataModel)
    assert ModelStore.get_name(Usage) == "Usage@v1"
    assert ModelStore.get_name(_UsageV0) == "Usage"
    assert Usage._compat_versions == (_UsageV0,)
    assert "_UsageV0" not in ModelStore.store

    v0_schema = SignalSchema({"tok": _UsageV0}).serialize()
    assert v0_schema["tok"] == "Usage"
    assert list(v0_schema["_custom_types"]["Usage"]["fields"]) == [
        "input_tokens",
        "output_tokens",
    ]

    ModelStore.store.clear()
    assert ModelStore.get("Usage", 0) is _UsageV0
    assert ModelStore.get("Usage", 1) is Usage
    assert ModelStore.get("Usage", 999) is None
    assert "_UsageV0" not in ModelStore.store

    # Clearing ModelStore.store and registering Usage restores compat versions too.
    ModelStore.store.clear()
    ModelStore.register(Usage)
    assert ModelStore.get("Usage", 0, autoload=False) is _UsageV0
    assert ModelStore.get("Usage", 1, autoload=False) is Usage
    assert ModelStore.get("Usage", 0, module="user_models") is not _UsageV0


def test_usage_compat_v0_dataset_deserializes_into_usage_v1(
    test_session, empty_model_store
):
    import datachain as dc
    from datachain.lib.model_store import ModelStore
    from datachain.llm.types import _UsageV0

    old_usage = create_model(
        "Usage",
        __module__="datachain.llm.types",
        input_tokens=(int, 0),
        output_tokens=(int, 0),
    )
    dc.read_values(
        id=[1, 2],
        tok=[
            old_usage(input_tokens=11, output_tokens=7),
            old_usage(input_tokens=4, output_tokens=2),
        ],
        opt_tok=[old_usage(input_tokens=3, output_tokens=1), None],
        toks=[[old_usage(input_tokens=6, output_tokens=5)], []],
        output={
            "id": int,
            "tok": old_usage,
            "opt_tok": old_usage | None,
            "toks": list[old_usage],
        },
        session=test_session,
    ).save("legacy_usage_v0")

    ModelStore.store.clear()
    reloaded = dc.read_dataset("legacy_usage_v0", session=test_session)
    assert reloaded.schema["tok"] is _UsageV0
    rows = sorted(reloaded.to_list("id", "tok", "opt_tok", "toks"), key=lambda r: r[0])
    (_, u1, opt1, list1), (_, u2, opt2, list2) = rows
    for u in (u1, u2, opt1, *list1):
        assert isinstance(u, dc.llm.Usage)
        assert type(u) is dc.llm.Usage
        assert u.model == ""
        assert u.cache_read_tokens is None
        assert u.reasoning_tokens is None
        assert u.cost_usd is None
    assert u1 == Usage(input_tokens=11, output_tokens=7)
    assert u2 == Usage(input_tokens=4, output_tokens=2)
    assert opt1 == Usage(input_tokens=3, output_tokens=1)
    assert opt2 is None
    assert list1 == [Usage(input_tokens=6, output_tokens=5)]
    assert list2 == []

    def get_in(tok: Usage) -> int:
        return tok.input_tokens

    assert sorted(reloaded.map(t=get_in).to_values("t")) == [4, 11]
    assert reloaded.sum("tok.input_tokens") == 15


def test_compat_hook_ignores_user_model_with_to_compat_method(test_session):
    import datachain as dc
    from datachain.lib.data_model import DataModel

    calls: list[int] = []

    class UserModelWithToCompat(DataModel):
        value: int = 0

        def _to_compat(self):
            calls.append(self.value)
            raise AssertionError("user _to_compat must not be invoked")

    chain = dc.read_values(
        id=[1, 2],
        item=[UserModelWithToCompat(value=10), UserModelWithToCompat(value=20)],
        opt_item=[UserModelWithToCompat(value=30), None],
        items=[[UserModelWithToCompat(value=40)], []],
        output={
            "id": int,
            "item": UserModelWithToCompat,
            "opt_item": UserModelWithToCompat | None,
            "items": list[UserModelWithToCompat],
        },
        session=test_session,
    ).save("user_model_to_compat")

    rows = sorted(chain.to_list("id", "item", "opt_item", "items"), key=lambda r: r[0])
    assert calls == []
    assert rows == [
        (
            1,
            UserModelWithToCompat(value=10),
            UserModelWithToCompat(value=30),
            [UserModelWithToCompat(value=40)],
        ),
        (2, UserModelWithToCompat(value=20), None, []),
    ]


def test_legacy_usage_v0_passthrough_udf_preserves_neighbor_columns(
    test_session, empty_model_store
):
    import datachain as dc
    from datachain.lib.model_store import ModelStore
    from datachain.llm.types import _UsageV0

    old_usage = create_model(
        "Usage",
        __module__="datachain.llm.types",
        input_tokens=(int, 0),
        output_tokens=(int, 0),
    )
    dc.read_values(
        id=[1, 2],
        tok=[
            old_usage(input_tokens=3, output_tokens=2),
            old_usage(input_tokens=8, output_tokens=5),
        ],
        opt_tok=[old_usage(input_tokens=1, output_tokens=4), None],
        toks=[[old_usage(input_tokens=7, output_tokens=6)], []],
        output={
            "id": int,
            "tok": old_usage,
            "opt_tok": old_usage | None,
            "toks": list[old_usage],
        },
        session=test_session,
    ).save("legacy_v0_passthrough_src")

    ModelStore.store.clear()
    legacy = dc.read_dataset("legacy_v0_passthrough_src", session=test_session)
    assert legacy.schema["tok"] is _UsageV0

    # Passing legacy _UsageV0 + neighbor column through .map() upgrades output
    # schema to Usage without shifting/truncating neighbor columns.
    mapped = legacy.map(
        lambda id, tok: (tok, f"kept-{id}"),
        params=["id", "tok"],
        output={"copy": legacy.schema["tok"], "label": str},
    ).save("legacy_v0_passthrough_out")
    assert mapped.schema["copy"] is Usage
    rows = sorted(mapped.to_list("id", "copy", "label"), key=lambda r: r[0])
    assert rows == [
        (1, Usage(input_tokens=3, output_tokens=2), "kept-1"),
        (2, Usage(input_tokens=8, output_tokens=5), "kept-2"),
    ]
    assert all(type(u) is Usage for _, u, _ in rows)

    # Optional and list legacy compat annotations also upgrade cleanly with neighbors.
    opt_mapped = legacy.map(
        lambda id, opt_tok, toks: (opt_tok, toks, f"side-{id}"),
        params=["id", "opt_tok", "toks"],
        output={
            "opt_copy": legacy.schema["opt_tok"],
            "list_copy": legacy.schema["toks"],
            "label": str,
        },
    ).save("legacy_v0_passthrough_opt_list")
    assert opt_mapped.schema["opt_copy"] == (Usage | None)
    assert opt_mapped.schema["list_copy"] == list[Usage]
    opt_rows = sorted(
        opt_mapped.to_list("id", "opt_copy", "list_copy", "label"), key=lambda r: r[0]
    )
    assert opt_rows == [
        (
            1,
            Usage(input_tokens=1, output_tokens=4),
            [Usage(input_tokens=7, output_tokens=6)],
            "side-1",
        ),
        (2, None, [], "side-2"),
    ]

    # Generator passthrough outputting the legacy schema also preserves neighbors.
    def gen_pass(id, tok):
        yield id, tok, f"gen-{id}"

    generated = legacy.gen(
        gen_pass,
        params=["id", "tok"],
        output={"id": int, "tok": legacy.schema["tok"], "label": str},
    )
    assert generated.schema["tok"] is Usage
    assert sorted(generated.to_list("id", "tok", "label"), key=lambda r: r[0]) == [
        (1, Usage(input_tokens=3, output_tokens=2), "gen-1"),
        (2, Usage(input_tokens=8, output_tokens=5), "gen-2"),
    ]


def test_emitting_real_usage_v0_preserves_neighbor_columns(
    test_session, empty_model_store
):
    import datachain as dc
    from datachain.lib.convert.flatten import flatten
    from datachain.lib.model_store import ModelStore
    from datachain.llm.types import _UsageV0

    assert flatten(_UsageV0(input_tokens=5, output_tokens=3)) == (
        5,
        3,
        "",
        None,
        None,
        None,
    )

    # Direct read_values emitting a real _UsageV0 instance keeps neighbor columns.
    direct = dc.read_values(
        id=[1],
        tok=[_UsageV0(input_tokens=5, output_tokens=3)],
        lbl=["a"],
        output={"id": int, "tok": _UsageV0, "lbl": str},
        session=test_session,
    ).save("real_v0_direct")
    assert direct.schema["tok"] is Usage
    assert direct.to_list("id", "tok", "lbl") == [
        (1, Usage(input_tokens=5, output_tokens=3), "a")
    ]

    # Nested model holding legacy Usage keeps _UsageV0 inside Wrap; extracting
    # box.tok into a compat output column must upgrade before flattening.
    old_usage = create_model(
        "Usage",
        __module__="datachain.llm.types",
        input_tokens=(int, 0),
        output_tokens=(int, 0),
    )
    wrap = create_model("Wrap", tok=(old_usage, ...))
    dc.read_values(
        id=[1],
        box=[wrap(tok=old_usage(input_tokens=5, output_tokens=3))],
        output={"id": int, "box": wrap},
        session=test_session,
    ).save("legacy_v0_nested_wrap")

    ModelStore.store.clear()
    legacy = dc.read_dataset("legacy_v0_nested_wrap", session=test_session)
    legacy_tok_type = legacy.schema["box"].model_fields["tok"].annotation
    assert legacy_tok_type is _UsageV0

    mapped = legacy.map(
        lambda box: (box.tok, "neighbor"),
        params=["box"],
        output={"copy": legacy_tok_type, "label": str},
    ).save("legacy_v0_nested_out")
    assert mapped.schema["copy"] is Usage
    rows = mapped.to_list("copy", "label")
    assert len(rows) == 1
    copy, label = rows[0]
    assert type(copy) is Usage
    assert copy == Usage(input_tokens=5, output_tokens=3)
    assert copy.model == ""
    assert label == "neighbor"


def test_legacy_usage_v0_typed_collection_and_union_udf_params(
    test_session, empty_model_store
):
    import datachain as dc
    from datachain.lib.model_store import ModelStore
    from datachain.llm.types import _UsageV0

    old_usage = create_model(
        "Usage",
        __module__="datachain.llm.types",
        input_tokens=(int, 0),
        output_tokens=(int, 0),
    )
    dc.read_values(
        id=[1, 2],
        toks=[[old_usage(input_tokens=6, output_tokens=5)], []],
        tok_map=[{"a": old_usage(input_tokens=9, output_tokens=1)}, {}],
        tok_or_int=[old_usage(input_tokens=2, output_tokens=3), 42],
        output={
            "id": int,
            "toks": list[old_usage],
            "tok_map": dict[str, old_usage],
            "tok_or_int": old_usage | int,
        },
        session=test_session,
    ).save("legacy_v0_typed_params")

    ModelStore.store.clear()
    reloaded = dc.read_dataset("legacy_v0_typed_params", session=test_session)
    assert reloaded.schema["toks"] == list[_UsageV0]
    assert reloaded.schema["tok_map"] == dict[str, _UsageV0]
    assert reloaded.schema["tok_or_int"] == (_UsageV0 | int)

    def sum_list(toks: list[Usage]) -> int:
        assert all(type(u) is Usage for u in toks)
        return sum(u.input_tokens for u in toks)

    def sum_map(tok_map: dict[str, Usage]) -> int:
        assert all(type(u) is Usage for u in tok_map.values())
        return sum(u.input_tokens for u in tok_map.values())

    def extract_union(tok_or_int: Usage | int) -> int:
        if isinstance(tok_or_int, int):
            return tok_or_int
        assert type(tok_or_int) is Usage
        return tok_or_int.input_tokens

    out = reloaded.map(
        list_in=sum_list,
        map_in=sum_map,
        union_in=extract_union,
    )
    assert sorted(
        out.to_list("id", "list_in", "map_in", "union_in"), key=lambda r: r[0]
    ) == [(1, 6, 9, 2), (2, 0, 0, 42)]


def test_usage_spec_fill_map_bind_context_and_edge_cases():
    from datachain import evals
    from datachain.lib.settings import Settings
    from datachain.lib.udf import BindContext, Mapper
    from datachain.lib.utils import DataChainParamsError
    from datachain.llm.types import get_usage_collector, sum_usage

    # Simulate fill_map_chain() BindContext: Mapper, output_name, siblings, shared.
    def _helper(text: str) -> int:
        return len(text)

    signal_map = {
        "answer": llm.complete("text", "Answer"),
        "grade": evals.judge("answer", "Is it good?"),
        "helper": _helper,
        "cost": llm.usage(),
        "grade_cost": llm.usage("grade"),
    }
    shared: dict = {}
    ctx_answer = BindContext(
        settings=Settings(llm="m"),
        target=Mapper,
        output_name="answer",
        siblings=signal_map,
        shared=shared,
    )
    ctx_grade = BindContext(
        settings=Settings(llm="m"),
        target=Mapper,
        output_name="grade",
        siblings=signal_map,
        shared=shared,
    )
    ctx_cost = BindContext(
        settings=Settings(llm="m"),
        target=Mapper,
        output_name="cost",
        siblings=signal_map,
        shared=shared,
    )
    ctx_grade_cost = BindContext(
        settings=Settings(llm="m"),
        target=Mapper,
        output_name="grade_cost",
        siblings=signal_map,
        shared=shared,
    )

    assert signal_map["cost"].consumes_usage is True
    assert signal_map["cost"].input_columns() == []
    assert signal_map["cost"].bind_columns(ctx_cost) == ["answer", "grade"]
    assert signal_map["grade_cost"].bind_columns(ctx_grade_cost) == ["grade"]

    read_all = signal_map["cost"].bind(ctx_cost)
    read_grade = signal_map["grade_cost"].bind(ctx_grade_cost)
    assert read_all.__annotations__["return"] is Usage
    c_answer = get_usage_collector(ctx_answer)
    c_grade = get_usage_collector(ctx_grade)
    assert c_answer is not None and c_answer is c_grade

    c_answer.reset("answer")
    c_answer.record(
        "answer", Usage(input_tokens=10, output_tokens=4, model="m", cost_usd=0.01)
    )
    c_grade.reset("grade")
    c_grade.record(
        "grade", Usage(input_tokens=6, output_tokens=2, model="m", cost_usd=0.02)
    )
    assert read_grade() == Usage(
        input_tokens=6, output_tokens=2, model="m", cost_usd=0.02
    )
    assert read_all().model_copy(update={"cost_usd": None}) == Usage(
        input_tokens=16, output_tokens=6, model="m"
    )
    assert read_all().cost_usd == pytest.approx(0.03)

    # Error messages mention both .map() and .fill_map() (keeping .map() matches).
    with pytest.raises(DataChainParamsError, match=r"\.map\(\) or \.fill_map\(\)"):
        llm.usage().bind_columns(
            BindContext(
                settings=Settings(llm="m"),
                target=Mapper,
                output_name=None,
                siblings=None,
                shared=None,
            )
        )
    with pytest.raises(DataChainParamsError, match=r"\.map\(\) or \.fill_map\(\)"):
        llm.usage().bind_columns(
            BindContext(
                settings=Settings(llm="m"),
                target=Mapper,
                output_name="cost",
                siblings={"helper": _helper, "cost": llm.usage()},
                shared={},
            )
        )
    with pytest.raises(DataChainParamsError, match=r"\.map\(\) / \.fill_map\(\)"):
        llm.usage("missing").bind_columns(ctx_cost)

    # sum_usage edge cases: zero optional counts kept, -0.0 normalized, NaN dropped.
    zero_meta = sum_usage(
        [
            Usage(
                input_tokens=0,
                output_tokens=0,
                model="m",
                cache_read_tokens=0,
                reasoning_tokens=0,
                cost_usd=-0.0,
            ),
            Usage(input_tokens=5, output_tokens=2, model="m", cost_usd=0.0),
        ]
    )
    assert zero_meta.cache_read_tokens == 0
    assert zero_meta.reasoning_tokens == 0
    assert zero_meta.cost_usd == 0.0 and not math.copysign(1.0, zero_meta.cost_usd) < 0

    sanitized = sum_usage(
        [Usage(input_tokens=-1, output_tokens=-2, model="m", cost_usd=float("nan"))]
    )
    assert sanitized == Usage(input_tokens=0, output_tokens=0, model="m", cost_usd=None)
