import pytest
from pydantic import BaseModel

import datachain as dc
from datachain import llm
from datachain.lib.utils import DataChainParamsError
from datachain.llm import engine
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


class Doc(BaseModel):
    body: str


def base(session):
    return dc.read_values(
        text=["a frame", "another frame", "third"], session=session
    ).settings(llm="anthropic/claude-haiku-4-5")


def test_map_materializes_typed_columns(fake_llm, test_session):
    fake_llm.text_response = "summary"
    fake_llm.embedding_response = [0.5, 0.6]

    chain = (
        base(test_session)
        .map(topic=llm.classify("text", into=["accident", "normal"]))
        .map(risk=llm.score("text", "accident risk 0..1"))
        .map(scene=llm.complete("text", schema=Scene))
        .map(vec=llm.embed("text"))
        .map(summary=llm.complete("text", "summarize"))
    )

    assert chain.schema["topic"] == (str | None)
    assert chain.schema["risk"] == (float | None)
    assert chain.schema["scene"] == (Scene | None)
    assert chain.schema["summary"] == (str | None)

    rows = chain.to_list("topic", "risk", "scene", "vec", "summary")
    assert len(rows) == 3
    topic, risk, scene, vec, summary = rows[0]
    assert topic in {"accident", "normal"}
    assert isinstance(risk, float)
    assert scene.objects == ["x"]
    assert vec == [0.5, 0.6]
    assert summary == "summary"


def test_map_multi_signal_llm(fake_llm, test_session):
    fake_llm.text_response = "summary"

    chain = base(test_session).map(
        topic=llm.classify("text", into=["accident", "normal"]),
        scene=llm.complete("text", schema=Scene),
        summary=llm.complete("text", "summarize"),
    )

    assert chain.schema["topic"] == (str | None)
    assert chain.schema["scene"] == (Scene | None)
    assert chain.schema["summary"] == (str | None)

    rows = chain.to_list("topic", "scene", "summary")
    assert len(rows) == 3
    topic, scene, summary = rows[0]
    assert topic in {"accident", "normal"}
    assert scene.objects == ["x"]
    assert summary == "summary"


def test_map_multi_signal_llm_dotted_column(fake_llm, test_session):
    fake_llm.text_response = "ok"
    out = (
        dc.read_values(doc=[Doc(body="hello")], other=["x"], session=test_session)
        .settings(llm="m")
        .map(
            label=llm.complete("doc.body", "summarize"),
            upper=lambda other: other.upper(),
        )
        .to_list("label", "upper")
    )
    assert out == [("ok", "X")]


def test_map_multi_signal_llm_none_input(fake_llm, test_session):
    chain = (
        dc.read_values(text=["hi", None], session=test_session)
        .settings(llm="m")
        .map(
            scene=llm.complete("text", schema=Scene),
            label=llm.complete("text", "x"),
        )
    )
    scenes = chain.to_values("scene")
    assert None in scenes
    assert any(isinstance(s, Scene) for s in scenes)
    # only the non-None input reached the model, once per spec entry
    assert len(fake_llm.calls) == 2


def test_map_multi_signal_rejects_include_usage(test_session):
    chain = base(test_session)
    with pytest.raises(DataChainParamsError, match="produces 2 outputs"):
        chain.map(
            scene=llm.complete("text", schema=Scene, include_usage=True),
            label=llm.complete("text", "x"),
        )


def test_map_multi_signal_spec_reads_sibling_output(fake_llm, test_session):
    fake_llm.text_response = "ok"
    out = (
        dc.read_values(name=["frame"], session=test_session)
        .settings(llm="m")
        .map(
            prepared=lambda name: f"say {name}",
            label=llm.complete("prepared", "p"),
        )
        .to_list("prepared", "label")
    )
    assert out == [("say frame", "ok")]
    # spec receives the sibling's output verbatim
    assert any("say frame" in str(c) for c in fake_llm.calls)


def test_map_multi_signal_llm_to_llm_chain(fake_llm, test_session):
    fake_llm.text_response = "the summary"
    chain = base(test_session).map(
        summary=llm.complete("text", "summarize"),
        topic=llm.classify("summary", into=["accident", "normal"]),
    )
    rows = chain.to_list("summary", "topic")
    assert all(s == "the summary" for s, _ in rows)
    assert all(t == "accident" for _, t in rows)
    assert any("the summary" in str(c) for c in fake_llm.calls)


def test_include_usage_multi_output_map(fake_llm, test_session):
    chain = base(test_session).map(
        llm.complete("text", schema=Scene, include_usage=True),
        output={"res": Scene, "tok": Usage},
    )
    assert chain.schema["res"] is Scene
    assert chain.schema["tok"] is Usage

    assert all(s.risk == 0.5 for s in chain.to_values("res"))
    toks = chain.to_values("tok")
    assert all(t.input_tokens == 11 for t in toks)
    assert all(t.output_tokens == 7 for t in toks)


def test_include_usage_gen_usage_at_call_grain(fake_llm, test_session):
    fake_llm.structured_overrides["LLMListOutput"] = (
        '{"items": [{"text": "a"}, {"text": "b"}]}'
    )
    chain = base(test_session).gen(
        llm.complete("text", schema=list[Chunk], include_usage=True),
        output={"chunk": Chunk, "tok": Usage},
    )
    assert chain.schema["chunk"] is Chunk
    assert chain.schema["tok"] is Usage

    toks = chain.to_values("tok")
    assert len(toks) == 6  # 3 input rows x 2 chunks
    # 3 calls x 11 tokens = 33, not 66
    assert sum(t.input_tokens for t in toks) == 33
    assert sorted(t.input_tokens for t in toks) == [0, 0, 0, 11, 11, 11]


def test_save_and_reload_preserves_types(fake_llm, test_session):
    base(test_session).map(scene=llm.complete("text", schema=Scene)).save("scenes")

    reloaded = dc.read_dataset("scenes", session=test_session)
    assert reloaded.schema["scene"] == (Scene | None)
    assert all(s.risk == 0.5 for s in reloaded.to_values("scene"))


def test_filter_on_nested_llm_field(fake_llm, test_session):
    fake_llm.structured_overrides["Scene"] = '{"objects": ["car"], "risk": 0.9}'
    chain = base(test_session).map(scene=llm.complete("text", schema=Scene))
    assert chain.filter(dc.C("scene.risk") > 0.8).count() == 3
    assert chain.filter(dc.C("scene.risk") > 0.95).count() == 0


def test_score_then_filter_recall_pattern(fake_llm, test_session):
    fake_llm.structured_overrides["LLMScore"] = '{"score": 0.7}'
    chain = base(test_session).map(spoiler=llm.score("text", "spoiler 0..1"))
    assert chain.filter(dc.C("spoiler") > 0.5).count() == 3
    assert chain.filter(dc.C("spoiler") > 0.8).count() == 0


def test_llm_column_as_only_selected_signal(fake_llm, test_session):
    fake_llm.text_response = "label"
    out = (
        base(test_session)
        .map(label=llm.complete("text", "x"))
        .select("label")
        .to_values("label")
    )
    assert out == ["label"] * 3


def test_flat_map_one_to_many(fake_llm, test_session):
    fake_llm.structured_overrides["LLMListOutput"] = (
        '{"items": [{"text": "one"}, {"text": "two"}]}'
    )
    chain = (
        dc.read_values(doc_id=[7], text=["doc"], session=test_session)
        .settings(llm="m")
        .flat_map(chunk=llm.complete("text", schema=list[Chunk], prompt="split"))
    )

    assert chain.schema["chunk"] is Chunk
    assert sorted(chain.to_list("doc_id", "chunk.text")) == [(7, "one"), (7, "two")]


def test_gen_one_to_many(fake_llm, test_session):
    fake_llm.structured_overrides["LLMListOutput"] = (
        '{"items": [{"text": "one"}, {"text": "two"}]}'
    )
    chain = (
        dc.read_values(text=["doc"], session=test_session)
        .settings(llm="m")
        .gen(chunk=llm.complete("text", schema=list[Chunk], prompt="split"))
    )

    assert chain.schema["chunk"] is Chunk
    assert sorted(chain.to_values("chunk.text")) == ["one", "two"]


def test_list_schema_in_map_yields_list_column(fake_llm, test_session):
    fake_llm.structured_overrides["LLMListOutput"] = (
        '{"items": [{"text": "one"}, {"text": "two"}]}'
    )
    chain = base(test_session).map(chunks=llm.complete("text", schema=list[Chunk]))

    assert chain.schema["chunks"] == (list[Chunk] | None)
    first = chain.to_values("chunks")[0]
    assert [c.text for c in first] == ["one", "two"]


def test_none_input_propagates_without_calling_model(fake_llm, test_session):
    chain = (
        dc.read_values(text=["hi", None], session=test_session)
        .settings(llm="anthropic/claude-haiku-4-5")
        .map(scene=llm.complete("text", schema=Scene))
    )
    scenes = chain.to_values("scene")
    assert None in scenes  # None input -> None output
    assert any(isinstance(s, Scene) for s in scenes)  # real input -> real call
    assert len(fake_llm.calls) == 1  # the None row never hit the model


def test_list_schema_in_agg_rejected(test_session):
    from datachain.llm.spec import LLMConfigError

    with pytest.raises(LLMConfigError, match=r"use \.flat_map"):
        base(test_session).agg(
            chunk=llm.complete("text", schema=list[Chunk]), partition_by="text"
        )


def test_one_to_one_op_in_gen_rejected(test_session):
    from datachain.llm.spec import LLMConfigError

    with pytest.raises(LLMConfigError, match=r"use \.map"):
        base(test_session).gen(label=llm.complete("text", "x"))


def test_nested_column_input(fake_llm, test_session):
    fake_llm.text_response = "ok"
    out = (
        dc.read_values(doc=[Doc(body="hello")], session=test_session)
        .settings(llm="m")
        .map(label=llm.complete("doc.body", "summarize"))
        .to_list("doc.body", "label")
    )
    assert out == [("hello", "ok")]


@pytest.mark.parametrize("swap", [False, True])
def test_union_both_arm_orders(fake_llm, test_session, swap):
    fake_llm.text_response = "L"
    left = (
        dc.read_values(text=["a", "b"], session=test_session)
        .settings(llm="m")
        .map(label=llm.complete("text", "x"))
    )
    right = (
        dc.read_values(text=["c"], session=test_session)
        .settings(llm="m")
        .map(label=llm.complete("text", "x"))
    )

    a, b = (right, left) if swap else (left, right)
    unioned = a.union(b)
    assert unioned.count() == 3
    assert set(unioned.to_values("label")) == {"L"}


def test_settings_inherited_by_all_downstream_ops(fake_llm, test_session):
    (
        base(test_session)
        .map(a=llm.complete("text", "x"))
        .map(b=llm.classify("text", into=["p", "q"]))
        .to_values("a")
    )
    assert all(c["model"] == "anthropic/claude-haiku-4-5" for c in fake_llm.calls)


def test_per_call_model_overrides_chain_setting(fake_llm, test_session):
    base(test_session).map(
        a=llm.complete("text", "x", llm="openai/gpt-5-mini")
    ).to_values("a")
    assert fake_llm.calls[-1]["model"] == "openai/gpt-5-mini"


def test_missing_model_raises_at_build_time(test_session):
    from datachain.llm.spec import LLMConfigError

    with pytest.raises(LLMConfigError):
        dc.read_values(text=["a"], session=test_session).map(
            x=llm.complete("text", "y")
        )


def test_usage_v1_reloads_from_builtin_models_without_preregistration(
    fake_llm, test_session
):
    from datachain.lib.model_store import ModelStore

    base(test_session).map(
        llm.complete("text", schema=Scene, include_usage=True),
        output=["res", "tok"],
    ).save("llm_usage_reload")

    saved_v1 = ModelStore.store.get("Usage", {}).pop(1, None)
    try:
        reloaded = dc.read_dataset("llm_usage_reload", session=test_session)
        assert reloaded.schema["tok"] is Usage
        toks = reloaded.to_values("tok")
        assert all(type(t) is Usage for t in toks)

        def get_in(tok: Usage) -> int:
            return tok.input_tokens

        assert reloaded.map(t=get_in).to_values("t") == [11] * 3
        assert reloaded.sum("tok.input_tokens") == 33
    finally:
        if saved_v1 is not None:
            ModelStore.store.setdefault("Usage", {})[1] = saved_v1


def test_on_error_null_requires_nullable_explicit_output_and_handles_models(
    fake_llm, test_session
):
    fake_llm.invalid_json_attempts = 10
    chain = dc.read_values(text=["a", "b"], session=test_session).settings(llm="m")
    with pytest.raises(DataChainParamsError, match="nullable output type"):
        chain.map(
            llm.complete("text", schema=Scene, include_usage=True, on_error="null"),
            output={"res": Scene, "tok": Usage},
        )
    with pytest.raises(DataChainParamsError, match="nullable output type"):
        chain.map(
            res=llm.complete("text", schema=Scene, on_error="null"),
            output=Scene,
        )
    with pytest.raises(DataChainParamsError, match="nullable output type"):
        chain.map(
            res=llm.complete("text", schema=Scene, include_usage=True, on_error="null"),
            output={"res": Scene, "tok": Usage},
        )

    out_kw = chain.map(
        res=llm.complete("text", schema=Scene, on_error="null"),
        output=Scene | None,
    )
    assert out_kw.schema["res"] == (Scene | None)
    assert out_kw.to_values("res") == [None, None]

    out = chain.map(
        llm.complete("text", schema=Scene, include_usage=True, on_error="null"),
        output=["res", "tok"],
    )
    assert out.schema["res"] == (Scene | None)
    assert out.to_list("res", "tok") == [(None, Usage()), (None, Usage())]


def test_on_error_change_invalidates_checkpoint(
    fake_llm, test_session_tmpfile, monkeypatch
):
    from tests.utils import reset_session_job_state

    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)
    fake_llm.fail_models = {"m"}

    src = dc.read_values(text=["a", "b"], session=test_session_tmpfile).save(
        "llm_on_error_src"
    )
    chain = dc.read_dataset("llm_on_error_src", session=test_session_tmpfile).settings(
        llm="m"
    )
    assert src.count() == 2

    reset_session_job_state()
    out_null = chain.map(res=llm.complete("text", on_error="null")).save(
        "llm_on_error_out"
    )
    assert out_null.to_values("res") == [None, None]
    calls_after_null = len(fake_llm.calls)
    assert calls_after_null == 2

    reset_session_job_state()
    out_null_cached = chain.map(res=llm.complete("text", on_error="null")).save(
        "llm_on_error_out"
    )
    assert out_null_cached.to_values("res") == [None, None]
    assert len(fake_llm.calls) == calls_after_null

    reset_session_job_state()
    with pytest.raises(RuntimeError, match="model m failed"):
        chain.map(res=llm.complete("text", on_error="raise")).save("llm_on_error_out")
    assert len(fake_llm.calls) > calls_after_null


def test_params_rejected_with_llm_spec(fake_llm, test_session):
    chain = dc.read_values(a=["x"], b=["y"], session=test_session).settings(llm="m")
    with pytest.raises(DataChainParamsError, match="params= cannot be used"):
        chain.map(res=llm.complete(["a", "b"]), params=["b", "a"])


def test_plain_mapper_with_on_error_null_attribute_is_not_rejected(test_session):
    class CustomMapper(dc.Mapper):
        on_error = "null"

        def process(self, text: str) -> int:
            return len(text)

    chain = dc.read_values(text=["hi", "there"], session=test_session).map(
        n=CustomMapper()
    )
    assert chain.to_values("n") == [2, 5]


def test_multi_signal_map_swapping_output_names_changes_hash(
    fake_llm, test_session_tmpfile, monkeypatch
):
    from tests.utils import reset_session_job_state

    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)

    dc.read_values(a=["x"], b=["y"], session=test_session_tmpfile).save(
        "llm_multi_swap_src"
    )
    chain = dc.read_dataset(
        "llm_multi_swap_src", session=test_session_tmpfile
    ).settings(llm="m")

    p = llm.classify(["a", "b"], into=["P"])
    q = llm.classify(["a", "b"], into=["Q"])

    reset_session_job_state()
    first = chain.map(u=p, v=q).save("llm_multi_swap_out")
    assert first.to_list("u", "v") == [("P", "Q")]

    reset_session_job_state()
    second = chain.map(v=p, u=q).save("llm_multi_swap_out")
    assert second.to_list("u", "v") == [("Q", "P")]


def test_usage_v0_reload_does_not_poison_v1(fake_llm, test_session, empty_model_store):
    from pydantic import create_model

    from datachain.lib.model_store import ModelStore

    old_usage = create_model(
        "Usage",
        __module__="datachain.llm.types",
        input_tokens=(int, 0),
        output_tokens=(int, 0),
    )
    dc.read_values(
        tok=[old_usage(input_tokens=4, output_tokens=2)], session=test_session
    ).save("usage_v0")

    fake_llm.response_model = "backup/m"
    base(test_session).map(
        llm.complete("text", schema=Scene, include_usage=True),
        output=["res", "tok"],
    ).save("usage_v1")

    ModelStore.store.clear()
    reloaded_v0 = dc.read_dataset("usage_v0", session=test_session)
    assert list(reloaded_v0.schema["tok"].model_fields) == [
        "input_tokens",
        "output_tokens",
    ]
    v0_vals = reloaded_v0.to_values("tok")
    assert [(v.input_tokens, v.output_tokens) for v in v0_vals] == [(4, 2)]
    assert ModelStore.get("Usage", 1, module="datachain.llm.types") is Usage

    reloaded_v1 = dc.read_dataset("usage_v1", session=test_session)
    assert reloaded_v1.schema["tok"] is Usage
    v1_vals = reloaded_v1.to_values("tok")
    assert all(type(v) is Usage and v.model == "backup/m" for v in v1_vals)


def test_on_error_null_reraises_static_modality_mismatch_in_chain(
    fake_llm, tmp_path, test_session
):
    from datachain.lib.file import VideoFile
    from datachain.llm.spec import LLMConfigError

    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"fake")
    chain = dc.read_values(
        video=[VideoFile.at(str(clip_path), session=test_session)],
        session=test_session,
    ).settings(llm="m")
    with pytest.raises(LLMConfigError, match="VideoFragment"):
        chain.map(res=llm.complete("video", on_error="null")).to_values("res")

    text_chain = dc.read_values(text=["hello"], session=test_session).settings(llm="m")
    with pytest.raises(LLMConfigError, match="as a document"):
        text_chain.map(
            res=llm.complete("text", type="document", on_error="null")
        ).to_values("res")
    assert fake_llm.calls == []
