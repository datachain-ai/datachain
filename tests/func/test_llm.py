import json
import os
import types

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
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        scene_spec = llm.complete("text", schema=Scene, include_usage=True)
    with pytest.raises(DataChainParamsError, match="produces 2 outputs"):
        chain.map(
            scene=scene_spec,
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
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec = llm.complete("text", schema=Scene, include_usage=True)
    chain = base(test_session).map(
        spec,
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
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        spec = llm.complete("text", schema=list[Chunk], include_usage=True)
    chain = base(test_session).gen(
        spec,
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


def test_usage_reloads_from_builtin_models_without_preregistration(
    fake_llm, test_session
):
    from datachain.lib.model_store import ModelStore

    base(test_session).map(
        res=llm.complete("text", schema=Scene),
        tok=llm.usage(),
    ).save("llm_usage_reload")

    version = Usage._version
    saved = ModelStore.store.get("Usage", {}).pop(version, None)
    assert saved is Usage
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
        if saved is not None:
            ModelStore.store.setdefault("Usage", {})[version] = saved


def test_on_error_null_requires_nullable_explicit_output_and_handles_models(
    fake_llm, test_session
):
    fake_llm.invalid_json_attempts = 10
    chain = dc.read_values(text=["a", "b"], session=test_session).settings(llm="m")
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        usage_spec = llm.complete(
            "text", schema=Scene, include_usage=True, on_error="null"
        )
    with pytest.raises(DataChainParamsError, match="nullable output type"):
        chain.map(
            usage_spec,
            output={"res": Scene, "tok": Usage},
        )
    with pytest.raises(DataChainParamsError, match="nullable output type"):
        chain.map(
            res=llm.complete("text", schema=Scene, on_error="null"),
            output=Scene,
        )
    with pytest.raises(DataChainParamsError, match="nullable output type"):
        chain.map(
            res=usage_spec,
            output={"res": Scene, "tok": Usage},
        )

    out_kw = chain.map(
        res=llm.complete("text", schema=Scene, on_error="null"),
        output=Scene | None,
    )
    assert out_kw.schema["res"] == (Scene | None)
    assert out_kw.to_values("res") == [None, None]

    out = chain.map(
        usage_spec,
        output=["res", "tok"],
    )
    assert out.schema["res"] == (Scene | None)
    expected_usage = Usage(input_tokens=11, output_tokens=7)
    assert out.to_list("res", "tok") == [
        (None, expected_usage),
        (None, expected_usage),
    ]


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
    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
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


def _make_resp(
    content: str = "ok",
    *,
    model: str = "openai/gpt-4o-mini",
    prompt_tokens: int = 10,
    completion_tokens: int = 4,
    cost: float | None = None,
    cache_read: int | None = None,
    reasoning: int | None = None,
    empty_choices: bool = False,
):
    usage_kw = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
    if cache_read is not None:
        usage_kw["cache_read_tokens"] = cache_read
    if reasoning is not None:
        usage_kw["reasoning_tokens"] = reasoning
    choices = (
        []
        if empty_choices
        else [
            types.SimpleNamespace(
                message=types.SimpleNamespace(content=content), finish_reason="stop"
            )
        ]
    )
    return types.SimpleNamespace(
        choices=choices,
        usage=types.SimpleNamespace(**usage_kw),
        model=model,
        _hidden_params={"response_cost": cost} if cost is not None else {},
    )


def _make_embed_resp(
    vec: list[float] | None,
    *,
    model: str = "openai/text-embedding-3-small",
    prompt_tokens: int = 5,
    cost: float | None = None,
):
    return types.SimpleNamespace(
        data=[] if vec is None else [{"embedding": vec}],
        usage=types.SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=0),
        model=model,
        _hidden_params={"response_cost": cost} if cost is not None else {},
    )


def _mock_litellm(monkeypatch, *, completion=None, embedding=None):
    fake = types.SimpleNamespace(completion=completion, embedding=embedding)
    monkeypatch.setattr(engine, "_litellm", lambda: fake)


def test_llm_usage_single_and_multi_signal_map(fake_llm, test_session):
    from datachain import evals

    fake_llm.text_response = "ok"
    fake_llm.structured_overrides["_PassFailVerdict"] = json.dumps(
        {"passed": True, "rationale": "accurate"}
    )
    fake_llm.response_model = "openai/gpt-4o-mini"
    expected_u = Usage(input_tokens=11, output_tokens=7, model="openai/gpt-4o-mini")

    chain = dc.read_values(
        text=["hello world", None],
        output={"text": str | None},
        session=test_session,
    ).settings(llm="openai/gpt-4o-mini")

    # Single call + usage declared BEFORE producer (topological order) + None reset.
    single = chain.map(cost=llm.usage(), summary=llm.complete("text", "Summarize"))
    assert single.schema["cost"] is Usage
    assert single.order_by("sys.id").to_list("summary", "cost") == [
        ("ok", expected_u),
        (None, Usage()),
    ]
    assert single.sum("cost.input_tokens") == 11

    # Multiple producers (llm.complete + evals.judge), total + per-call usage, and
    # a downstream Python consumer in the same .map().
    def _total_in(total: Usage) -> int:
        return total.input_tokens

    row = (
        chain.filter(dc.C("text").is_not(None))
        .map(
            summary=llm.complete("text", "Summarize"),
            grade=evals.judge("summary", "Is the summary accurate?"),
            total=llm.usage(),
            summary_usage=llm.usage("summary"),
            grade_usage=llm.usage("grade"),
            total_in=_total_in,
        )
        .to_list(
            "summary", "grade", "total", "summary_usage", "grade_usage", "total_in"
        )[0]
    )
    summary, grade, total, sum_u, grade_u, total_in = row
    assert summary == "ok" and grade.status == "ok" and grade.value == 1.0
    assert sum_u == expected_u and grade_u == expected_u
    assert total == Usage(input_tokens=22, output_tokens=14, model="openai/gpt-4o-mini")
    assert total_in == 22


def test_llm_usage_validation_errors(test_session):
    chain = dc.read_values(text=["hi"], session=test_session).settings(
        llm="openai/gpt-4o-mini"
    )

    def _length(text: str) -> int:
        return len(text)

    def _echo_batch(text: list[str]) -> list[str]:
        return list(text)

    with pytest.raises(DataChainParamsError, match="at least one LLM"):
        chain.map(cost=llm.usage())
    with pytest.raises(DataChainParamsError, match="at least one LLM"):
        chain.map(cost=llm.usage(), length=_length)
    with pytest.raises(DataChainParamsError, match="unknown signal 'missing'"):
        chain.map(summary=llm.complete("text"), cost=llm.usage("missing"))
    with pytest.raises(DataChainParamsError, match="not an LLM"):
        chain.map(
            summary=llm.complete("text"), length=_length, cost=llm.usage("length")
        )
    with pytest.raises(DataChainParamsError, match="cannot reference its own"):
        chain.map(summary=llm.complete("text"), cost=llm.usage("cost"))
    with pytest.raises(ValueError, match="Cyclic dependency"):
        chain.map(summary=llm.complete("cost"), cost=llm.usage())
    with pytest.raises(DataChainParamsError, match=r"only supported inside \.map"):
        chain.gen(cost=llm.usage())
    with pytest.raises(DataChainParamsError, match=r"only supported inside \.map"):
        chain.batch_map(summary=_echo_batch, cost=llm.usage(), batch=2)


def test_llm_usage_all_ops_mixed_models_and_unknown_cost(monkeypatch, test_session):
    pricing: dict[str, float | None] = {
        "openai/gpt-4o-mini": 0.01,
        "anthropic/claude-haiku-4-5": 0.02,
        "openai/text-embedding-3-small": 0.005,
        "local/unpriced-model": None,
    }
    schema_payloads = {
        None: ("summary text", 10, 4),
        "LLMClassification": (json.dumps({"category": "pos"}), 12, 3),
        "LLMScore": (json.dumps({"score": 0.8}), 14, 5),
    }

    def _completion(**kwargs):
        schema = kwargs.get("response_format")
        content, in_tok, out_tok = schema_payloads[
            None if schema is None else schema.__name__
        ]
        model = kwargs["model"]
        return _make_resp(
            content,
            model=model,
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            cost=pricing.get(model),
            cache_read=2,
            reasoning=1,
        )

    def _embedding(**kwargs):
        model = kwargs["model"]
        return _make_embed_resp([0.25, 0.75], model=model, cost=pricing.get(model))

    _mock_litellm(monkeypatch, completion=_completion, embedding=_embedding)

    chain = dc.read_values(text=["hello"], session=test_session).settings(
        llm="openai/gpt-4o-mini"
    )
    cols = (
        "summary",
        "label",
        "rating",
        "vec",
        "total",
        "summary_u",
        "label_u",
        "rating_u",
        "vec_u",
    )
    summary, label, rating, vec, total, sum_u, lbl_u, rate_u, vec_u = chain.map(
        summary=llm.complete("text", "Summarize"),
        label=llm.classify(
            "text", into=["pos", "neg"], llm="anthropic/claude-haiku-4-5"
        ),
        rating=llm.score("text", "Rate", llm="anthropic/claude-haiku-4-5"),
        vec=llm.embed("text", llm="openai/text-embedding-3-small"),
        total=llm.usage(),
        summary_u=llm.usage("summary"),
        label_u=llm.usage("label"),
        rating_u=llm.usage("rating"),
        vec_u=llm.usage("vec"),
    ).to_list(*cols)[0]
    assert (summary, label, vec) == ("summary text", "pos", [0.25, 0.75])
    assert rating == pytest.approx(0.8)
    for got, exp in (
        (sum_u, (10, 4, "openai/gpt-4o-mini", 2, 1, 0.01)),
        (lbl_u, (12, 3, "anthropic/claude-haiku-4-5", 2, 1, 0.02)),
        (rate_u, (14, 5, "anthropic/claude-haiku-4-5", 2, 1, 0.02)),
        (vec_u, (5, 0, "openai/text-embedding-3-small", None, None, 0.005)),
    ):
        i, o, m, c, r, usd = exp
        assert got == Usage(
            input_tokens=i,
            output_tokens=o,
            model=m,
            cache_read_tokens=c,
            reasoning_tokens=r,
            cost_usd=usd,
        )
    assert total.cost_usd == pytest.approx(0.055)
    assert total.model_copy(update={"cost_usd": None}) == Usage(
        input_tokens=41,
        output_tokens=12,
        model="",
        cache_read_tokens=6,
        reasoning_tokens=3,
    )

    # Unpriced sibling keeps known per-call cost; combined total sets cost_usd=None.
    total_u, p_sum_u, p_lbl_u = chain.map(
        summary=llm.complete("text", "Summarize"),
        label=llm.classify("text", into=["pos", "neg"], llm="local/unpriced-model"),
        total=llm.usage(),
        summary_u=llm.usage("summary"),
        label_u=llm.usage("label"),
    ).to_list("total", "summary_u", "label_u")[0]
    assert p_sum_u.cost_usd == pytest.approx(0.01) and p_lbl_u.cost_usd is None
    assert total_u == Usage(
        input_tokens=22,
        output_tokens=7,
        model="",
        cache_read_tokens=4,
        reasoning_tokens=2,
    )


def _parallel_completion(**kwargs):
    content_in = kwargs["messages"][0]["content"]
    if kwargs.get("response_format") is None:
        row_text = content_in.rsplit("\n\n", 1)[-1]
        return _make_resp(
            f"sum:{row_text}",
            model=kwargs["model"],
            prompt_tokens=10 + len(row_text),
            completion_tokens=3,
            cost=0.01 * len(row_text),
            cache_read=1,
            reasoning=2,
        )
    return _make_resp(
        json.dumps({"passed": True, "rationale": "ok"}),
        model=kwargs["model"],
        prompt_tokens=20 + len(content_in),
        completion_tokens=5,
        cost=0.02,
        cache_read=1,
        reasoning=2,
    )


def _install_parallel_fake_llm() -> dict[str, object]:
    fake = types.SimpleNamespace(completion=_parallel_completion)
    engine._litellm = lambda: fake
    return {}


def _worker_pid(text: str | None) -> int:
    return os.getpid()


def test_llm_usage_parallel_multiprocessing(test_session_tmpfile):
    from datachain import evals

    parent_pid = os.getpid()
    inputs: list[str | None] = ["a", "bb", "ccc", None, "dddd", "eeeee"]
    rows = (
        dc.read_values(
            idx=list(range(len(inputs))),
            text=inputs,
            output={"idx": int, "text": str | None},
            session=test_session_tmpfile,
        )
        .settings(
            llm="openai/gpt-4o-mini",
            llm_params=_install_parallel_fake_llm,
            parallel=2,
        )
        .map(
            summary=llm.complete("text", "Summarize"),
            grade=evals.judge("summary", "Is the summary accurate?"),
            total=llm.usage(),
            summary_u=llm.usage("summary"),
            grade_u=llm.usage("grade"),
            pid=_worker_pid,
        )
        .order_by("idx")
        .to_list(
            "idx", "text", "summary", "grade", "total", "summary_u", "grade_u", "pid"
        )
    )
    assert len(rows) == len(inputs)
    assert parent_pid not in {row[-1] for row in rows}

    for _, text, summary, grade, total, sum_u, grade_u, _ in rows:
        if text is None:
            assert summary is None and grade.status == "error"
            assert sum_u == grade_u == total == Usage()
            continue
        assert summary == f"sum:{text}" and grade.status == "ok" and grade.value == 1.0
        assert sum_u.input_tokens == 10 + len(text) and sum_u.output_tokens == 3
        assert sum_u.cost_usd == pytest.approx(0.01 * len(text))
        assert grade_u.output_tokens == 5 and grade_u.cost_usd == pytest.approx(0.02)
        assert total.input_tokens == sum_u.input_tokens + grade_u.input_tokens
        assert total.output_tokens == 8 and total.model == "openai/gpt-4o-mini"
        assert total.cache_read_tokens == 2 and total.reasoning_tokens == 4
        assert total.cost_usd == pytest.approx(0.01 * len(text) + 0.02)


def test_llm_usage_errors_skipped_calls_and_malformed_responses(
    test_session, monkeypatch
):
    from datachain import evals

    def _completion(**kwargs):
        model = kwargs["model"]
        if model == "timeout/model":
            raise TimeoutError("request timed out")
        if model == "empty-choices/model":
            return _make_resp(
                model=model,
                prompt_tokens=13,
                completion_tokens=0,
                cost=0.07,
                empty_choices=True,
            )
        if model == "bad-json/model":
            return _make_resp(
                "not-json", model=model, prompt_tokens=11, completion_tokens=7
            )
        return _make_resp(
            "ok", model=model, prompt_tokens=10, completion_tokens=4, cost=0.10
        )

    def _embedding(**kwargs):
        return _make_embed_resp(None, model=kwargs["model"], prompt_tokens=9, cost=0.05)

    _mock_litellm(monkeypatch, completion=_completion, embedding=_embedding)

    chain = dc.read_values(text=["hello"], session=test_session).settings(
        llm="openai/gpt-4o-mini"
    )

    # 1. TimeoutError without usage propagates cost_usd=None for both llm & judge.
    a, b, a_u, b_u, total = chain.map(
        a=llm.complete("text"),
        b=llm.complete("text", llm="timeout/model", on_error="null"),
        a_u=llm.usage("a"),
        b_u=llm.usage("b"),
        total=llm.usage(),
    ).to_list("a", "b", "a_u", "b_u", "total")[0]
    assert a == "ok" and b is None
    assert a_u.cost_usd == pytest.approx(0.10) and b_u == Usage()
    assert (total.input_tokens, total.output_tokens, total.cost_usd) == (10, 4, None)

    g, j_total = chain.map(
        a=llm.complete("text"),
        g=evals.judge("a", "ok?", llm="timeout/model"),
        total=llm.usage(),
    ).to_list("g", "total")[0]
    assert g.status == "error" and j_total.cost_usd is None

    # 2. Failed structured parse with on_error="null" preserves reported usage.
    assert chain.map(
        res=llm.complete("text", schema=Scene, llm="bad-json/model", on_error="null"),
        tok=llm.usage(),
    ).to_list("res", "tok") == [
        (None, Usage(input_tokens=11, output_tokens=7, model="bad-json/model"))
    ]

    # 3. Skipped call (None input or pre-call decode error) does NOT taint cost_usd.
    skip_row = (
        dc.read_values(
            text=["hello"],
            raw=[b"\xff\xfe"],
            missing=[None],
            output={"text": str, "raw": bytes, "missing": str | None},
            session=test_session,
        )
        .settings(llm="openai/gpt-4o-mini")
        .map(
            a=llm.complete("text"),
            b=llm.complete("missing"),
            c=llm.complete("raw", type="text", on_error="null"),
            total=llm.usage(),
        )
        .to_list("a", "b", "c", "total")[0]
    )
    assert skip_row[:3] == ("ok", None, None)
    assert skip_row[3].cost_usd == pytest.approx(0.10)

    # 4. Malformed responses in complete_text / embed still preserve reported usage.
    a_val, v_val, a_u2, v_u2, total2 = (
        dc.read_values(text=["hello"], session=test_session)
        .settings(llm="empty-choices/model")
        .map(
            a=llm.complete("text", on_error="null"),
            v=llm.embed("text", llm="embed/empty", on_error="null"),
            a_u=llm.usage("a"),
            v_u=llm.usage("v"),
            total=llm.usage(),
        )
        .to_list("a", "v", "a_u", "v_u", "total")[0]
    )
    assert a_val is None
    # ClickHouse stores nullable Array columns as [].
    assert v_val in (None, [])
    assert a_u2.input_tokens == 13 and a_u2.cost_usd == pytest.approx(0.07)
    assert v_u2.input_tokens == 9 and v_u2.cost_usd == pytest.approx(0.05)
    assert total2.input_tokens == 22 and total2.cost_usd == pytest.approx(0.12)


def test_llm_usage_windowed_judge_mixed_models_and_nested_isolation(
    test_session, monkeypatch
):
    from datachain import evals

    # 1. Mixed models across judge windows clear both grade_u.model and total.model.
    window_models = iter(["model-a", "model-b"])

    def _win_completion(**kwargs):
        if kwargs.get("response_format") is not None:
            return _make_resp(
                json.dumps({"passed": True, "rationale": "ok"}),
                model=next(window_models),
                prompt_tokens=10,
                completion_tokens=5,
                cost=0.01,
            )
        return _make_resp(
            "x " * 120,
            model="model-a",
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.01,
        )

    _mock_litellm(monkeypatch, completion=_win_completion)
    grade, grade_u, total = (
        dc.read_values(text=["seed"], session=test_session)
        .settings(llm="model-a")
        .map(
            summary=llm.complete("text"),
            grade=evals.judge(
                "summary",
                "ok?",
                strategy=evals.Windowed(overlap_tokens=1, agg="min"),
                max_input_tokens=40,
            ),
            grade_u=llm.usage("grade"),
            total=llm.usage(),
        )
        .to_list("grade", "grade_u", "total")[0]
    )
    assert grade.status == "ok" and grade.value == 1.0
    assert grade_u.model == "" and grade_u.input_tokens == 20
    assert total.model == "" and total.input_tokens == 30
    assert total.cost_usd == pytest.approx(0.03)

    # 2. Nested .map() using signal name "a" (with or without usage) is isolated.
    _mock_litellm(
        monkeypatch,
        completion=lambda **kw: _make_resp(
            f"{kw['model']}:ok",
            model=kw["model"],
            prompt_tokens=3,
            completion_tokens=1,
            cost=0.10,
        ),
    )

    def _text_len(text: str) -> int:
        return len(text)

    def _run_nested(text: str) -> str:
        # Both nested .map() with and without llm.usage() using signal "a" are isolated.
        inner_u = (
            dc.read_values(text=[text], session=test_session)
            .settings(llm="inner-model")
            .map(a=llm.complete("text"), u=llm.usage())
            .to_list("a", "u")
        )
        assert isinstance(inner_u[0][1], Usage)
        assert inner_u[0][1].model == "inner-model"
        inner_no_u = (
            dc.read_values(text=[text], session=test_session)
            .settings(llm="inner-model")
            .map(a=llm.complete("text"), b=_text_len)
            .to_values("a")
        )
        return str(inner_no_u[0])

    a, nested, a_u, total_u = (
        dc.read_values(text=["hi"], session=test_session)
        .settings(llm="outer-model")
        .map(
            a=llm.complete("text"),
            nested=_run_nested,
            a_u=llm.usage("a"),
            total=llm.usage(),
        )
        .to_list("a", "nested", "a_u", "total")[0]
    )
    assert a == "outer-model:ok" and nested == "inner-model:ok"
    assert (
        a_u
        == total_u
        == Usage(input_tokens=3, output_tokens=1, model="outer-model", cost_usd=0.10)
    )


def test_llm_usage_udf_hash_and_checkpoint_identity(test_session):
    from datachain.lib.udf import Mapper, _MultiSignalMapper

    base_chain = dc.read_values(text=["hi"], session=test_session).settings(
        llm="openai/gpt-4o-mini"
    )
    pair = {"a": llm.complete("text", "A"), "b": llm.complete("text", "B")}

    def _udf(**kw):
        return base_chain.map(**kw)._query.steps[-1].udf.inner

    u_all = _udf(**pair, u=llm.usage())
    u_all_2 = _udf(**pair, u=llm.usage())
    u_a = _udf(**pair, u=llm.usage("a"))
    u_b = _udf(**pair, u=llm.usage("b"))
    u_renamed = _udf(**pair, cost=llm.usage())
    u_single = _udf(a=llm.complete("text", "A"))

    assert isinstance(u_all, _MultiSignalMapper)
    assert isinstance(u_single, Mapper) and not isinstance(u_single, _MultiSignalMapper)
    for body in (True, False):
        assert u_all.hash(include_body=body) == u_all_2.hash(include_body=body)
        assert (
            len({m.hash(include_body=body) for m in (u_all, u_a, u_b, u_renamed)}) == 4
        )

    with pytest.warns(DeprecationWarning, match=r"llm\.usage\(\)"):
        legacy_null = llm.complete("text", include_usage=True, on_error="null")
    assert ("err_usage", True) in legacy_null.identity("openai/gpt-4o-mini")
    assert ("err_usage", True) not in llm.complete("text", on_error="null").identity(
        "openai/gpt-4o-mini"
    )
