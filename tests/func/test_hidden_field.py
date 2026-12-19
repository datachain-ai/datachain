from typing import ClassVar

import datachain as dc
from datachain.lib.model_store import ModelStore


class InnerClass(dc.DataModel):
    inner_value: float
    hide_inner: float

    _hidden_fields: ClassVar[list[str]] = ["hide_inner"]


class OuterClass(dc.DataModel):
    outer_value: float
    hide_outer: float

    inner_object: InnerClass
    _hidden_fields: ClassVar[list[str]] = ["hide_outer"]


def test_datachain_show(capsys, test_session):
    inner = InnerClass(inner_value=1.1, hide_inner=1.2)
    outer = OuterClass(outer_value=1.3, hide_outer=1.4, inner_object=inner)

    expected = """
       outer        outer nums
  outer_value inner_object
               inner_value
0         1.3          1.1    1
"""
    dc.read_values(outer=[outer], nums=[1]).show()

    captured = capsys.readouterr()
    output_lines = [line.strip() for line in captured.out.strip().split("\n")]
    expected_lines = [line.strip() for line in expected.strip().split("\n")]

    assert output_lines == expected_lines


def test_datachain_show_include_hidden(capsys, test_session):
    inner = InnerClass(inner_value=1.1, hide_inner=1.2)
    outer = OuterClass(outer_value=1.3, hide_outer=1.4, inner_object=inner)

    expected = """
        outer      outer        outer        outer nums
  outer_value hide_outer inner_object inner_object
                          inner_value   hide_inner
0         1.3        1.4          1.1          1.2    1
"""
    dc.read_values(outer=[outer], nums=[1]).show(include_hidden=True)

    captured = capsys.readouterr()
    output_lines = [line.strip() for line in captured.out.strip().split("\n")]
    expected_lines = [line.strip() for line in expected.strip().split("\n")]

    assert output_lines == expected_lines


def test_datachain_reload_preserves_hidden_fields(
    capsys, test_session, empty_model_store
):
    class _ReloadInner(dc.DataModel):
        inner_value: float
        hide_inner: float

        _hidden_fields: ClassVar[list[str]] = ["hide_inner"]

    class _ReloadOuter(dc.DataModel):
        outer_value: float
        hide_outer: float
        inner_object: _ReloadInner

        _hidden_fields: ClassVar[list[str]] = ["hide_outer"]

    ds = dc.read_values(
        outer=[
            _ReloadOuter(
                outer_value=1.3,
                hide_outer=1.4,
                inner_object=_ReloadInner(inner_value=1.1, hide_inner=1.2),
            )
        ],
        nums=[1],
        session=test_session,
    ).persist()

    ModelStore.remove(_ReloadOuter)
    ModelStore.remove(_ReloadInner)
    reloaded = dc.read_dataset(ds.name, session=test_session)

    reloaded.show()
    default_out = capsys.readouterr().out
    assert "outer_value" in default_out
    assert "inner_value" in default_out
    assert "hide_outer" not in default_out
    assert "hide_inner" not in default_out

    reloaded.show(include_hidden=True)
    full_out = capsys.readouterr().out
    assert "hide_outer" in full_out
    assert "hide_inner" in full_out
