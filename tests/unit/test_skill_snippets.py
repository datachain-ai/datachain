import ast
import inspect
import re
from operator import attrgetter

import datachain as dc
from datachain.cli.commands.skill import _skills_src


def _problems(source: str) -> set[str]:
    problems = set()
    for node in ast.walk(ast.parse(source)):
        call = node if isinstance(node, ast.Call) else None
        name = ast.unparse(call.func if call else node)
        if not re.fullmatch(r"dc(\.\w+)+", name):
            continue
        try:
            obj = attrgetter(name[3:])(dc)
            if not call or not inspect.isfunction(obj):
                continue
            keywords = {k.arg: k for k in call.keywords if k.arg}
            starred = any(isinstance(arg, ast.Starred) for arg in call.args)
            if not starred and len(keywords) == len(call.keywords):
                inspect.signature(obj).bind(*call.args, **keywords)
        except (AttributeError, TypeError) as error:
            problems.add(f"{ast.unparse(node)}: {error}")
    return problems


def test_skill_snippets_use_datachain_names_and_arguments_that_exist():
    skill = (_skills_src() / "datachain" / "SKILL.md").read_text(encoding="utf-8")
    assert not _problems(
        "\n".join(re.findall(r"```python\n(.*?)```", skill, re.DOTALL))
    )


def test_snippet_check_reports_bad_names_and_arguments_but_not_unpacked_ones():
    assert _problems("dc.func.path.extension")
    assert _problems("dc.read_dataset()")
    assert _problems("dc.read_storage(uri, version=False)")
    assert not _problems("dc.func.string.split(*args)\ndc.read_storage(**options)")
