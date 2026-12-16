"""Tests for the `datachain skill` CLI command."""

from pathlib import Path, PureWindowsPath
from unittest.mock import patch

import pytest
import yaml

from datachain.cli.commands.skill import SKILLS
from datachain.cli.parser import get_parser


def test_skill_install_defaults():
    parser = get_parser()
    args = parser.parse_args(["skill", "install"])
    assert args.command == "skill"
    assert args.skill_cmd == "install"
    assert args.skills is None
    assert args.target == "claude"
    assert args.local is False


def test_skill_install_one_skill():
    parser = get_parser()
    args = parser.parse_args(["skill", "install", "datachain"])
    assert args.skills == "datachain"


def test_skill_install_multiple_skills():
    parser = get_parser()
    args = parser.parse_args(["skill", "install", "graph,core"])
    assert args.skills == "graph,core"


def test_skill_install_target_cursor():
    parser = get_parser()
    args = parser.parse_args(["skill", "install", "--target", "cursor"])
    assert args.target == "cursor"


def test_skill_install_target_codex():
    parser = get_parser()
    args = parser.parse_args(["skill", "install", "--target", "codex"])
    assert args.target == "codex"


def test_skill_install_target_pi():
    parser = get_parser()
    args = parser.parse_args(["skill", "install", "--target", "pi"])
    assert args.target == "pi"


def test_skill_install_local_flag():
    parser = get_parser()
    args = parser.parse_args(["skill", "install", "--local"])
    assert args.local is True


def test_skill_install_invalid_target(capsys):
    parser = get_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["skill", "install", "--target", "vscode"])


def test_skill_list_no_args():
    parser = get_parser()
    args = parser.parse_args(["skill", "list"])
    assert args.command == "skill"
    assert args.skill_cmd == "list"


def test_install_invalid_skill_raises(tmp_path, fake_skills_src, fake_home):
    from datachain.cli.commands.skill import install_skills

    with (
        patch("datachain.cli.commands.skill._skills_src", return_value=fake_skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
        pytest.raises(ValueError, match=r"Unknown skill.*nope"),
    ):
        install_skills(skills="nope", target="claude", local=False)


def _make_fake_skills_src(tmp_path: Path) -> Path:
    skills_src = tmp_path / "skills_src"
    skill_source = skills_src / "datachain"
    skill_source.mkdir(parents=True)
    (skill_source / "SKILL.md").write_text(
        "---\nname: datachain\ndescription: Test skill datachain\n"
        "---\n# datachain\nRead `{skill_dir}/SDK.md`.\n"
    )
    (skill_source / "SDK.md").write_text("# DataChain SDK Rules\n")
    return skills_src


@pytest.fixture()
def fake_skills_src(tmp_path):
    return _make_fake_skills_src(tmp_path)


@pytest.fixture()
def fake_home(tmp_path):
    return tmp_path / "home"


def _run_install(
    fake_skills_src,
    fake_home,
    skills,
    target,
    local,
    monkeypatch=None,
    project_dir=None,
):
    from datachain.cli.commands.skill import install_skills

    with (
        patch("datachain.cli.commands.skill._skills_src", return_value=fake_skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        if local and project_dir:
            monkeypatch.chdir(project_dir)
        install_skills(skills=skills, target=target, local=local)


def test_install_explicit_datachain(tmp_path, fake_skills_src, fake_home):
    _run_install(
        fake_skills_src, fake_home, skills="datachain", target="claude", local=False
    )
    skills = fake_home / ".claude" / "skills"
    assert {p.name for p in skills.iterdir()} == {"datachain"}
    assert (skills / "datachain" / "SDK.md").read_text() == "# DataChain SDK Rules\n"


def test_install_writes_only_skill_and_reference(tmp_path, fake_skills_src, fake_home):
    _run_install(fake_skills_src, fake_home, skills=None, target="claude", local=False)

    installed = fake_home / ".claude" / "skills" / "datachain"
    assert {p.name for p in installed.iterdir()} == {
        "SKILL.md",
        "SDK.md",
        ".datachain-installed",
    }


def test_list_skills_output(capsys):
    from datachain.cli.commands.skill import list_skills

    list_skills()
    out = capsys.readouterr().out
    assert "datachain" in out
    assert "core" not in out
    assert "knowledge" not in out
    assert "claude" in out
    assert "cursor" in out
    assert "codex" in out
    assert "pi" in out


def test_install_missing_source_returns_nonzero(tmp_path, fake_home):
    """If a skill source dir is missing, install returns 1."""
    from datachain.cli.commands.skill import install_skills

    # The default skill is absent even though a legacy skill is available.
    skills_src = tmp_path / "partial_src"
    core = skills_src / "core"
    core.mkdir(parents=True)
    (core / "SKILL.md").write_text("---\nname: core\n---\n# core\n")

    with (
        patch(
            "datachain.cli.commands.skill._skills_src",
            return_value=skills_src,
        ),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        result = install_skills(skills=None, target="claude", local=False)

    assert result == 1
    assert not (fake_home / ".claude" / "skills" / "core").exists()


def test_transform_cursor_mdc_no_frontmatter():
    """SKILL.md without frontmatter produces alwaysApply: false with inlined body."""
    from datachain.cli.commands.skill import _transform_cursor_mdc

    result = _transform_cursor_mdc(
        "# No frontmatter here\nRead `{skill_dir}/SDK.md`.\n"
    )
    raw_header = result.split("---", 2)[1]
    assert "globs:" not in raw_header
    header = yaml.safe_load(raw_header)
    assert header == {"description": "", "alwaysApply": False}
    assert "# No frontmatter here" in result
    assert "{skill_dir}/SDK.md" in result


def test_transform_cursor_mdc_missing_description():
    """SKILL.md with frontmatter but no description strips original frontmatter."""
    from datachain.cli.commands.skill import _transform_cursor_mdc

    result = _transform_cursor_mdc(
        "---\nname: test-skill\n---\n\n# Body\nSee `{skill_dir}/SDK.md`.\n"
    )
    raw_header = result.split("---", 2)[1]
    assert "globs:" not in raw_header
    header = yaml.safe_load(raw_header)
    assert header == {"description": "", "alwaysApply": False}
    assert "name: test-skill" not in result
    assert "# Body" in result
    assert "{skill_dir}/SDK.md" in result


def test_transform_cursor_mdc_quotes_yaml_special_chars():
    """Cursor frontmatter uses yaml.safe_dump so colons in description stay valid."""
    from datachain.cli.commands.skill import _transform_cursor_mdc

    result = _transform_cursor_mdc(
        "---\nname: datachain\ndescription: 'DataChain: query & evals'\n---\n# Body\n"
    )
    raw_header = result.split("---", 2)[1]
    assert "globs:" not in raw_header
    header = yaml.safe_load(raw_header)
    assert header == {
        "description": "DataChain: query & evals",
        "alwaysApply": False,
    }
    assert "# Body" in result


def test_transform_copilot_instructions_inlines_skill_body():
    """Copilot companion strips original frontmatter and inlines SKILL.md body."""
    from datachain.cli.commands.skill import _transform_copilot_instructions

    result = _transform_copilot_instructions(
        "---\n"
        "name: datachain-core\n"
        "description: SDK skill\n"
        "triggers: ['py']\n"
        "---\n\n"
        "# Body\nRead `{skill_dir}/SDK.md`.\n"
    )
    assert result.startswith("---\napplyTo: '**/*.py'\n---\n")
    assert "# Body" in result
    assert "{skill_dir}/SDK.md" in result
    assert "name: datachain-core" not in result
    assert "triggers:" not in result


def test_skills_src_resolves_real_package():
    """importlib.resources finds bundled SKILL.md, SDK.md, and reference guides."""
    from datachain.cli.commands.skill import _skills_src

    src = _skills_src()
    assert src.is_dir(), f"_skills_src() returned non-directory: {src}"
    for skill_name in SKILLS:
        skill_dir = src / skill_name
        assert (skill_dir / "SKILL.md").is_file(), (
            f"Missing bundled {skill_name}/SKILL.md"
        )
        assert (skill_dir / "SDK.md").is_file(), f"Missing bundled {skill_name}/SDK.md"
        refs_dir = skill_dir / "references"
        assert (refs_dir / "evals.md").is_file()
        assert (refs_dir / "robotics.md").is_file()


def _seed_someone_elses_jobs_skill(fake_home: Path, target: str = "cursor") -> Path:
    """A `jobs` skill datachain did not install. `skills/` is a shared namespace."""
    from datachain.cli.commands.skill import TARGET_LAYOUT

    skill_dir = fake_home / TARGET_LAYOUT[target][False][0] / "jobs"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: my-own-jobs\n---\n# mine\n")
    (skill_dir / "scripts" / "run.py").write_text("print('mine')\n")
    return skill_dir


def test_install_leaves_a_jobs_skill_we_did_not_install(
    tmp_path, fake_skills_src, fake_home
):
    """The sweep takes the retired datachain skill, not whatever shares its directory
    name. Deleting someone else's `jobs` would take their work with it."""
    skill_dir = _seed_someone_elses_jobs_skill(fake_home)

    _run_install(fake_skills_src, fake_home, skills=None, target="cursor", local=False)

    assert "my-own-jobs" in (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert (skill_dir / "scripts" / "run.py").exists()


def test_install_leaves_a_jobs_skill_that_only_writes_about_ours(
    tmp_path, fake_skills_src, fake_home
):
    """Ownership is the frontmatter, not any `name:` in the document. A skill that
    documents datachain's own would otherwise declare itself to be datachain's."""
    from datachain.cli.commands.skill import TARGET_LAYOUT

    skill_dir = fake_home / TARGET_LAYOUT["cursor"][False][0] / "jobs"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: my-own-jobs\n---\n"
        "# notes\n\nThe retired skill declared itself:\n\n"
        "```yaml\nname: datachain-jobs\n```\n"
    )
    (skill_dir / "scripts" / "run.py").write_text("print('mine')\n")

    _run_install(fake_skills_src, fake_home, skills=None, target="cursor", local=False)

    assert "my-own-jobs" in (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert (skill_dir / "scripts" / "run.py").exists()


def test_uninstall_leaves_a_jobs_skill_we_did_not_install(
    tmp_path, fake_skills_src, fake_home
):
    skill_dir = _seed_someone_elses_jobs_skill(fake_home)
    from datachain.cli.commands.skill import uninstall_skills

    with patch("pathlib.Path.home", return_value=fake_home):
        assert uninstall_skills(skills="jobs", target="cursor", local=False) == 0

    assert (skill_dir / "scripts" / "run.py").exists()


def test_uninstall_all_clears_a_retired_skill(tmp_path, fake_skills_src, fake_home):
    skills = _seed_legacy_skills(fake_home, "cursor", False)
    from datachain.cli.commands.skill import uninstall_skills

    with patch("pathlib.Path.home", return_value=fake_home):
        assert uninstall_skills(skills=None, target="cursor", local=False) == 0

    assert not any(skills.iterdir())
    assert not any((fake_home / ".cursor" / "rules").iterdir())


@pytest.mark.parametrize("name", ["jobs", "core", "knowledge"])
def test_uninstall_names_a_retired_skill(tmp_path, fake_skills_src, fake_home, name):
    skills = _seed_legacy_skills(fake_home, "cursor", False)
    skill_dir = skills / name
    command = fake_home / ".cursor" / "rules" / f"datachain-{name}.mdc"
    from datachain.cli.commands.skill import uninstall_skills

    with patch("pathlib.Path.home", return_value=fake_home):
        assert uninstall_skills(skills=name, target="cursor", local=False) == 0

    assert not skill_dir.exists()
    assert not command.exists()


@pytest.mark.parametrize("name", ["jobs", "core", "knowledge"])
def test_install_does_not_offer_a_retired_skill(
    tmp_path, fake_skills_src, fake_home, name
):
    from datachain.cli.commands.skill import install_skills

    with (
        patch("datachain.cli.commands.skill._skills_src", return_value=fake_skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
        pytest.raises(
            ValueError, match=rf"Unknown skill.*{name}.*Valid skills: datachain$"
        ),
    ):
        install_skills(skills=name, target="cursor", local=False)


def test_uninstall_error_names_the_retired_skill(tmp_path, fake_home):
    """Anyone who installed `jobs` must be able to see it is still removable."""
    from datachain.cli.commands.skill import uninstall_skills

    with (
        patch("pathlib.Path.home", return_value=fake_home),
        pytest.raises(ValueError, match=r"Valid skills:.*jobs"),
    ):
        uninstall_skills(skills="nope", target="cursor", local=False)


def _assert_companion_content(
    companion: Path,
    target: str,
    local: bool,
    project: Path,
    skill_header: dict,
    expected_dir: str,
) -> None:
    companion_text = companion.read_text(encoding="utf-8")
    assert "{skill_dir}" not in companion_text
    header = yaml.safe_load(companion_text.split("---", 2)[1])
    reference = f"{expected_dir}/SDK.md"
    if target in ("cursor", "copilot"):
        raw_header = companion_text.split("---", 2)[1]
        expected_header = (
            {
                "description": skill_header["description"],
                "alwaysApply": False,
            }
            if target == "cursor"
            else {"applyTo": "**/*.py"}
        )
        if target == "cursor":
            assert "globs:" not in raw_header
        assert header == expected_header
        assert "name: datachain" not in companion_text
        assert "# DataChain\n" in companion_text
        assert reference in companion_text
        assert f"{expected_dir}/references/evals.md" in companion_text
    else:
        assert header == skill_header
        assert reference in companion_text
    if local:
        assert project.as_posix() not in companion_text
    assert "# DataChain SDK Reference" not in companion_text


@pytest.mark.parametrize(
    "target,local,skills_path,companion_path",
    [
        ("claude", False, ".claude/skills", None),
        ("claude", True, ".claude/skills", ".claude/commands/datachain-datachain.md"),
        ("cursor", False, ".cursor/skills", ".cursor/rules/datachain-datachain.mdc"),
        ("cursor", True, ".cursor/skills", ".cursor/rules/datachain-datachain.mdc"),
        ("codex", False, ".codex/skills", None),
        ("codex", True, ".codex/skills", None),
        ("pi", False, ".pi/agent/skills", ".pi/agent/prompts/datachain-datachain.md"),
        ("pi", True, ".pi/skills", ".pi/prompts/datachain-datachain.md"),
        (
            "copilot",
            False,
            ".copilot/skills",
            ".copilot/instructions/datachain-datachain.instructions.md",
        ),
        (
            "copilot",
            True,
            ".datachain/skills",
            ".github/instructions/datachain-datachain.instructions.md",
        ),
    ],
)
def test_default_package_round_trip_and_reference_reachability(
    tmp_path, fake_home, monkeypatch, target, local, skills_path, companion_path
):
    from datachain.cli.commands.skill import (
        _skills_src,
        install_skills,
        uninstall_skills,
    )

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    base = project if local else fake_home
    skills_dir = base / skills_path
    dest = skills_dir / "datachain"
    expected = {
        (dest / name).relative_to(tmp_path).as_posix()
        for name in ("SKILL.md", "SDK.md", ".datachain-installed")
    }
    references_src = _skills_src() / "datachain" / "references"
    if references_src.is_dir():
        expected.update(
            (dest / "references" / path.name).relative_to(tmp_path).as_posix()
            for path in references_src.glob("*.md")
            if path.is_file()
        )
    if companion_path:
        expected.add((base / companion_path).relative_to(tmp_path).as_posix())

    def installed():
        return {
            p.relative_to(tmp_path).as_posix()
            for p in tmp_path.rglob("*")
            if p.is_file()
        }

    with patch("pathlib.Path.home", return_value=fake_home):
        assert install_skills(skills=None, target=target, local=local) == 0
        assert installed() == expected
        assert {p.name for p in skills_dir.iterdir()} == {"datachain"}
        dest = skills_dir / "datachain"
        ref_dest = dest.relative_to(project) if local else dest
        expected_dir = ref_dest.as_posix()
        sdk = dest / "SDK.md"
        sdk_content = sdk.read_text(encoding="utf-8")
        assert sdk_content.startswith("# DataChain SDK Reference\n")
        assert f"{expected_dir}/references/evals.md" in sdk_content
        assert f"{expected_dir}/references/robotics.md" in sdk_content
        assert "{skill_dir}" not in sdk_content
        assert not (dest / "reference.md").exists()
        content = (dest / "SKILL.md").read_text(encoding="utf-8")
        assert "{skill_dir}" not in content
        assert "name: datachain\n" in content
        reference = f"{expected_dir}/SDK.md"
        assert reference in content
        assert f"{expected_dir}/references/evals.md" in content
        assert f"{expected_dir}/references/robotics.md" in content
        if local:
            assert project.as_posix() not in content
            assert project.as_posix() not in sdk_content
        if companion_path:
            skill_header = yaml.safe_load(content.split("---", 2)[1])
            _assert_companion_content(
                base / companion_path,
                target,
                local,
                project,
                skill_header,
                expected_dir,
            )
        assert uninstall_skills(skills=None, target=target, local=local) == 0

    assert installed() == set()
    assert not dest.exists()
    if companion_path:
        assert not (base / companion_path).exists()


def _seed_legacy_skills(base, target, local, marked=False):
    from datachain.cli.commands.skill import RETIRED_SKILLS, TARGET_LAYOUT

    skills_path, commands_path, suffix = TARGET_LAYOUT[target][local]
    skills = base / skills_path
    for name in RETIRED_SKILLS:
        dest = skills / name
        dest.mkdir(parents=True)
        (dest / "SKILL.md").write_text(f"---\nname: datachain-{name}\n---\n")
        if marked:
            (dest / ".datachain-installed").write_text(name)
        if commands_path:
            command = base / commands_path / f"datachain-{name}{suffix}"
            command.parent.mkdir(parents=True, exist_ok=True)
            command.write_text(f"# datachain-{name}\n")
    return skills


@pytest.mark.parametrize("target", ["claude", "cursor", "codex", "pi", "copilot"])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("marked", [False, True])
def test_upgrade_removes_legacy_skills_and_preserves_data(
    tmp_path, fake_home, monkeypatch, target, local, marked
):
    from datachain.cli.commands.skill import TARGET_LAYOUT, install_skills

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    base = project if local else fake_home
    skills = _seed_legacy_skills(base, target, local, marked)
    untouched = [project / ".datachain" / "db", project / "dc-knowledge" / "index.md"]
    other = project / ".other-agent" / "skills" / "knowledge" / "SKILL.md"
    untouched.append(other)
    for path in untouched:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"user data")
    with patch("pathlib.Path.home", return_value=fake_home):
        assert install_skills(None, target, local) == 0
    assert {p.name for p in skills.iterdir()} == {"datachain"}
    _, commands_path, suffix = TARGET_LAYOUT[target][local]
    if commands_path:
        assert {p.name for p in (base / commands_path).iterdir()} == {
            f"datachain-datachain{suffix}"
        }
    assert all(path.read_bytes() == b"user data" for path in untouched)


@pytest.mark.parametrize("failure", ["missing_source", "missing_skill", "write_error"])
def test_failed_default_upgrade_keeps_legacy_skills(
    tmp_path, fake_home, monkeypatch, fake_skills_src, failure
):
    from datachain.cli.commands.skill import install_skills

    monkeypatch.chdir(tmp_path)
    with patch("pathlib.Path.home", return_value=fake_home):
        _seed_legacy_skills(tmp_path, "cursor", True, marked=True)
        before = {
            path: path.read_bytes()
            for path in (tmp_path / ".cursor").rglob("*")
            if path.is_file()
        }
        monkeypatch.setattr(
            "datachain.cli.commands.skill._skills_src", lambda: fake_skills_src
        )
        if failure == "write_error":
            with (
                patch(
                    "datachain.cli.commands.skill._write_text_atomic",
                    side_effect=OSError("write failed"),
                ),
                pytest.raises(OSError, match="write failed"),
            ):
                install_skills(None, "cursor", True)
        else:
            (fake_skills_src / "datachain" / "SKILL.md").unlink()
            if failure == "missing_source":
                import shutil

                shutil.rmtree(fake_skills_src / "datachain")
            assert install_skills(None, "cursor", True) == 1
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("name", ["core", "knowledge"])
def test_upgrade_preserves_unrelated_legacy_named_skill(
    tmp_path, fake_home, monkeypatch, name
):
    from datachain.cli.commands.skill import install_skills, uninstall_skills

    monkeypatch.chdir(tmp_path)
    dest = tmp_path / ".cursor" / "skills" / name
    dest.mkdir(parents=True)
    content = f"---\nname: my-{name}\n---\nUser instructions\n"
    (dest / "SKILL.md").write_text(content)
    companion = tmp_path / ".cursor" / "rules" / f"datachain-{name}.mdc"
    companion.parent.mkdir(parents=True)
    companion.write_text("User-written companion instructions")
    with patch("pathlib.Path.home", return_value=fake_home):
        assert install_skills(None, "cursor", True) == 0
        assert (dest / "SKILL.md").read_text() == content
        assert uninstall_skills(None, "cursor", True) == 0
    assert (dest / "SKILL.md").read_text() == content
    assert companion.read_text() == "User-written companion instructions"


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
def test_install_refuses_unrelated_datachain_skill(
    tmp_path, fake_home, monkeypatch, capsys, encoding
):
    from datachain.cli.commands.skill import install_skills

    monkeypatch.chdir(tmp_path)
    dest = tmp_path / ".cursor" / "skills" / "datachain"
    dest.mkdir(parents=True)
    content = "---\nname: datachain\ndescription: Café personnel\n---\n"
    (dest / "SKILL.md").write_text(content, encoding=encoding)
    (dest / "notes.txt").write_text("mine")
    with patch("pathlib.Path.home", return_value=fake_home):
        assert install_skills(None, "cursor", True) == 1
    assert (dest / "SKILL.md").read_text(encoding=encoding) == content
    assert (dest / "notes.txt").read_text(encoding="utf-8") == "mine"
    assert not (tmp_path / ".cursor" / "rules").exists()
    assert "Cannot overwrite unrelated skill" in capsys.readouterr().err
    from datachain.cli.commands.skill import uninstall_skills

    with patch("pathlib.Path.home", return_value=fake_home):
        assert uninstall_skills(None, "cursor", True) == 0
    assert (dest / "SKILL.md").read_text(encoding=encoding) == content
    assert (dest / "notes.txt").read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize(
    "encoding,profile",
    [("utf-8", "José"), ("cp1252", "José"), ("cp1251", "Дмитрий")],
)
def test_default_upgrade_removes_previous_release_skills(
    tmp_path, fake_home, monkeypatch, encoding, profile
):
    from datachain.cli.commands.skill import install_skills

    monkeypatch.chdir(tmp_path)
    with patch("pathlib.Path.home", return_value=fake_home):
        skills = _seed_legacy_skills(tmp_path, "cursor", True)
        for name in ("core", "knowledge"):
            text = f"---\nname: datachain-{name}\n---\nProfile: C:\\Users\\{profile}\n"
            (skills / name / "SKILL.md").write_bytes(text.encode(encoding))
        assert install_skills(None, "cursor", True) == 0

    assert {p.name for p in skills.iterdir()} == {"datachain"}
    assert {p.name for p in (tmp_path / ".cursor" / "rules").iterdir()} == {
        "datachain-datachain.mdc"
    }


def test_uninstall_reports_only_requested_missing_skills(
    tmp_path, fake_home, monkeypatch, capsys
):
    from datachain.cli.commands.skill import install_skills, uninstall_skills

    monkeypatch.chdir(tmp_path)
    with patch("pathlib.Path.home", return_value=fake_home):
        assert uninstall_skills(None, "cursor", True) == 0
        assert capsys.readouterr().out == "No DataChain skills found.\n"
        assert install_skills(None, "cursor", True) == 0
        capsys.readouterr()
        assert uninstall_skills(None, "cursor", True) == 0
        assert "Not found" not in capsys.readouterr().out
        assert uninstall_skills("core", "cursor", True) == 0
        assert capsys.readouterr().out == "Not found (already uninstalled): core\n"


@pytest.mark.parametrize("write_first", [False, True])
def test_interrupted_install_can_be_retried(
    tmp_path, fake_home, monkeypatch, write_first
):
    from datachain.cli.commands import skill

    monkeypatch.chdir(tmp_path)
    original = skill._write_text_atomic

    def interrupted(path, content):
        if path.name == "SDK.md":
            if write_first:
                original(path, content)
            raise OSError("disk full")
        return original(path, content)

    with patch("pathlib.Path.home", return_value=fake_home):
        with patch.object(skill, "_write_text_atomic", interrupted):
            with pytest.raises(OSError, match="disk full"):
                skill.install_skills(None, "claude", True)
        assert not (tmp_path / ".claude/skills/datachain").exists()
        assert skill.install_skills(None, "claude", True) == 0
        assert skill.uninstall_skills(None, "claude", True) == 0


@pytest.mark.parametrize("upgrade", [False, True])
def test_interrupted_skill_rewrite_preserves_retryable_ownership(
    tmp_path, fake_home, monkeypatch, upgrade
):
    from datachain.cli.commands import skill

    monkeypatch.chdir(tmp_path)
    original = Path.write_text

    def interrupted(path, *args, **kwargs):
        if path.name == "SKILL.md":
            original(path, "", encoding="utf-8")
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    with patch("pathlib.Path.home", return_value=fake_home):
        if upgrade:
            assert skill.install_skills(None, "claude", True) == 0
        with patch.object(Path, "write_text", interrupted):
            with pytest.raises(OSError, match="disk full"):
                skill.install_skills(None, "claude", True)
        dest = tmp_path / ".claude/skills/datachain"
        if upgrade:
            assert skill._installed_by_datachain(dest, "datachain")
        else:
            assert not dest.exists()
        assert skill.install_skills(None, "claude", True) == 0
        assert skill.uninstall_skills(None, "claude", True) == 0


@pytest.mark.parametrize("action", ["install", "uninstall"])
def test_marker_only_install_can_be_retried_or_removed(
    tmp_path, fake_home, fake_skills_src, monkeypatch, action
):
    from datachain.cli.commands import skill

    monkeypatch.chdir(tmp_path)
    dest = tmp_path / ".claude/skills/datachain"
    dest.mkdir(parents=True)
    (dest / ".datachain-installed").write_text("datachain")

    with (
        patch("pathlib.Path.home", return_value=fake_home),
        patch.object(skill, "_skills_src", return_value=fake_skills_src),
    ):
        if action == "install":
            assert skill.install_skills(None, "claude", True) == 0
            assert (dest / "SKILL.md").is_file()
            assert (dest / "SDK.md").is_file()
        else:
            assert skill.uninstall_skills(None, "claude", True) == 0
            assert not dest.exists()


def test_failed_sdk_upgrade_preserves_installed_reference(
    tmp_path, fake_home, fake_skills_src, monkeypatch
):
    from datachain.cli.commands import skill

    monkeypatch.chdir(tmp_path)
    original = Path.write_text
    dest = tmp_path / ".claude/skills/datachain"

    def interrupted(path, *args, **kwargs):
        if path.name == "SDK.md":
            original(path, "partial", encoding="utf-8")
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    with (
        patch("pathlib.Path.home", return_value=fake_home),
        patch.object(skill, "_skills_src", return_value=fake_skills_src),
    ):
        assert skill.install_skills(None, "claude", True) == 0
        sdk = (dest / "SDK.md").read_text()
        (fake_skills_src / "datachain/SDK.md").write_text("new reference")
        with patch.object(Path, "write_text", interrupted):
            with pytest.raises(OSError, match="disk full"):
                skill.install_skills(None, "claude", True)
        assert (dest / "SDK.md").read_text() == sdk
        assert skill.install_skills(None, "claude", True) == 0
        assert (dest / "SDK.md").read_text() == "new reference"


@pytest.mark.parametrize("local", [False, True])
def test_install_resolves_skill_dir_in_sdk_skill_and_references(
    tmp_path, fake_home, monkeypatch, local
):
    from datachain.cli.commands.skill import install_skills

    skills_src = tmp_path / "skills_src"
    (skills_src / "datachain" / "references").mkdir(parents=True)
    placeholder = "{skill_dir}"
    (skills_src / "datachain" / "SDK.md").write_text(
        f"# DataChain SDK Rules\nSee `{placeholder}/references/topic.md`.\n"
    )
    (skills_src / "datachain" / "SKILL.md").write_text(
        "---\nname: datachain\ndescription: Test skill\n---\n"
        f"Read `{placeholder}/SDK.md` and `{placeholder}/references/topic.md`.\n"
    )
    (skills_src / "datachain" / "references" / "topic.md").write_text(
        f"Back to `{placeholder}/SDK.md`.\n"
    )

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    with (
        patch("datachain.cli.commands.skill._skills_src", return_value=skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        assert install_skills(skills=None, target="claude", local=local) == 0

    base = project if local else fake_home
    dest = base / ".claude" / "skills" / "datachain"
    expected_dir = ".claude/skills/datachain" if local else dest.as_posix()
    for file_path in (
        dest / "SDK.md",
        dest / "SKILL.md",
        dest / "references" / "topic.md",
    ):
        text = file_path.read_text(encoding="utf-8")
        assert "{skill_dir}" not in text
        assert expected_dir in text


def test_install_prunes_owned_stale_refs_and_keeps_user_markdown(
    tmp_path, fake_home, fake_skills_src, monkeypatch
):
    from datachain.cli.commands.skill import install_skills

    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    (refs / "old.md").write_text("# Old\n")
    (refs / "keep.md").write_text("# Keep\n")

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    with (
        patch("datachain.cli.commands.skill._skills_src", return_value=fake_skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        assert install_skills(None, "claude", True) == 0
        dest_refs = project / ".claude" / "skills" / "datachain" / "references"
        (dest_refs / "local.md").write_text("# User local guide\n")
        (dest_refs / "my_notes.txt").write_text("user note")

        (refs / "old.md").unlink()
        assert install_skills(None, "claude", True) == 0
        assert not (dest_refs / "old.md").exists()
        assert (dest_refs / "keep.md").is_file()
        assert (dest_refs / "local.md").read_text() == "# User local guide\n"
        assert (dest_refs / "my_notes.txt").read_text() == "user note"


def test_install_case_differing_ref_does_not_self_delete(
    tmp_path, fake_home, fake_skills_src, monkeypatch
):
    """Renaming `EVALS.md` -> `evals.md` must never unlink the new file on APFS/NTFS."""
    from datachain.cli.commands import skill

    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    (refs / "EVALS.md").write_text("# Old Evals\n")

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    with (
        patch.object(skill, "_skills_src", return_value=fake_skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        assert skill.install_skills(None, "claude", True) == 0
        dest_refs = project / ".claude" / "skills" / "datachain" / "references"
        assert (dest_refs / "EVALS.md").read_text() == "# Old Evals\n"

        (refs / "EVALS.md").unlink()
        (refs / "evals.md").write_text("# New Evals\n")
        assert skill.install_skills(None, "claude", True) == 0
        assert (dest_refs / "evals.md").read_text() == "# New Evals\n"

        # Also verify the samefile guard directly on case-sensitive filesystems.
        existing = dest_refs / "evals.md"
        with patch.object(Path, "samefile", return_value=True):
            skill._prune_references(
                dest_refs.parent, {"EVALS.md"}, {"evals.md"}, [existing]
            )
        assert existing.read_text() == "# New Evals\n"


def test_install_preflight_rejects_symlinks_and_non_dir_without_mutating_existing(
    tmp_path, fake_home, fake_skills_src, monkeypatch
):
    from datachain.cli.commands import skill

    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    (refs / "a_first.md").write_text("# First v1\n")
    (refs / "z_second.md").write_text("# Second v1\n")

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    outside = tmp_path / "outside"
    outside.mkdir()
    dest = project / ".claude" / "skills" / "datachain"
    dest.parent.mkdir(parents=True)
    dest.symlink_to(outside)

    with (
        patch.object(skill, "_skills_src", return_value=fake_skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        assert skill.install_skills(None, "claude", True) == 1
        dest.unlink()

        assert skill.install_skills(None, "claude", True) == 0
        old_skill = (dest / "SKILL.md").read_text()
        old_sdk = (dest / "SDK.md").read_text()
        old_first = (dest / "references" / "a_first.md").read_text()

        # Prepare an upgrade with updated SDK, SKILL, and references.
        (fake_skills_src / "datachain" / "SDK.md").write_text("# Updated SDK\n")
        (fake_skills_src / "datachain" / "SKILL.md").write_text(
            "---\nname: datachain\ndescription: New\n---\n# Updated\n"
        )
        (refs / "a_first.md").write_text("# First v2\n")

        # 1. Symlinked reference target fails preflight without mutating SDK/SKILL/refs.
        (dest / "references" / "z_second.md").unlink()
        (dest / "references" / "z_second.md").symlink_to(outside / "leak.md")
        with pytest.raises(ValueError, match="symlinked reference"):
            skill.install_skills(None, "claude", True)
        assert (dest / "SDK.md").read_text() == old_sdk
        assert (dest / "SKILL.md").read_text() == old_skill
        assert (dest / "references" / "a_first.md").read_text() == old_first

        # 2. Non-directory references path fails preflight without mutating SDK/SKILL.
        import shutil

        shutil.rmtree(dest / "references")
        (dest / "references").write_text("not a dir")
        with pytest.raises(ValueError, match="Expected directory"):
            skill.install_skills(None, "claude", True)
        assert (dest / "SDK.md").read_text() == old_sdk
        assert (dest / "SKILL.md").read_text() == old_skill


def test_upgrade_from_0634_in_place_and_followup_retirement(
    tmp_path, fake_home, monkeypatch
):
    """Upgrade from 0.63.4 layout (1-line marker, no references/, alwaysApply: true)."""
    import shutil

    from datachain.cli.commands import skill

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    dest = project / ".cursor" / "skills" / "datachain"
    dest.mkdir(parents=True)
    (dest / "SKILL.md").write_text(
        "---\nname: datachain\ndescription: Old 0.63.4 skill\n---\n# Old\n"
    )
    (dest / "SDK.md").write_text("# Old 0.63.4 SDK\n")
    (dest / ".datachain-installed").write_text("datachain")

    companion = project / ".cursor" / "rules" / "datachain-datachain.mdc"
    companion.parent.mkdir(parents=True)
    companion.write_text(
        "---\ndescription: Old\nglobs: null\nalwaysApply: true\n---\n# Old\n"
    )

    with patch("pathlib.Path.home", return_value=fake_home):
        assert skill.install_skills(None, "cursor", True) == 0

    assert (dest / "references" / "evals.md").is_file()
    assert (dest / "references" / "robotics.md").is_file()
    marker_lines = (
        (dest / ".datachain-installed").read_text(encoding="utf-8").splitlines()
    )
    assert marker_lines == ["datachain", "evals.md", "robotics.md"]

    mdc_text = companion.read_text(encoding="utf-8")
    raw_header = mdc_text.split("---", 2)[1]
    assert "globs:" not in raw_header
    header = yaml.safe_load(raw_header)
    assert header["alwaysApply"] is False
    assert "description" in header

    # Follow-up upgrade retiring robotics.md prunes it cleanly.
    next_src = tmp_path / "next_skills_src"
    shutil.copytree(skill._skills_src() / "datachain", next_src / "datachain")
    (next_src / "datachain" / "references" / "robotics.md").unlink()

    with (
        patch.object(skill, "_skills_src", return_value=next_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        assert skill.install_skills(None, "cursor", True) == 0

    assert (dest / "references" / "evals.md").is_file()
    assert not (dest / "references" / "robotics.md").exists()
    assert (dest / ".datachain-installed").read_text(encoding="utf-8").splitlines() == [
        "datachain",
        "evals.md",
    ]


@pytest.mark.parametrize(
    "case,match",
    [
        ("symlink_commands_dir", "symlinked companion directory"),
        ("file_commands_dir", "Expected directory at companion directory"),
        ("symlink_companion", "symlinked companion file"),
        ("dir_companion", "Expected file at companion file"),
    ],
)
def test_install_preflight_rejects_bad_companion_without_mutating_dest(
    tmp_path, fake_home, fake_skills_src, monkeypatch, case, match
):
    import shutil

    from datachain.cli.commands import skill

    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    (refs / "guide.md").write_text("# Guide v1\n")

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    with (
        patch.object(skill, "_skills_src", return_value=fake_skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        assert skill.install_skills(None, "cursor", True) == 0

        dest = project / ".cursor" / "skills" / "datachain"
        commands_dir = project / ".cursor" / "rules"
        companion = commands_dir / "datachain-datachain.mdc"

        before = {
            name: (dest / name).read_text(encoding="utf-8")
            for name in (
                "SKILL.md",
                "SDK.md",
                ".datachain-installed",
                "references/guide.md",
            )
        }

        # Stage an upgrade in source.
        (fake_skills_src / "datachain" / "SDK.md").write_text("# SDK v2\n")
        (fake_skills_src / "datachain" / "SKILL.md").write_text(
            "---\nname: datachain\ndescription: v2\n---\n# v2\n"
        )
        (refs / "guide.md").write_text("# Guide v2\n")

        outside = tmp_path / "outside"
        outside.mkdir()
        if case == "symlink_commands_dir":
            shutil.rmtree(commands_dir)
            commands_dir.symlink_to(outside)
        elif case == "file_commands_dir":
            shutil.rmtree(commands_dir)
            commands_dir.write_text("not a dir")
        elif case == "symlink_companion":
            companion.unlink()
            companion.symlink_to(outside / "target.mdc")
        elif case == "dir_companion":
            companion.unlink()
            companion.mkdir()

        with pytest.raises(ValueError, match=match):
            skill.install_skills(None, "cursor", True)

        for name, expected_text in before.items():
            assert (dest / name).read_text(encoding="utf-8") == expected_text


def test_prune_references_failure_retried_on_next_install(
    tmp_path, fake_home, fake_skills_src, monkeypatch
):
    from datachain.cli.commands import skill

    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    (refs / "old.md").write_text("# Old\n")
    (refs / "keep.md").write_text("# Keep\n")

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    with (
        patch.object(skill, "_skills_src", return_value=fake_skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        assert skill.install_skills(None, "claude", True) == 0

        dest = project / ".claude" / "skills" / "datachain"
        dest_refs = dest / "references"
        assert (dest_refs / "old.md").is_file()

        # Retire old.md and introduce new.md.
        (refs / "old.md").unlink()
        (refs / "new.md").write_text("# New\n")

        original_unlink = Path.unlink
        failed_once = False

        def fail_once_on_old(self, *args, **kwargs):
            nonlocal failed_once
            if not failed_once and self.name == "old.md":
                failed_once = True
                raise PermissionError("file locked")
            return original_unlink(self, *args, **kwargs)

        with (
            patch.object(Path, "unlink", fail_once_on_old),
            pytest.raises(PermissionError, match="file locked"),
        ):
            skill.install_skills(None, "claude", True)

        # Failed prune must keep old.md (and new.md) tracked in the marker.
        assert (dest_refs / "old.md").is_file()
        assert (dest_refs / "new.md").is_file()
        assert set(
            (dest / ".datachain-installed").read_text(encoding="utf-8").splitlines()[1:]
        ) == {"keep.md", "new.md", "old.md"}

        # Subsequent retry prunes old.md and narrows the marker.
        assert skill.install_skills(None, "claude", True) == 0
        assert not (dest_refs / "old.md").exists()
        assert (dest_refs / "keep.md").is_file()
        assert (dest_refs / "new.md").is_file()
        assert (dest / ".datachain-installed").read_text(
            encoding="utf-8"
        ).splitlines() == ["datachain", "keep.md", "new.md"]


def test_resolve_placeholders_windows_path_with_spaces():
    from datachain.cli.commands.skill import _resolve_placeholders

    win_dest = PureWindowsPath("C:/Users/Jane Doe/.claude/skills/datachain")
    resolved = _resolve_placeholders(
        "Read `{skill_dir}/SDK.md` and `{skill_dir}/references/evals.md`.",
        win_dest,  # type: ignore[arg-type]
    )
    assert resolved == (
        "Read `C:/Users/Jane Doe/.claude/skills/datachain/SDK.md` "
        "and `C:/Users/Jane Doe/.claude/skills/datachain/references/evals.md`."
    )


def test_read_install_marker_rejects_traversal_symlinks_and_non_md(tmp_path):
    from datachain.cli.commands.skill import _INSTALL_MARKER, _read_install_marker

    dest = tmp_path / "skill"
    dest.mkdir()
    marker = dest / _INSTALL_MARKER
    marker.write_text(
        "datachain\n"
        "evals.md\n"
        "../escape.md\n"
        "..\\escape_win.md\n"
        "sub/nested.md\n"
        "/abs/path.md\n"
        "notes.txt\n"
        "   \n"
        "robotics.md\n",
        encoding="utf-8",
    )
    assert _read_install_marker(dest) == ("datachain", {"evals.md", "robotics.md"})

    # Symlinked marker is rejected outright.
    outside = tmp_path / "outside-marker"
    outside.write_text("datachain\nevals.md\n", encoding="utf-8")
    marker.unlink()
    marker.symlink_to(outside)
    assert _read_install_marker(dest) is None


@pytest.mark.parametrize("with_user_file", [False, True])
def test_prune_references_removes_empty_dir_only_when_no_user_files(
    tmp_path, fake_home, fake_skills_src, monkeypatch, with_user_file
):
    from datachain.cli.commands import skill

    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    (refs / "only.md").write_text("# Only\n")

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    with (
        patch.object(skill, "_skills_src", return_value=fake_skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        assert skill.install_skills(None, "claude", True) == 0
        dest = project / ".claude" / "skills" / "datachain"
        dest_refs = dest / "references"
        assert (dest_refs / "only.md").is_file()

        if with_user_file:
            (dest_refs / "custom.md").write_text("# User guide\n")

        # Empty out bundled references.
        (refs / "only.md").unlink()
        assert skill.install_skills(None, "claude", True) == 0
        assert not (dest_refs / "only.md").exists()
        assert (dest / ".datachain-installed").read_text(encoding="utf-8") == (
            "datachain"
        )
        if with_user_file:
            assert dest_refs.is_dir()
            assert (dest_refs / "custom.md").read_text() == "# User guide\n"
        else:
            assert not dest_refs.exists()
