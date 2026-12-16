"""Tests for the `datachain skill` CLI command."""

import shutil
from pathlib import Path, PureWindowsPath
from unittest.mock import patch

import pytest
import yaml

from datachain.cli.commands import skill
from datachain.cli.commands.skill import (
    _INSTALL_MARKER,
    RETIRED_SKILLS,
    SKILLS,
    TARGET_LAYOUT,
    _read_install_marker,
    _resolve_placeholders,
    _skills_src,
    _transform_copilot_instructions,
    _transform_cursor_mdc,
    install_skills,
    list_skills,
    uninstall_skills,
)
from datachain.cli.parser import get_parser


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


@pytest.fixture()
def project_home(tmp_path, fake_home, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    return project, fake_home


@pytest.fixture()
def skill_env(project_home, fake_skills_src, monkeypatch):
    project, fake_home = project_home
    monkeypatch.setattr(skill, "_skills_src", lambda: fake_skills_src)
    return project, fake_home, fake_skills_src


def test_skill_install_defaults():
    args = get_parser().parse_args(["skill", "install"])
    assert args.command == "skill"
    assert args.skill_cmd == "install"
    assert args.skills is None
    assert args.target == "claude"
    assert args.local is False


def test_skill_install_one_skill():
    args = get_parser().parse_args(["skill", "install", "datachain"])
    assert args.skills == "datachain"


def test_skill_install_multiple_skills():
    args = get_parser().parse_args(["skill", "install", "graph,core"])
    assert args.skills == "graph,core"


@pytest.mark.parametrize("target", ["claude", "cursor", "codex", "pi", "copilot"])
def test_skill_install_targets(target):
    args = get_parser().parse_args(["skill", "install", "--target", target])
    assert args.target == target


def test_skill_install_local_flag():
    args = get_parser().parse_args(["skill", "install", "--local"])
    assert args.local is True


def test_skill_install_invalid_target():
    with pytest.raises(SystemExit):
        get_parser().parse_args(["skill", "install", "--target", "vscode"])


def test_skill_list_no_args():
    args = get_parser().parse_args(["skill", "list"])
    assert args.command == "skill"
    assert args.skill_cmd == "list"


def test_install_invalid_skill_raises(skill_env):
    with pytest.raises(ValueError, match=r"Unknown skill.*nope"):
        install_skills(skills="nope", target="claude", local=False)


def test_install_explicit_datachain(skill_env):
    _, fake_home, _ = skill_env
    assert install_skills(skills="datachain", target="claude", local=False) == 0
    skills = fake_home / ".claude" / "skills"
    assert {p.name for p in skills.iterdir()} == {"datachain"}
    installed = skills / "datachain"
    assert {p.name for p in installed.iterdir()} == {
        "SKILL.md",
        "SDK.md",
        ".datachain-installed",
    }
    assert (installed / "SDK.md").read_text() == "# DataChain SDK Rules\n"


def test_list_skills_output(capsys):
    list_skills()
    out = capsys.readouterr().out
    assert "datachain" in out
    assert "core" not in out
    assert "knowledge" not in out
    for target in ("claude", "cursor", "codex", "pi", "copilot"):
        assert target in out


def test_install_missing_source_returns_nonzero(tmp_path, project_home, monkeypatch):
    """If a skill source dir is missing, install returns 1."""
    _, fake_home = project_home
    skills_src = tmp_path / "partial_src"
    core = skills_src / "core"
    core.mkdir(parents=True)
    (core / "SKILL.md").write_text("---\nname: core\n---\n# core\n")
    monkeypatch.setattr(skill, "_skills_src", lambda: skills_src)

    assert install_skills(skills=None, target="claude", local=False) == 1
    assert not (fake_home / ".claude" / "skills" / "core").exists()


@pytest.mark.parametrize(
    "source,expected_desc,expected_body,forbidden",
    [
        (
            "# No frontmatter here\nRead `{skill_dir}/SDK.md`.\n",
            "",
            ["# No frontmatter here", "{skill_dir}/SDK.md"],
            [],
        ),
        (
            "---\nname: test-skill\n---\n\n# Body\nSee `{skill_dir}/SDK.md`.\n",
            "",
            ["# Body", "{skill_dir}/SDK.md"],
            ["name: test-skill"],
        ),
        (
            (
                "---\nname: datachain\ndescription: 'DataChain: query & evals'\n"
                "---\n# Body\n"
            ),
            "DataChain: query & evals",
            ["# Body"],
            ["name: datachain"],
        ),
    ],
)
def test_transform_cursor_mdc(source, expected_desc, expected_body, forbidden):
    result = _transform_cursor_mdc(source)
    raw_header = result.split("---", 2)[1]
    assert "globs:" not in raw_header
    assert yaml.safe_load(raw_header) == {
        "description": expected_desc,
        "alwaysApply": False,
    }
    for snippet in expected_body:
        assert snippet in result
    for snippet in forbidden:
        assert snippet not in result


def test_transform_copilot_instructions_inlines_skill_body():
    """Copilot companion strips original frontmatter and inlines SKILL.md body."""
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
    src = _skills_src()
    assert src.is_dir(), f"_skills_src() returned non-directory: {src}"
    for skill_name in SKILLS:
        skill_dir = src / skill_name
        assert (skill_dir / "SKILL.md").is_file()
        assert (skill_dir / "SDK.md").is_file()
        refs_dir = skill_dir / "references"
        assert (refs_dir / "evals.md").is_file()
        assert (refs_dir / "robotics.md").is_file()


def _seed_someone_elses_jobs_skill(fake_home: Path, target: str = "cursor") -> Path:
    """A `jobs` skill datachain did not install. `skills/` is a shared namespace."""
    skill_dir = fake_home / TARGET_LAYOUT[target][False][0] / "jobs"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: my-own-jobs\n---\n# mine\n")
    (skill_dir / "scripts" / "run.py").write_text("print('mine')\n")
    return skill_dir


def test_install_leaves_a_jobs_skill_we_did_not_install(skill_env):
    """The sweep takes the retired datachain skill, not whatever shares its dir name."""
    _, fake_home, _ = skill_env
    skill_dir = _seed_someone_elses_jobs_skill(fake_home)

    assert install_skills(skills=None, target="cursor", local=False) == 0
    assert "my-own-jobs" in (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert (skill_dir / "scripts" / "run.py").exists()


def test_install_leaves_a_jobs_skill_that_only_writes_about_ours(skill_env):
    """Ownership is the frontmatter, not any `name:` in the document body."""
    _, fake_home, _ = skill_env
    skill_dir = fake_home / TARGET_LAYOUT["cursor"][False][0] / "jobs"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: my-own-jobs\n---\n"
        "# notes\n\nThe retired skill declared itself:\n\n"
        "```yaml\nname: datachain-jobs\n```\n"
    )
    (skill_dir / "scripts" / "run.py").write_text("print('mine')\n")

    assert install_skills(skills=None, target="cursor", local=False) == 0
    assert "my-own-jobs" in (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert (skill_dir / "scripts" / "run.py").exists()


def test_uninstall_leaves_a_jobs_skill_we_did_not_install(skill_env):
    _, fake_home, _ = skill_env
    skill_dir = _seed_someone_elses_jobs_skill(fake_home)

    assert uninstall_skills(skills="jobs", target="cursor", local=False) == 0
    assert (skill_dir / "scripts" / "run.py").exists()


def test_uninstall_all_clears_a_retired_skill(skill_env):
    _, fake_home, _ = skill_env
    skills = _seed_legacy_skills(fake_home, "cursor", False)

    assert uninstall_skills(skills=None, target="cursor", local=False) == 0
    assert not any(skills.iterdir())
    assert not any((fake_home / ".cursor" / "rules").iterdir())


@pytest.mark.parametrize("name", ["jobs", "core", "knowledge"])
def test_uninstall_names_a_retired_skill(skill_env, name):
    _, fake_home, _ = skill_env
    skills = _seed_legacy_skills(fake_home, "cursor", False)
    command = fake_home / ".cursor" / "rules" / f"datachain-{name}.mdc"

    assert uninstall_skills(skills=name, target="cursor", local=False) == 0
    assert not (skills / name).exists()
    assert not command.exists()


@pytest.mark.parametrize("name", ["jobs", "core", "knowledge"])
def test_install_does_not_offer_a_retired_skill(skill_env, name):
    with pytest.raises(
        ValueError, match=rf"Unknown skill.*{name}.*Valid skills: datachain$"
    ):
        install_skills(skills=name, target="cursor", local=False)


def test_uninstall_error_names_the_retired_skill(project_home):
    """Anyone who installed `jobs` must be able to see it is still removable."""
    with pytest.raises(ValueError, match=r"Valid skills:.*jobs"):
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
    raw_header = companion_text.split("---", 2)[1]
    header = yaml.safe_load(raw_header)
    reference = f"{expected_dir}/SDK.md"
    if target in ("cursor", "copilot"):
        expected_header = (
            {"description": skill_header["description"], "alwaysApply": False}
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
    tmp_path, project_home, target, local, skills_path, companion_path
):
    project, fake_home = project_home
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

    assert install_skills(skills=None, target=target, local=local) == 0
    assert installed() == expected
    assert {p.name for p in skills_dir.iterdir()} == {"datachain"}
    expected_dir = (dest.relative_to(project) if local else dest).as_posix()

    sdk_content = (dest / "SDK.md").read_text(encoding="utf-8")
    assert sdk_content.startswith("# DataChain SDK Reference\n")
    assert f"{expected_dir}/references/evals.md" in sdk_content
    assert f"{expected_dir}/references/robotics.md" in sdk_content
    assert "{skill_dir}" not in sdk_content
    assert not (dest / "reference.md").exists()

    content = (dest / "SKILL.md").read_text(encoding="utf-8")
    assert "{skill_dir}" not in content
    assert "name: datachain\n" in content
    assert f"{expected_dir}/SDK.md" in content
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
    project_home, target, local, marked
):
    project, fake_home = project_home
    base = project if local else fake_home
    skills = _seed_legacy_skills(base, target, local, marked)
    untouched = [
        project / ".datachain" / "db",
        project / "dc-knowledge" / "index.md",
        project / ".other-agent" / "skills" / "knowledge" / "SKILL.md",
    ]
    for path in untouched:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"user data")

    assert install_skills(None, target, local) == 0
    assert {p.name for p in skills.iterdir()} == {"datachain"}
    _, commands_path, suffix = TARGET_LAYOUT[target][local]
    if commands_path:
        assert {p.name for p in (base / commands_path).iterdir()} == {
            f"datachain-datachain{suffix}"
        }
    assert all(path.read_bytes() == b"user data" for path in untouched)


@pytest.mark.parametrize("failure", ["missing_source", "missing_skill", "write_error"])
def test_failed_default_upgrade_keeps_legacy_skills(skill_env, failure):
    project, _, fake_skills_src = skill_env
    _seed_legacy_skills(project, "cursor", True, marked=True)
    before = {
        path: path.read_bytes()
        for path in (project / ".cursor").rglob("*")
        if path.is_file()
    }
    if failure == "write_error":
        with (
            patch.object(
                skill, "_write_text_atomic", side_effect=OSError("write failed")
            ),
            pytest.raises(OSError, match="write failed"),
        ):
            install_skills(None, "cursor", True)
    else:
        (fake_skills_src / "datachain" / "SKILL.md").unlink()
        if failure == "missing_source":
            shutil.rmtree(fake_skills_src / "datachain")
        assert install_skills(None, "cursor", True) == 1
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("name", ["core", "knowledge"])
def test_upgrade_preserves_unrelated_legacy_named_skill(project_home, name):
    project, _ = project_home
    dest = project / ".cursor" / "skills" / name
    dest.mkdir(parents=True)
    content = f"---\nname: my-{name}\n---\nUser instructions\n"
    (dest / "SKILL.md").write_text(content)
    companion = project / ".cursor" / "rules" / f"datachain-{name}.mdc"
    companion.parent.mkdir(parents=True)
    companion.write_text("User-written companion instructions")

    assert install_skills(None, "cursor", True) == 0
    assert (dest / "SKILL.md").read_text() == content
    assert uninstall_skills(None, "cursor", True) == 0
    assert (dest / "SKILL.md").read_text() == content
    assert companion.read_text() == "User-written companion instructions"


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
def test_install_refuses_unrelated_datachain_skill(project_home, capsys, encoding):
    project, _ = project_home
    dest = project / ".cursor" / "skills" / "datachain"
    dest.mkdir(parents=True)
    content = "---\nname: datachain\ndescription: Café personnel\n---\n"
    (dest / "SKILL.md").write_text(content, encoding=encoding)
    (dest / "notes.txt").write_text("mine")

    assert install_skills(None, "cursor", True) == 1
    assert (dest / "SKILL.md").read_text(encoding=encoding) == content
    assert (dest / "notes.txt").read_text(encoding="utf-8") == "mine"
    assert not (project / ".cursor" / "rules").exists()
    assert "Cannot overwrite unrelated skill" in capsys.readouterr().err

    assert uninstall_skills(None, "cursor", True) == 0
    assert (dest / "SKILL.md").read_text(encoding=encoding) == content
    assert (dest / "notes.txt").read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize(
    "encoding,profile",
    [("utf-8", "José"), ("cp1252", "José"), ("cp1251", "Дмитрий")],
)
def test_default_upgrade_removes_previous_release_skills(
    project_home, encoding, profile
):
    project, _ = project_home
    skills = _seed_legacy_skills(project, "cursor", True)
    for name in ("core", "knowledge"):
        text = f"---\nname: datachain-{name}\n---\nProfile: C:\\Users\\{profile}\n"
        (skills / name / "SKILL.md").write_bytes(text.encode(encoding))

    assert install_skills(None, "cursor", True) == 0
    assert {p.name for p in skills.iterdir()} == {"datachain"}
    assert {p.name for p in (project / ".cursor" / "rules").iterdir()} == {
        "datachain-datachain.mdc"
    }


def test_uninstall_reports_only_requested_missing_skills(project_home, capsys):
    assert uninstall_skills(None, "cursor", True) == 0
    assert capsys.readouterr().out == "No DataChain skills found.\n"
    assert install_skills(None, "cursor", True) == 0
    capsys.readouterr()
    assert uninstall_skills(None, "cursor", True) == 0
    assert "Not found" not in capsys.readouterr().out
    assert uninstall_skills("core", "cursor", True) == 0
    assert capsys.readouterr().out == "Not found (already uninstalled): core\n"


@pytest.mark.parametrize("upgrade", [False, True])
@pytest.mark.parametrize("fail_file", ["SDK.md", "SKILL.md"])
def test_interrupted_write_preserves_retryable_state(skill_env, upgrade, fail_file):
    project, _, fake_skills_src = skill_env
    dest = project / ".claude" / "skills" / "datachain"
    original = Path.write_text

    def interrupted(path, *args, **kwargs):
        if path.name == fail_file:
            original(path, "partial", encoding="utf-8")
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    if upgrade:
        assert install_skills(None, "claude", True) == 0
        before = (dest / fail_file).read_text(encoding="utf-8")
        if fail_file == "SDK.md":
            (fake_skills_src / "datachain" / "SDK.md").write_text("new reference")
        else:
            (fake_skills_src / "datachain" / "SKILL.md").write_text(
                "---\nname: datachain\ndescription: updated\n---\n# updated\n"
            )

    with (
        patch.object(Path, "write_text", interrupted),
        pytest.raises(OSError, match="disk full"),
    ):
        install_skills(None, "claude", True)

    if upgrade:
        assert skill._installed_by_datachain(dest, "datachain")
        assert (dest / fail_file).read_text(encoding="utf-8") == before
    else:
        assert not dest.exists()

    assert install_skills(None, "claude", True) == 0
    if upgrade and fail_file == "SDK.md":
        assert (dest / "SDK.md").read_text(encoding="utf-8") == "new reference"
    assert uninstall_skills(None, "claude", True) == 0


@pytest.mark.parametrize("action", ["install", "uninstall"])
def test_marker_only_install_can_be_retried_or_removed(skill_env, action):
    project, _, _ = skill_env
    dest = project / ".claude" / "skills" / "datachain"
    dest.mkdir(parents=True)
    (dest / _INSTALL_MARKER).write_text("datachain")

    if action == "install":
        assert install_skills(None, "claude", True) == 0
        assert (dest / "SKILL.md").is_file()
        assert (dest / "SDK.md").is_file()
    else:
        assert uninstall_skills(None, "claude", True) == 0
        assert not dest.exists()


@pytest.mark.parametrize("local", [False, True])
def test_install_resolves_skill_dir_in_sdk_skill_and_references(skill_env, local):
    project, fake_home, fake_skills_src = skill_env
    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    placeholder = "{skill_dir}"
    (fake_skills_src / "datachain" / "SDK.md").write_text(
        f"# DataChain SDK Rules\nSee `{placeholder}/references/topic.md`.\n"
    )
    (fake_skills_src / "datachain" / "SKILL.md").write_text(
        "---\nname: datachain\ndescription: Test skill\n---\n"
        f"Read `{placeholder}/SDK.md` and `{placeholder}/references/topic.md`.\n"
    )
    (refs / "topic.md").write_text(f"Back to `{placeholder}/SDK.md`.\n")

    assert install_skills(skills=None, target="claude", local=local) == 0

    base = project if local else fake_home
    dest = base / ".claude" / "skills" / "datachain"
    expected_dir = ".claude/skills/datachain" if local else dest.as_posix()
    for file_path in (dest / "SDK.md", dest / "SKILL.md", dest / "references/topic.md"):
        text = file_path.read_text(encoding="utf-8")
        assert "{skill_dir}" not in text
        assert expected_dir in text


@pytest.mark.parametrize("with_user_files", [False, True])
def test_install_prunes_owned_stale_refs_and_empty_dir(skill_env, with_user_files):
    project, _, fake_skills_src = skill_env
    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    (refs / "old.md").write_text("# Old\n")
    (refs / "keep.md").write_text("# Keep\n")

    assert install_skills(None, "claude", True) == 0
    dest = project / ".claude" / "skills" / "datachain"
    dest_refs = dest / "references"
    if with_user_files:
        (dest_refs / "local.md").write_text("# User local guide\n")
        (dest_refs / "my_notes.txt").write_text("user note")

    # Retire one bundled reference: stale owned ref is pruned; user files remain.
    (refs / "old.md").unlink()
    assert install_skills(None, "claude", True) == 0
    assert not (dest_refs / "old.md").exists()
    assert (dest_refs / "keep.md").is_file()

    # Retire all remaining bundled references: empty references/ is removed only
    # when no user files remain.
    (refs / "keep.md").unlink()
    assert install_skills(None, "claude", True) == 0
    assert not (dest_refs / "keep.md").exists()
    assert (dest / _INSTALL_MARKER).read_text(encoding="utf-8") == "datachain"
    if with_user_files:
        assert dest_refs.is_dir()
        assert (dest_refs / "local.md").read_text() == "# User local guide\n"
        assert (dest_refs / "my_notes.txt").read_text() == "user note"
    else:
        assert not dest_refs.exists()


def test_install_case_differing_ref_does_not_self_delete(skill_env):
    """Renaming `EVALS.md` -> `evals.md` must never unlink the new file on APFS/NTFS."""
    project, _, fake_skills_src = skill_env
    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    (refs / "EVALS.md").write_text("# Old Evals\n")

    assert install_skills(None, "claude", True) == 0
    dest_refs = project / ".claude" / "skills" / "datachain" / "references"
    assert (dest_refs / "EVALS.md").read_text() == "# Old Evals\n"

    (refs / "EVALS.md").unlink()
    (refs / "evals.md").write_text("# New Evals\n")
    assert install_skills(None, "claude", True) == 0
    assert (dest_refs / "evals.md").read_text() == "# New Evals\n"

    # Also verify the samefile guard directly on case-sensitive filesystems.
    existing = dest_refs / "evals.md"
    with patch.object(Path, "samefile", return_value=True):
        skill._prune_references(
            dest_refs.parent, {"EVALS.md"}, {"evals.md"}, [existing]
        )
    assert existing.read_text() == "# New Evals\n"


def test_install_allows_symlinked_commands_dir_and_rejects_symlinked_dest(
    tmp_path, skill_env
):
    """Symlinked companion dir (e.g. Stow/chezmoi) works; symlinked dest is refused."""
    project, _, _ = skill_env
    outside = tmp_path / "outside"
    outside.mkdir()

    dest = project / ".cursor" / "skills" / "datachain"
    dest.parent.mkdir(parents=True)
    dest.symlink_to(outside)
    assert install_skills(None, "cursor", True) == 1
    dest.unlink()

    stowed_rules = tmp_path / "dotfiles_rules"
    stowed_rules.mkdir()
    commands_dir = project / ".cursor" / "rules"
    commands_dir.symlink_to(stowed_rules)

    assert install_skills(None, "cursor", True) == 0
    assert (stowed_rules / "datachain-datachain.mdc").is_file()


@pytest.mark.parametrize(
    "case,match",
    [
        ("symlink_ref", "symlinked reference target"),
        ("symlink_refs_dir", "symlinked destination references"),
        ("file_refs_dir", "Expected directory at destination references"),
        ("file_commands_dir", "Expected directory at companion directory"),
        ("broken_symlink_commands_dir", "Expected directory at companion directory"),
        ("symlink_companion", "symlinked companion file"),
        ("dir_companion", "Expected file at companion file"),
    ],
)
def test_install_preflight_rejects_invalid_targets_without_mutating_dest(
    tmp_path, skill_env, case, match
):
    project, _, fake_skills_src = skill_env
    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    (refs / "a_first.md").write_text("# First v1\n")
    (refs / "z_second.md").write_text("# Second v1\n")

    assert install_skills(None, "cursor", True) == 0

    dest = project / ".cursor" / "skills" / "datachain"
    commands_dir = project / ".cursor" / "rules"
    companion = commands_dir / "datachain-datachain.mdc"
    before = {
        name: (dest / name).read_text(encoding="utf-8")
        for name in ("SKILL.md", "SDK.md", _INSTALL_MARKER, "references/a_first.md")
    }

    # Stage an upgrade in source.
    (fake_skills_src / "datachain" / "SDK.md").write_text("# SDK v2\n")
    (fake_skills_src / "datachain" / "SKILL.md").write_text(
        "---\nname: datachain\ndescription: v2\n---\n# v2\n"
    )
    (refs / "a_first.md").write_text("# First v2\n")

    outside = tmp_path / "outside"
    outside.mkdir()
    if case == "symlink_ref":
        (dest / "references" / "z_second.md").unlink()
        (dest / "references" / "z_second.md").symlink_to(outside / "leak.md")
    elif case == "symlink_refs_dir":
        shutil.rmtree(dest / "references")
        (dest / "references").symlink_to(outside)
    elif case == "file_refs_dir":
        shutil.rmtree(dest / "references")
        (dest / "references").write_text("not a dir")
    elif case == "file_commands_dir":
        shutil.rmtree(commands_dir)
        commands_dir.write_text("not a dir")
    elif case == "broken_symlink_commands_dir":
        shutil.rmtree(commands_dir)
        commands_dir.symlink_to(tmp_path / "missing_dir")
    elif case == "symlink_companion":
        companion.unlink()
        companion.symlink_to(outside / "target.mdc")
    elif case == "dir_companion":
        companion.unlink()
        companion.mkdir()

    with pytest.raises(ValueError, match=match):
        install_skills(None, "cursor", True)

    for name, expected_text in before.items():
        if name.startswith("references/") and case in (
            "symlink_refs_dir",
            "file_refs_dir",
        ):
            continue
        assert (dest / name).read_text(encoding="utf-8") == expected_text


def test_upgrade_from_0634_in_place_and_followup_retirement(
    tmp_path, project_home, monkeypatch
):
    """Upgrade from 0.63.4 layout (1-line marker, no references/, alwaysApply: true)."""
    project, _ = project_home
    dest = project / ".cursor" / "skills" / "datachain"
    dest.mkdir(parents=True)
    (dest / "SKILL.md").write_text(
        "---\nname: datachain\ndescription: Old 0.63.4 skill\n---\n# Old\n"
    )
    (dest / "SDK.md").write_text("# Old 0.63.4 SDK\n")
    (dest / _INSTALL_MARKER).write_text("datachain")

    companion = project / ".cursor" / "rules" / "datachain-datachain.mdc"
    companion.parent.mkdir(parents=True)
    companion.write_text(
        "---\ndescription: Old\nglobs: null\nalwaysApply: true\n---\n# Old\n"
    )

    assert install_skills(None, "cursor", True) == 0
    assert (dest / "references" / "evals.md").is_file()
    assert (dest / "references" / "robotics.md").is_file()
    assert (dest / _INSTALL_MARKER).read_text(encoding="utf-8").splitlines() == [
        "datachain",
        "evals.md",
        "robotics.md",
    ]

    raw_header = companion.read_text(encoding="utf-8").split("---", 2)[1]
    assert "globs:" not in raw_header
    header = yaml.safe_load(raw_header)
    assert header["alwaysApply"] is False
    assert "description" in header

    # Follow-up upgrade retiring robotics.md prunes it cleanly.
    next_src = tmp_path / "next_skills_src"
    shutil.copytree(_skills_src() / "datachain", next_src / "datachain")
    (next_src / "datachain" / "references" / "robotics.md").unlink()
    monkeypatch.setattr(skill, "_skills_src", lambda: next_src)

    assert install_skills(None, "cursor", True) == 0
    assert (dest / "references" / "evals.md").is_file()
    assert not (dest / "references" / "robotics.md").exists()
    assert (dest / _INSTALL_MARKER).read_text(encoding="utf-8").splitlines() == [
        "datachain",
        "evals.md",
    ]


def test_prune_references_failure_retried_on_next_install(skill_env):
    project, _, fake_skills_src = skill_env
    refs = fake_skills_src / "datachain" / "references"
    refs.mkdir()
    (refs / "old.md").write_text("# Old\n")
    (refs / "keep.md").write_text("# Keep\n")

    assert install_skills(None, "claude", True) == 0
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
        install_skills(None, "claude", True)

    # Previous marker still tracks old.md because _prune_references failed first.
    assert (dest_refs / "old.md").is_file()
    assert (dest_refs / "new.md").is_file()
    assert (dest / _INSTALL_MARKER).read_text(encoding="utf-8").splitlines() == [
        "datachain",
        "keep.md",
        "old.md",
    ]

    # Subsequent retry prunes old.md and updates the marker to the new set.
    assert install_skills(None, "claude", True) == 0
    assert not (dest_refs / "old.md").exists()
    assert (dest_refs / "keep.md").is_file()
    assert (dest_refs / "new.md").is_file()
    assert (dest / _INSTALL_MARKER).read_text(encoding="utf-8").splitlines() == [
        "datachain",
        "keep.md",
        "new.md",
    ]


def test_resolve_placeholders_windows_path_with_spaces():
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

    outside = tmp_path / "outside-marker"
    outside.write_text("datachain\nevals.md\n", encoding="utf-8")
    marker.unlink()
    marker.symlink_to(outside)
    assert _read_install_marker(dest) is None
