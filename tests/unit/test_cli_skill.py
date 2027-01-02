"""Tests for the `datachain skill` CLI command."""

import re
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from datachain.cli.commands import skill
from datachain.cli.commands.skill import (
    _INSTALL_MARKER,
    LEGACY_COMPANION_PATHS,
    LEGACY_SKILL_ROOTS,
    RETIRED_SKILLS,
    SKILLS,
    TARGET_LAYOUT,
    _read_install_marker,
    _skills_src,
    install_skills,
    list_skills,
    uninstall_skills,
)
from datachain.cli.parser import get_parser

ALL_TARGETS = ("agents", "claude", "codex", "cursor", "copilot", "pi", "rovo")


def _make_fake_skills_src(tmp_path: Path) -> Path:
    skills_src = tmp_path / "skills_src"
    skill_source = skills_src / "datachain"
    skill_source.mkdir(parents=True)
    (skill_source / "SKILL.md").write_text(
        "---\nname: datachain\ndescription: Test skill datachain\n"
        "---\n# datachain\nRead [SDK.md](SDK.md).\n",
        encoding="utf-8",
    )
    (skill_source / "SDK.md").write_text("# DataChain SDK Rules\n", encoding="utf-8")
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


@pytest.mark.parametrize("target", ALL_TARGETS)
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
    for target in ALL_TARGETS:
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
    skill_dir = fake_home / TARGET_LAYOUT[target][False] / "jobs"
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
    skill_dir = fake_home / TARGET_LAYOUT["cursor"][False] / "jobs"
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


@pytest.mark.parametrize(
    "target,local,skills_path",
    [
        ("agents", False, ".agents/skills"),
        ("agents", True, ".agents/skills"),
        ("claude", False, ".claude/skills"),
        ("claude", True, ".claude/skills"),
        ("codex", False, ".agents/skills"),
        ("codex", True, ".agents/skills"),
        ("cursor", False, ".cursor/skills"),
        ("cursor", True, ".cursor/skills"),
        ("copilot", False, ".copilot/skills"),
        ("copilot", True, ".github/skills"),
        ("pi", False, ".pi/agent/skills"),
        ("pi", True, ".pi/skills"),
        ("rovo", False, ".rovo/skills"),
        ("rovo", True, ".agents/skills"),
    ],
)
def test_default_package_round_trip_and_reference_reachability(
    tmp_path, project_home, target, local, skills_path
):
    project, fake_home = project_home
    base = project if local else fake_home
    skills_dir = base / skills_path
    dest = skills_dir / "datachain"
    src = _skills_src() / "datachain"
    expected = {
        (dest / name).relative_to(tmp_path).as_posix()
        for name in ("SKILL.md", "SDK.md", ".datachain-installed")
    }
    references_src = src / "references"
    ref_files = [p for p in sorted(references_src.glob("*.md")) if p.is_file()]
    expected.update(
        (dest / "references" / path.name).relative_to(tmp_path).as_posix()
        for path in ref_files
    )

    def installed():
        return {
            p.relative_to(tmp_path).as_posix()
            for p in tmp_path.rglob("*")
            if p.is_file()
        }

    assert install_skills(skills=None, target=target, local=local) == 0
    # No companion rule/command/prompt files are generated.
    assert installed() == expected
    assert {p.name for p in skills_dir.iterdir()} == {"datachain"}

    # Installed docs are byte-identical to source and have valid relative links.
    installed_docs = [
        (src / "SKILL.md", dest / "SKILL.md"),
        (src / "SDK.md", dest / "SDK.md"),
        *((p, dest / "references" / p.name) for p in ref_files),
    ]
    resolved_dest = dest.resolve()
    for src_file, dst_file in installed_docs:
        assert dst_file.read_bytes() == src_file.read_bytes()
        text = dst_file.read_text(encoding="utf-8")
        assert "{skill_dir}" not in text
        prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for raw_target in re.findall(r"\[[^\]]+\]\(([^)\s]+)\)", prose):
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_path = (dst_file.parent / raw_target.split("#", 1)[0]).resolve()
            assert target_path.is_file()
            target_path.relative_to(resolved_dest)

    assert not (dest / "reference.md").exists()

    assert uninstall_skills(skills=None, target=target, local=local) == 0
    assert installed() == set()
    assert not dest.exists()


def _seed_legacy_skills(base: Path, target: str, local: bool, marked: bool = False):
    legacy_root = LEGACY_SKILL_ROOTS.get((target, local))
    skills_path = legacy_root or TARGET_LAYOUT[target][local]
    skills = base / skills_path
    companion = LEGACY_COMPANION_PATHS.get((target, local))
    for name in RETIRED_SKILLS:
        dest = skills / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "SKILL.md").write_text(f"---\nname: datachain-{name}\n---\n")
        if marked:
            (dest / ".datachain-installed").write_text(name)
        if companion is not None:
            commands_path, suffix = companion
            command = base / commands_path / f"datachain-{name}{suffix}"
            command.parent.mkdir(parents=True, exist_ok=True)
            command.write_text(f"# datachain-{name}\n")
    return skills


@pytest.mark.parametrize("target", ALL_TARGETS)
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("marked", [False, True])
def test_upgrade_removes_legacy_skills_and_preserves_data(
    project_home, target, local, marked
):
    project, fake_home = project_home
    base = project if local else fake_home
    legacy_skills = _seed_legacy_skills(base, target, local, marked)
    untouched = [
        project / ".datachain" / "db",
        project / "dc-knowledge" / "index.md",
        project / ".other-agent" / "skills" / "knowledge" / "SKILL.md",
    ]
    for path in untouched:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"user data")

    assert install_skills(None, target, local) == 0
    new_skills = base / TARGET_LAYOUT[target][local]
    assert {p.name for p in new_skills.iterdir()} == {"datachain"}
    if legacy_skills != new_skills:
        assert not any(legacy_skills.iterdir())
    companion = LEGACY_COMPANION_PATHS.get((target, local))
    if companion is not None:
        commands_path, _ = companion
        assert not any((base / commands_path).iterdir())
    assert all(path.read_bytes() == b"user data" for path in untouched)


@pytest.mark.parametrize("failure", ["missing_source", "missing_skill", "write_error"])
def test_failed_default_upgrade_keeps_legacy_skills(skill_env, failure):
    project, _, fake_skills_src = skill_env
    _seed_legacy_skills(project, "cursor", True, marked=True)
    legacy_mdc = project / ".cursor" / "rules" / "datachain-datachain.mdc"
    legacy_mdc.write_text(
        "---\ndescription: Old DataChain\nalwaysApply: true\n---\n# DataChain\n"
    )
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
    assert not any((project / ".cursor" / "rules").iterdir())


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


def test_install_rejects_symlinked_dest(tmp_path, skill_env):
    project, _, _ = skill_env
    outside = tmp_path / "outside"
    outside.mkdir()

    dest = project / ".cursor" / "skills" / "datachain"
    dest.parent.mkdir(parents=True)
    dest.symlink_to(outside)
    assert install_skills(None, "cursor", True) == 1
    assert dest.is_symlink()


@pytest.mark.parametrize(
    "case,match",
    [
        ("symlink_ref", "symlinked reference target"),
        ("symlink_refs_dir", "symlinked destination references"),
        ("file_refs_dir", "Expected directory at destination references"),
        ("symlink_skill_md", "symlinked SKILL.md"),
        ("symlink_sdk_md", "symlinked SDK.md"),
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
    elif case == "symlink_skill_md":
        (dest / "SKILL.md").unlink()
        (dest / "SKILL.md").symlink_to(outside / "skill.md")
    elif case == "symlink_sdk_md":
        (dest / "SDK.md").unlink()
        (dest / "SDK.md").symlink_to(outside / "sdk.md")

    with pytest.raises(ValueError, match=match):
        install_skills(None, "cursor", True)

    for name, expected_text in before.items():
        if name.startswith("references/") and case in (
            "symlink_refs_dir",
            "file_refs_dir",
        ):
            continue
        if (case == "symlink_skill_md" and name == "SKILL.md") or (
            case == "symlink_sdk_md" and name == "SDK.md"
        ):
            continue
        assert (dest / name).read_text(encoding="utf-8") == expected_text


def _seed_0634_skill_dir(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "SKILL.md").write_text(
        "---\nname: datachain\ndescription: Old 0.63.4 skill\n---\n# DataChain\n",
        encoding="utf-8",
    )
    (dest / "SDK.md").write_text("# Old 0.63.4 SDK\n", encoding="utf-8")
    (dest / _INSTALL_MARKER).write_text("datachain", encoding="utf-8")


def test_upgrade_from_0634_in_place_and_followup_retirement(
    tmp_path, project_home, monkeypatch
):
    """Upgrade from 0.63.4 removes legacy .mdc, adds references/, and tracks refs."""
    project, _ = project_home
    dest = project / ".cursor" / "skills" / "datachain"
    _seed_0634_skill_dir(dest)

    companion = project / ".cursor" / "rules" / "datachain-datachain.mdc"
    companion.parent.mkdir(parents=True)
    companion.write_text(
        "---\ndescription: Old DataChain skill\nglobs: null\nalwaysApply: true\n"
        "---\n# DataChain\nRead `.cursor/skills/datachain/SDK.md`.\n"
    )

    assert install_skills(None, "cursor", True) == 0
    assert (dest / "references" / "evals.md").is_file()
    assert (dest / "references" / "robotics.md").is_file()
    assert (dest / _INSTALL_MARKER).read_text(encoding="utf-8").splitlines() == [
        "datachain",
        "evals.md",
        "robotics.md",
    ]
    assert not companion.exists()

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


@pytest.mark.parametrize(
    "target,local,legacy_root,legacy_companion,companion_content",
    [
        (
            "codex",
            False,
            ".codex/skills",
            None,
            None,
        ),
        (
            "codex",
            True,
            ".codex/skills",
            None,
            None,
        ),
        (
            "copilot",
            True,
            ".datachain/skills",
            ".github/instructions/datachain-datachain.instructions.md",
            "---\napplyTo: '**/*.py'\n---\n\n# DataChain\n",
        ),
        (
            "copilot",
            False,
            None,
            ".copilot/instructions/datachain-datachain.instructions.md",
            "---\napplyTo: '**/*.py'\n---\n\n# DataChain\n",
        ),
        (
            "claude",
            True,
            None,
            ".claude/commands/datachain-datachain.md",
            "---\nname: datachain\ndescription: DataChain\n---\n# DataChain\n",
        ),
        (
            "pi",
            False,
            None,
            ".pi/agent/prompts/datachain-datachain.md",
            "---\nname: datachain\ndescription: DataChain\n---\n# DataChain\n",
        ),
        (
            "pi",
            True,
            None,
            ".pi/prompts/datachain-datachain.md",
            "---\nname: datachain\ndescription: DataChain\n---\n# DataChain\n",
        ),
    ],
)
def test_upgrade_from_0634_migrates_legacy_roots_and_companions(
    project_home, target, local, legacy_root, legacy_companion, companion_content
):
    project, fake_home = project_home
    base = project if local else fake_home
    if legacy_root:
        _seed_0634_skill_dir(base / legacy_root / "datachain")
    if legacy_companion:
        comp = base / legacy_companion
        comp.parent.mkdir(parents=True, exist_ok=True)
        comp.write_text(companion_content, encoding="utf-8")

    # Preserve project .datachain/db even when migrating .datachain/skills.
    db_file = project / ".datachain" / "db"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    db_file.write_bytes(b"sqlite")

    assert install_skills(None, target, local) == 0

    new_dest = base / TARGET_LAYOUT[target][local] / "datachain"
    assert (new_dest / "SKILL.md").is_file()
    assert (new_dest / "SDK.md").is_file()
    assert (new_dest / "references" / "evals.md").is_file()
    if legacy_root:
        assert not (base / legacy_root / "datachain").exists()
    if legacy_companion:
        assert not (base / legacy_companion).exists()
    assert db_file.read_bytes() == b"sqlite"


@pytest.mark.parametrize(
    "target,local,companion_rel",
    [
        ("cursor", True, ".cursor/rules/datachain-datachain.mdc"),
        ("copilot", True, ".github/instructions/datachain-datachain.instructions.md"),
        ("claude", True, ".claude/commands/datachain-datachain.md"),
    ],
)
@pytest.mark.parametrize(
    "kind", ["custom_text", "custom_rule", "symlink_to_datachain", "directory"]
)
def test_upgrade_and_uninstall_preserve_non_datachain_or_symlinked_companions(
    tmp_path, project_home, target, local, companion_rel, kind
):
    project, _ = project_home
    companion = project / companion_rel
    companion.parent.mkdir(parents=True, exist_ok=True)

    outside = tmp_path / "outside.md"
    outside.write_text(
        "---\nname: datachain\ndescription: DataChain\n---\n# DataChain\n",
        encoding="utf-8",
    )

    if kind == "custom_text":
        companion.write_text("My personal project notes.\n", encoding="utf-8")
    elif kind == "custom_rule":
        companion.write_text(
            "---\ndescription: Format with ruff\nalwaysApply: false\n---\nUse ruff.\n",
            encoding="utf-8",
        )
    elif kind == "symlink_to_datachain":
        companion.symlink_to(outside)
    elif kind == "directory":
        companion.mkdir()
        (companion / "keep.txt").write_text("keep", encoding="utf-8")

    assert install_skills(None, target, local) == 0
    assert companion.exists() or companion.is_symlink()
    assert uninstall_skills(None, target, local) == 0
    if kind == "symlink_to_datachain":
        assert companion.is_symlink()
        assert outside.is_file()
    elif kind == "directory":
        assert (companion / "keep.txt").read_text(encoding="utf-8") == "keep"
    else:
        assert companion.is_file()


@pytest.mark.parametrize(
    "target,local,legacy_root",
    [
        ("codex", False, ".codex/skills"),
        ("codex", True, ".codex/skills"),
        ("copilot", True, ".datachain/skills"),
    ],
)
@pytest.mark.parametrize("kind", ["foreign", "symlink"])
def test_upgrade_and_uninstall_preserve_foreign_or_symlinked_legacy_skill_dir(
    tmp_path, project_home, target, local, legacy_root, kind
):
    project, fake_home = project_home
    base = project if local else fake_home
    legacy_dest = base / legacy_root / "datachain"
    legacy_dest.parent.mkdir(parents=True, exist_ok=True)

    outside = tmp_path / "outside_skill"
    _seed_0634_skill_dir(outside)

    if kind == "foreign":
        legacy_dest.mkdir()
        (legacy_dest / "SKILL.md").write_text(
            "---\nname: datachain\n---\nUser custom skill without marker\n",
            encoding="utf-8",
        )
    else:
        legacy_dest.symlink_to(outside)

    assert install_skills(None, target, local) == 0
    assert legacy_dest.exists() or legacy_dest.is_symlink()
    assert uninstall_skills(None, target, local) == 0
    if kind == "symlink":
        assert legacy_dest.is_symlink()
        assert (outside / "SKILL.md").is_file()
    else:
        assert (legacy_dest / "SKILL.md").is_file()


def test_codex_upgrade_when_legacy_root_symlinks_to_agents_dir(project_home):
    """If `.codex/skills` symlinks to `.agents/skills`, upgrade must not self-delete."""
    project, _ = project_home
    agents_skills = project / ".agents" / "skills"
    agents_skills.mkdir(parents=True)
    codex_dir = project / ".codex"
    codex_dir.mkdir()
    (codex_dir / "skills").symlink_to(agents_skills)

    assert install_skills(None, "codex", True) == 0
    assert (agents_skills / "datachain" / "SKILL.md").is_file()
    assert (agents_skills / "datachain" / "SDK.md").is_file()


@pytest.mark.parametrize(
    "target,local,legacy_root,legacy_companion,companion_content",
    [
        ("codex", False, ".codex/skills", None, None),
        ("codex", True, ".codex/skills", None, None),
        (
            "copilot",
            True,
            ".datachain/skills",
            ".github/instructions/datachain-datachain.instructions.md",
            "---\napplyTo: '**/*.py'\n---\n\n# DataChain\n",
        ),
        (
            "cursor",
            True,
            None,
            ".cursor/rules/datachain-datachain.mdc",
            "---\ndescription: DataChain\nalwaysApply: false\n---\n# DataChain\n",
        ),
        (
            "claude",
            True,
            None,
            ".claude/commands/datachain-datachain.md",
            "---\nname: datachain\ndescription: DataChain\n---\n# DataChain\n",
        ),
    ],
)
def test_uninstall_cleans_up_legacy_roots_and_companions(
    project_home, target, local, legacy_root, legacy_companion, companion_content
):
    project, fake_home = project_home
    base = project if local else fake_home
    if legacy_root:
        _seed_0634_skill_dir(base / legacy_root / "datachain")
    if legacy_companion:
        comp = base / legacy_companion
        comp.parent.mkdir(parents=True, exist_ok=True)
        comp.write_text(companion_content, encoding="utf-8")

    assert uninstall_skills(None, target, local) == 0
    if legacy_root:
        assert not (base / legacy_root / "datachain").exists()
    if legacy_companion:
        assert not (base / legacy_companion).exists()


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
