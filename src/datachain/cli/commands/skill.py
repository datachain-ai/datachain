import re
import shutil
import sys
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

SKILLS = ("datachain",)
_INSTALL_MARKER = ".datachain-installed"
_REF_DIR = "references"
# Retired instructions must be removed so agents do not keep following them.
RETIRED_SKILLS = ("jobs", "core", "knowledge")
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)


TARGET_LAYOUT: dict[str, dict[bool, tuple[str, str | None, str]]] = {
    "claude": {
        False: (".claude/skills", None, ".md"),
        True: (".claude/skills", ".claude/commands", ".md"),
    },
    "cursor": dict.fromkeys((False, True), (".cursor/skills", ".cursor/rules", ".mdc")),
    "codex": dict.fromkeys((False, True), (".codex/skills", None, "")),
    "pi": {
        False: (".pi/agent/skills", ".pi/agent/prompts", ".md"),
        True: (".pi/skills", ".pi/prompts", ".md"),
    },
    "copilot": {
        False: (".copilot/skills", ".copilot/instructions", ".instructions.md"),
        True: (".datachain/skills", ".github/instructions", ".instructions.md"),
    },
}


def _layout(target: str, local: bool) -> tuple[Path, Path | None, str]:
    skills_dir, commands_dir, command_ext = TARGET_LAYOUT[target][local]
    base = Path() if local else Path.home()
    return base / skills_dir, base / commands_dir if commands_dir else None, command_ext


def _skills_src() -> Path:
    """Return the path to the bundled skills source directory."""
    return Path(str(files("datachain.skill")))


def _split_frontmatter(text: str) -> tuple[str, str]:
    """Return `(frontmatter, body)`; frontmatter is empty if not leading `---`."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return "", text
    return match.group(1), text[match.end() :]


def _frontmatter(text: str) -> str:
    """The leading `---` block, empty if the document does not open with one.

    Only the block counts: a `name:` further down is prose, and a skill that
    documents ours would otherwise declare itself to be ours.
    """
    return _split_frontmatter(text)[0]


def _transform_cursor_mdc(skill_text: str) -> str:
    """Build a Cursor .mdc rule inlining the SKILL.md body with alwaysApply: false."""
    raw_fm, body = _split_frontmatter(skill_text)
    parsed = yaml.safe_load(raw_fm) if raw_fm else {}
    description = (
        str(parsed.get("description") or "") if isinstance(parsed, dict) else ""
    )
    header = yaml.safe_dump(
        {"description": description, "alwaysApply": False},
        sort_keys=False,
        allow_unicode=True,
        width=1000,
    )
    body = body.lstrip("\r\n")
    return f"---\n{header}---\n\n{body}" if body else f"---\n{header}---\n"


def _transform_copilot_instructions(skill_text: str) -> str:
    """Build a GitHub Copilot .instructions.md rule inlining the SKILL.md body."""
    _, body = _split_frontmatter(skill_text)
    body = body.lstrip("\r\n")
    header = "---\napplyTo: '**/*.py'\n---\n"
    return f"{header}\n{body}" if body else header


def _frontmatter_name(name: str) -> str:
    return name if name == "datachain" else f"datachain-{name}"


def _read_install_marker(skill_dest: Path) -> tuple[str, set[str]] | None:
    """Return `(skill_name, owned_reference_names)` from `_INSTALL_MARKER`."""
    marker = skill_dest / _INSTALL_MARKER
    if marker.is_symlink():
        return None
    try:
        lines = marker.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return None
    if not lines:
        return None
    owned = {
        name
        for line in lines[1:]
        if (name := line.strip())
        and "/" not in name
        and "\\" not in name
        and Path(name).name == name
        and name.lower().endswith(".md")
    }
    return lines[0], owned


def _format_install_marker(skill_name: str, owned_refs: set[str]) -> str:
    if not owned_refs:
        return skill_name
    return "\n".join([skill_name, *sorted(owned_refs)]) + "\n"


def _installed_by_datachain(skill_dest: Path, name: str) -> bool:
    """Whether this directory holds the skill datachain installed under that name.

    `skills/<name>` is a shared namespace - anything may keep a `jobs` skill there -
    so ownership uses frontmatter and the generic default also needs our marker.
    Installing resolves placeholders and preserves the frontmatter name.
    """
    if skill_dest.is_symlink():
        return False
    try:
        text = (skill_dest / "SKILL.md").read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        text = None
    except OSError:
        return False
    if text is not None:
        frontmatter = _frontmatter(text)
        if not re.search(
            rf"^name:\s*{re.escape(_frontmatter_name(name))}\s*$",
            frontmatter,
            re.MULTILINE,
        ):
            return False
        if name != "datachain":
            return True
    marker = _read_install_marker(skill_dest)
    return marker is not None and marker[0] == name


def _remove_skill(
    skills_dir: Path, commands_dir: Path | None, command_ext: str | None, name: str
) -> bool:
    """Delete a skill's directory and command file. True if anything was removed.

    An unrelated skill keeps both its directory and companion instructions.
    """
    found = False
    skill_dest = skills_dir / name
    if skill_dest.exists() or skill_dest.is_symlink():
        if not _installed_by_datachain(skill_dest, name):
            return False
        shutil.rmtree(skill_dest)
        found = True
    if commands_dir and command_ext:
        cmd_dest = commands_dir / f"datachain-{name}{command_ext}"
        if cmd_dest.exists():
            cmd_dest.unlink()
            found = True
    return found


def _sweep_retired(
    skills_dir: Path,
    commands_dir: Path | None,
    command_ext: str | None,
    names: tuple[str, ...],
) -> None:
    """Remove old installed skills and their companion instructions."""
    removed = [
        name
        for name in names
        if _remove_skill(skills_dir, commands_dir, command_ext, name)
    ]
    if removed:
        print(f"Removed old skills: {', '.join(removed)}")


def _write_text_atomic(path: Path, content: str) -> None:
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)


def _read_references(ref_src: Path) -> list[tuple[str, str]]:
    if not ref_src.exists():
        return []
    if not ref_src.is_dir():
        raise ValueError(f"Expected references directory: {ref_src}")
    return [
        (entry.name, entry.read_text(encoding="utf-8"))
        for entry in sorted(ref_src.iterdir(), key=lambda p: p.name)
        if entry.is_file() and entry.suffix.lower() == ".md"
    ]


def _validate_target_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked {label}: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"Expected file at {label}: {path}")


def _validate_install_targets(
    dest: Path,
    entries: list[tuple[str, str]],
    *,
    skill_name: str,
    commands_dir: Path | None = None,
    command_ext: str = "",
) -> None:
    if dest.is_symlink():
        raise ValueError(f"Refusing symlinked destination: {dest}")
    if dest.exists() and not dest.is_dir():
        raise ValueError(f"Expected directory at destination: {dest}")

    for name in ("SKILL.md", "SDK.md", _INSTALL_MARKER):
        _validate_target_file(dest / name, name)

    dest_refs = dest / _REF_DIR
    if dest_refs.is_symlink():
        raise ValueError(f"Refusing symlinked destination references: {dest_refs}")
    if dest_refs.exists() and not dest_refs.is_dir():
        raise ValueError(f"Expected directory at destination references: {dest_refs}")

    for name, _ in entries:
        _validate_target_file(dest_refs / name, "reference target")

    if commands_dir is not None:
        if commands_dir.is_symlink():
            raise ValueError(f"Refusing symlinked companion directory: {commands_dir}")
        if commands_dir.exists() and not commands_dir.is_dir():
            raise ValueError(
                f"Expected directory at companion directory: {commands_dir}"
            )
        command = commands_dir / f"datachain-{skill_name}{command_ext}"
        _validate_target_file(command, "companion file")


def _write_references(entries: list[tuple[str, str]], dest: Path) -> list[Path]:
    if not entries:
        return []
    dest_refs = dest / _REF_DIR
    dest_refs.mkdir(parents=True, exist_ok=True)
    installed_targets: list[Path] = []
    for name, text in entries:
        target = dest_refs / name
        _write_text_atomic(target, _resolve_placeholders(text, dest))
        installed_targets.append(target)
    return installed_targets


def _prune_references(
    dest: Path,
    previously_owned: set[str],
    expected: set[str],
    installed_targets: list[Path],
) -> None:
    dest_refs = dest / _REF_DIR
    if not dest_refs.is_dir() or dest_refs.is_symlink():
        return
    for retired in sorted(previously_owned - expected):
        candidate = dest_refs / retired
        if (
            not candidate.exists()
            or candidate.is_symlink()
            or not candidate.is_file()
            or candidate.suffix.lower() != ".md"
        ):
            continue
        if any(candidate.samefile(target) for target in installed_targets):
            continue
        candidate.unlink()
    if not expected and not any(dest_refs.iterdir()):
        dest_refs.rmdir()


def _write_companion(
    skill_name: str,
    skill_text: str,
    dest: Path,
    commands_dir: Path,
    command_ext: str,
) -> None:
    commands_dir.mkdir(parents=True, exist_ok=True)
    if command_ext == ".mdc":
        content = _transform_cursor_mdc(skill_text)
    elif command_ext == ".instructions.md":
        content = _transform_copilot_instructions(skill_text)
    else:
        content = skill_text
    command = commands_dir / f"datachain-{skill_name}{command_ext}"
    _write_text_atomic(command, _resolve_placeholders(content, dest))


def _check_install_destinations(skills_dir: Path, names: list[str]) -> bool:
    for name in names:
        dest = skills_dir / name
        if (dest.exists() or dest.is_symlink()) and not _installed_by_datachain(
            dest, name
        ):
            print(
                f"Cannot overwrite unrelated skill: {dest}. Remove it to continue.",
                file=sys.stderr,
            )
            return False
    return True


def install_skills(skills: str | None, target: str, local: bool) -> int:
    skills_dir, commands_dir, command_ext = _layout(target, local)

    if skills:
        requested = [s.strip() for s in skills.split(",")]
        invalid = [s for s in requested if s not in SKILLS]
        if invalid:
            valid = ", ".join(SKILLS)
            raise ValueError(
                f"Unknown skill(s): {', '.join(invalid)}. Valid skills: {valid}"
            )
        skills_to_install = requested
    else:
        skills_to_install = list(SKILLS)

    if not _check_install_destinations(skills_dir, skills_to_install):
        return 1

    installed = []
    missing = []
    for skill_name in skills_to_install:
        src = _skills_src() / skill_name
        if not (src / "SKILL.md").is_file():
            print(f"Warning: skill source not found: {src}", file=sys.stderr)
            missing.append(skill_name)
            continue

        sdk_text = (src / "SDK.md").read_text(encoding="utf-8")
        skill_text = (src / "SKILL.md").read_text(encoding="utf-8")
        ref_entries = _read_references(src / _REF_DIR)
        expected_refs = {name for name, _ in ref_entries}
        dest = skills_dir / skill_name
        marker = _read_install_marker(dest)
        previously_owned = marker[1] if marker is not None else set()

        _validate_install_targets(
            dest,
            ref_entries,
            skill_name=skill_name,
            commands_dir=commands_dir,
            command_ext=command_ext,
        )

        fresh = not dest.exists()
        dest.mkdir(parents=True, exist_ok=True)
        try:
            _write_text_atomic(dest / "SDK.md", _resolve_placeholders(sdk_text, dest))
            installed_targets = _write_references(ref_entries, dest)
            _write_text_atomic(
                dest / "SKILL.md", _resolve_placeholders(skill_text, dest)
            )
            if previously_owned - expected_refs:
                _write_text_atomic(
                    dest / _INSTALL_MARKER,
                    _format_install_marker(
                        skill_name, previously_owned | expected_refs
                    ),
                )
            _prune_references(dest, previously_owned, expected_refs, installed_targets)
            _write_text_atomic(
                dest / _INSTALL_MARKER,
                _format_install_marker(skill_name, expected_refs),
            )
            if commands_dir is not None:
                _write_companion(
                    skill_name, skill_text, dest, commands_dir, command_ext
                )
        except BaseException:
            if fresh:
                shutil.rmtree(dest)
            raise

        installed.append(f"  {skill_name} -> {dest}")

    if not missing:
        _sweep_retired(skills_dir, commands_dir, command_ext, RETIRED_SKILLS)

    if installed:
        scope = "local" if local else "global"
        print(f"Installed skills ({scope}, target={target}):")
        for line in installed:
            print(line)
    else:
        print("No skills installed.")

    if missing:
        return 1
    return 0


def uninstall_skills(skills: str | None, target: str, local: bool) -> int:
    skills_dir, commands_dir, command_ext = _layout(target, local)

    if skills:
        requested = [s.strip() for s in skills.split(",")]
        invalid = [s for s in requested if s not in SKILLS + RETIRED_SKILLS]
        if invalid:
            valid = ", ".join(SKILLS + RETIRED_SKILLS)
            raise ValueError(
                f"Unknown skill(s): {', '.join(invalid)}. Valid skills: {valid}"
            )
        skills_to_uninstall = requested
    else:
        skills_to_uninstall = list(SKILLS) + list(RETIRED_SKILLS)

    removed = []
    not_found = []
    for skill_name in skills_to_uninstall:
        if _remove_skill(skills_dir, commands_dir, command_ext, skill_name):
            removed.append(f"  {skill_name}")
        elif skills:
            not_found.append(skill_name)

    if removed:
        scope = "local" if local else "global"
        print(f"Uninstalled skills ({scope}, target={target}):")
        for line in removed:
            print(line)
    if not_found:
        print(f"Not found (already uninstalled): {', '.join(not_found)}")

    if not removed and not not_found:
        print("No DataChain skills found.")

    return 0


def list_skills() -> int:
    targets = ", ".join(TARGET_LAYOUT.keys())
    header = f"{'Skill':<12}  Targets"
    print(header)
    print("-" * len(header))
    for name in SKILLS:
        print(f"{name:<12}  {targets}")
    return 0


def _resolve_placeholders(text: str, dest: Path) -> str:
    return text.replace("{skill_dir}", dest.as_posix())
