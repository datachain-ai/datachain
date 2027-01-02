import re
import shutil
import sys
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

SKILLS = ("datachain",)
_INSTALL_MARKER = ".datachain-installed"
_REF_DIR = "references"
# Retired instructions must be removed so agents do not keep following them.
RETIRED_SKILLS = ("jobs", "core", "knowledge")
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)


TARGET_LAYOUT: dict[str, dict[bool, str]] = {
    "agents": {False: ".agents/skills", True: ".agents/skills"},
    "claude": {False: ".claude/skills", True: ".claude/skills"},
    "codex": {False: ".agents/skills", True: ".agents/skills"},
    "cursor": {False: ".cursor/skills", True: ".cursor/skills"},
    "copilot": {False: ".copilot/skills", True: ".github/skills"},
    "pi": {False: ".pi/agent/skills", True: ".pi/skills"},
    "rovo": {False: ".rovo/skills", True: ".agents/skills"},
}

# Pre-migration skill roots cleaned up safely on upgrade or uninstall.
LEGACY_SKILL_ROOTS: dict[tuple[str, bool], str] = {
    ("codex", False): ".codex/skills",
    ("codex", True): ".codex/skills",
    ("copilot", True): ".datachain/skills",
}

# Pre-migration companion rule/prompt paths cleaned up safely on upgrade or uninstall.
LEGACY_COMPANION_PATHS: dict[tuple[str, bool], tuple[str, str]] = {
    ("claude", True): (".claude/commands", ".md"),
    ("cursor", False): (".cursor/rules", ".mdc"),
    ("cursor", True): (".cursor/rules", ".mdc"),
    ("copilot", False): (".copilot/instructions", ".instructions.md"),
    ("copilot", True): (".github/instructions", ".instructions.md"),
    ("pi", False): (".pi/agent/prompts", ".md"),
    ("pi", True): (".pi/prompts", ".md"),
}


def _layout(
    target: str, local: bool
) -> tuple[Path, Path | None, tuple[Path, str] | None]:
    base = Path() if local else Path.home()
    skills_dir = base / TARGET_LAYOUT[target][local]
    legacy_rel = LEGACY_SKILL_ROOTS.get((target, local))
    legacy_dir = base / legacy_rel if legacy_rel else None
    comp = LEGACY_COMPANION_PATHS.get((target, local))
    legacy_comp = (base / comp[0], comp[1]) if comp else None
    return skills_dir, legacy_dir, legacy_comp


def _skills_src() -> Path:
    """Return the path to the bundled skills source directory."""
    return Path(str(files("datachain.skill")))


def _split_frontmatter(text: str) -> tuple[str, str]:
    """Return `(frontmatter, body)`; frontmatter is empty if not leading `---`."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return "", text
    return match.group(1), text[match.end() :]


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
    Installing copies SKILL.md verbatim and writes the install marker.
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
        # Only the leading frontmatter counts; a `name:` in prose is ignored.
        frontmatter, _ = _split_frontmatter(text)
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


def _is_datachain_companion(path: Path, skill_name: str) -> bool:
    """Whether `path` is a regular file generated as a DataChain companion."""
    if path.is_symlink() or not path.is_file():
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    frontmatter, body = _split_frontmatter(text)
    if re.search(
        rf"^name:\s*{re.escape(_frontmatter_name(skill_name))}\s*$",
        frontmatter,
        re.MULTILINE,
    ):
        return True
    if "datachain" not in text.lower():
        return False
    if frontmatter and any(
        marker in frontmatter for marker in ("alwaysApply:", "applyTo:", "description:")
    ):
        return True
    return any(
        marker in body
        for marker in ("SKILL.md", "SDK.md", "DataChain", f"datachain-{skill_name}")
    )


def _remove_skill_dir(
    root: Path | None,
    name: str,
    *,
    skip_same_as: Path | None = None,
) -> str:
    """Remove a DataChain-owned skill directory; return removed/unrelated/absent."""
    if root is None:
        return "absent"
    dest = root / name
    if not (dest.exists() or dest.is_symlink()):
        return "absent"
    if (
        skip_same_as is not None
        and skip_same_as.exists()
        and dest.exists()
        and dest.samefile(skip_same_as)
    ):
        return "absent"
    if not _installed_by_datachain(dest, name):
        return "unrelated"
    shutil.rmtree(dest)
    return "removed"


def _remove_legacy_companion(
    legacy_companion: tuple[Path, str] | None, name: str
) -> bool:
    """Remove a DataChain-generated legacy companion; skip symlinks and user files."""
    if legacy_companion is None:
        return False
    commands_dir, command_ext = legacy_companion
    cmd_dest = commands_dir / f"datachain-{name}{command_ext}"
    if not _is_datachain_companion(cmd_dest, name):
        return False
    cmd_dest.unlink()
    return True


def _remove_skill(
    skills_dir: Path,
    name: str,
    *,
    legacy_skills_dir: Path | None = None,
    legacy_companion: tuple[Path, str] | None = None,
) -> bool:
    """Delete a skill's directory plus any legacy directory and companion file.

    An unrelated skill keeps both its directory and companion instructions.
    """
    statuses = (
        _remove_skill_dir(skills_dir, name),
        _remove_skill_dir(legacy_skills_dir, name),
    )
    removed = "removed" in statuses
    if "unrelated" not in statuses and _remove_legacy_companion(legacy_companion, name):
        removed = True
    return removed


def _sweep_retired(
    skills_dir: Path,
    names: tuple[str, ...],
    *,
    legacy_skills_dir: Path | None = None,
    legacy_companion: tuple[Path, str] | None = None,
) -> None:
    """Remove old installed skills and their legacy companion instructions."""
    removed = [
        name
        for name in names
        if _remove_skill(
            skills_dir,
            name,
            legacy_skills_dir=legacy_skills_dir,
            legacy_companion=legacy_companion,
        )
    ]
    if removed:
        print(f"Removed old skills: {', '.join(removed)}")


def _write_text_atomic(path: Path, content: str) -> None:
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(content, encoding="utf-8", newline="\n")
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


def _validate_path(path: Path, label: str, *, is_dir: bool) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked {label}: {path}")
    if (path.exists() or path.is_symlink()) and (
        not path.is_dir() if is_dir else not path.is_file()
    ):
        expected = "directory" if is_dir else "file"
        raise ValueError(f"Expected {expected} at {label}: {path}")


def _validate_install_targets(
    dest: Path,
    entries: list[tuple[str, str]],
) -> None:
    for name in ("SKILL.md", "SDK.md", _INSTALL_MARKER):
        _validate_path(dest / name, name, is_dir=False)

    dest_refs = dest / _REF_DIR
    _validate_path(dest_refs, "destination references", is_dir=True)
    for name, _ in entries:
        _validate_path(dest_refs / name, "reference target", is_dir=False)


def _write_references(entries: list[tuple[str, str]], dest: Path) -> list[Path]:
    if not entries:
        return []
    dest_refs = dest / _REF_DIR
    dest_refs.mkdir(parents=True, exist_ok=True)
    installed_targets: list[Path] = []
    for name, text in entries:
        target = dest_refs / name
        _write_text_atomic(target, text)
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


def _parse_skills(skills: str | None, allowed: tuple[str, ...]) -> list[str]:
    if not skills:
        return list(allowed)
    requested = [s.strip() for s in skills.split(",")]
    invalid = [s for s in requested if s not in allowed]
    if invalid:
        valid = ", ".join(allowed)
        raise ValueError(
            f"Unknown skill(s): {', '.join(invalid)}. Valid skills: {valid}"
        )
    return requested


def install_skills(skills: str | None, target: str, local: bool) -> int:
    skills_dir, legacy_skills_dir, legacy_companion = _layout(target, local)
    skills_to_install = _parse_skills(skills, SKILLS)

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

        _validate_install_targets(dest, ref_entries)

        fresh = not dest.exists()
        dest.mkdir(parents=True, exist_ok=True)
        try:
            _write_text_atomic(dest / "SDK.md", sdk_text)
            installed_targets = _write_references(ref_entries, dest)
            _write_text_atomic(dest / "SKILL.md", skill_text)
            _prune_references(dest, previously_owned, expected_refs, installed_targets)
            _write_text_atomic(
                dest / _INSTALL_MARKER,
                _format_install_marker(skill_name, expected_refs),
            )
        except BaseException:
            if fresh:
                shutil.rmtree(dest)
            raise

        _remove_skill_dir(legacy_skills_dir, skill_name, skip_same_as=dest)
        _remove_legacy_companion(legacy_companion, skill_name)
        installed.append(f"  {skill_name} -> {dest}")

    if not missing:
        _sweep_retired(
            skills_dir,
            RETIRED_SKILLS,
            legacy_skills_dir=legacy_skills_dir,
            legacy_companion=legacy_companion,
        )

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
    skills_dir, legacy_skills_dir, legacy_companion = _layout(target, local)
    skills_to_uninstall = _parse_skills(skills, SKILLS + RETIRED_SKILLS)

    removed = []
    not_found = []
    for skill_name in skills_to_uninstall:
        if _remove_skill(
            skills_dir,
            skill_name,
            legacy_skills_dir=legacy_skills_dir,
            legacy_companion=legacy_companion,
        ):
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
