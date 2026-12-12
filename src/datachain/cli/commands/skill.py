import re
import shutil
import sys
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

SKILLS = ("datachain",)
_INSTALL_MARKER = ".datachain-installed"
_REF_DIR = "references"
# Retired instructions must be removed so agents do not keep following them.
RETIRED_SKILLS = ("jobs", "core", "knowledge")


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


def _transform_cursor_mdc(skill_md_path: Path) -> str:
    """Read SKILL.md and transform its frontmatter to Cursor .mdc format."""
    text = skill_md_path.read_text(encoding="utf-8")

    # Extract description from existing frontmatter
    description = ""
    fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    if fm_match:
        for line in fm_match.group(1).splitlines():
            if line.startswith("description:"):
                description = line.split(":", 1)[1].strip()
                break
        body = text[fm_match.end() :]
    else:
        body = text

    return f"---\ndescription: {description}\nglobs:\nalwaysApply: true\n---\n{body}"


def _transform_copilot_instructions(skill_md_path: Path) -> str:
    """Transform SKILL.md into GitHub Copilot .instructions.md format.

    Strips any existing frontmatter (Claude/Cursor-specific keys like
    `triggers:`, `globs:`, `description:`) and replaces it with a Copilot
    `applyTo` glob. Copilot reads instruction files that match a glob against
    the active file path and prepends them to the prompt.
    """
    text = skill_md_path.read_text(encoding="utf-8")
    fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    body = text[fm_match.end() :] if fm_match else text
    return f"---\napplyTo: '**/*.py'\n---\n{body}"


def _frontmatter(text: str) -> str:
    """The leading `---` block, empty if the document does not open with one.

    Only the block counts: a `name:` further down is prose, and a skill that
    documents ours would otherwise declare itself to be ours.
    """
    match = re.match(r"---\r?\n(.*?)\r?\n---\s*?(\r?\n|\Z)", text, re.DOTALL)
    return match.group(1) if match else ""


def _frontmatter_name(name: str) -> str:
    return name if name == "datachain" else f"datachain-{name}"


def _installed_by_datachain(skill_dest: Path, name: str) -> bool:
    """Whether this directory holds the skill datachain installed under that name.

    `skills/<name>` is a shared namespace - anything may keep a `jobs` skill there -
    so ownership uses frontmatter and the generic default also needs our marker.
    Installing resolves placeholders and preserves the frontmatter name.
    """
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
    try:
        return (skill_dest / _INSTALL_MARKER).read_text(encoding="utf-8") == name
    except (OSError, UnicodeError):
        return False


def _remove_skill(
    skills_dir: Path, commands_dir: Path | None, command_ext: str | None, name: str
) -> bool:
    """Delete a skill's directory and command file. True if anything was removed.

    An unrelated skill keeps both its directory and companion instructions.
    """
    found = False
    skill_dest = skills_dir / name
    if skill_dest.exists():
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


def _stage_atomic(path: Path, writer: "Callable[[Path], int]") -> None:
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        writer(temporary)
        temporary.replace(path)


def _write_text_atomic(path: Path, content: str) -> None:
    _stage_atomic(path, lambda p: p.write_text(content, encoding="utf-8"))


def _write_bytes_atomic(path: Path, content: bytes) -> None:
    _stage_atomic(path, lambda p: p.write_bytes(content))


def _collect_references(ref_src: Path) -> list[tuple[Path, Path]]:
    if ref_src.is_symlink():
        raise ValueError(f"Refusing symlinked references directory: {ref_src}")
    if not ref_src.exists():
        return []
    if not ref_src.is_dir():
        raise ValueError(f"Expected references directory: {ref_src}")

    root = ref_src.resolve()
    entries: list[tuple[Path, Path]] = []

    def _walk(current: Path) -> None:
        for entry in sorted(current.iterdir(), key=lambda p: p.name):
            if entry.is_symlink():
                raise ValueError(f"Refusing symlink in skill references: {entry}")
            rel = entry.relative_to(ref_src)
            if any(part in ("", ".", "..") for part in rel.parts):
                raise ValueError(f"Unsafe reference path: {rel}")
            if not entry.resolve().is_relative_to(root):
                raise ValueError(f"Reference escapes root directory: {entry}")
            if entry.is_dir():
                _walk(entry)
            elif entry.is_file():
                entries.append((rel, entry))

    _walk(ref_src)
    return entries


def _ensure_ref_target(dest_refs: Path, dest_root: Path, rel: Path) -> Path:
    curr = dest_refs
    for part in rel.parts[:-1]:
        curr = curr / part
        if curr.is_symlink():
            raise ValueError(f"Refusing symlink in destination references: {curr}")
        curr.mkdir(exist_ok=True)
    target = dest_refs / rel
    if target.is_symlink():
        raise ValueError(f"Refusing symlink target in destination references: {target}")
    if not target.parent.resolve().is_relative_to(dest_root):
        raise ValueError(f"Destination reference escapes target directory: {target}")
    return target


def _prune_stale_references(dest_refs: Path, expected: set[Path]) -> None:
    for path in sorted(dest_refs.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_symlink() or path.is_file():
            if path.relative_to(dest_refs) not in expected:
                path.unlink()
        elif path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass


def _install_references(entries: list[tuple[Path, Path]], dest: Path) -> None:
    dest_refs = dest / _REF_DIR
    if dest_refs.is_symlink():
        raise ValueError(f"Refusing symlinked destination references: {dest_refs}")
    if not entries:
        if dest_refs.exists():
            shutil.rmtree(dest_refs)
        return
    if dest_refs.exists() and not dest_refs.is_dir():
        raise ValueError(f"Expected directory at destination references: {dest_refs}")

    dest_refs.mkdir(parents=True, exist_ok=True)
    dest_root = dest_refs.resolve()
    for rel, src_file in entries:
        target = _ensure_ref_target(dest_refs, dest_root, rel)
        if src_file.suffix.lower() == ".md":
            _write_text_atomic(
                target,
                _resolve_placeholders(src_file.read_text(encoding="utf-8"), dest),
            )
        else:
            _write_bytes_atomic(target, src_file.read_bytes())

    _prune_stale_references(dest_refs, {rel for rel, _ in entries})


def _write_companion(
    src: Path,
    dest: Path,
    commands_dir: Path,
    command_ext: str,
) -> None:
    skill_md = src / "SKILL.md"
    commands_dir.mkdir(parents=True, exist_ok=True)
    if command_ext == ".mdc":
        content = _transform_cursor_mdc(skill_md)
    elif command_ext == ".instructions.md":
        content = _transform_copilot_instructions(skill_md)
    else:
        content = skill_md.read_text(encoding="utf-8")
    command = commands_dir / f"datachain-{src.name}{command_ext}"
    _write_text_atomic(command, _resolve_placeholders(content, dest))


def _check_install_destinations(skills_dir: Path, names: list[str]) -> bool:
    for name in names:
        dest = skills_dir / name
        if dest.exists() and not _installed_by_datachain(dest, name):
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

        ref_entries = _collect_references(src / _REF_DIR)
        dest = skills_dir / skill_name
        fresh = not dest.exists()
        dest.mkdir(parents=True, exist_ok=True)
        try:
            _write_text_atomic(dest / _INSTALL_MARKER, skill_name)
            _write_text_atomic(
                dest / "SDK.md",
                (_skills_src() / "core" / "SDK.md").read_text(encoding="utf-8"),
            )
            _write_text_atomic(
                dest / "SKILL.md",
                _resolve_placeholders(
                    (src / "SKILL.md").read_text(encoding="utf-8"), dest
                ),
            )
            _install_references(ref_entries, dest)
            if commands_dir is not None:
                _write_companion(src, dest, commands_dir, command_ext)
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
