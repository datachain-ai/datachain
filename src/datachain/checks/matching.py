import ipaddress
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

from datachain.checks.security import (
    _cap_details,
    _ChunkCursor,
    _collect_check,
    _compile_user_patterns,
    _FileReadError,
    _get_compiled_pattern,
    _has_clean_left_boundary,
    _is_custom_allowed,
    _iter_chunks,
    _normalize_newlines,
    _overlap_for,
    _strings,
)
from datachain.checks.spec import CheckSpec
from datachain.checks.types import Check

_PII_FP_VERSION = 3

_ALNUM_UNDERSCORE = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)
_EMAIL_RIGHT_BLOCK = _ALNUM_UNDERSCORE | frozenset("@")
_SSH_PATH_START_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ/_~."
)
_IP_LEFT_BLOCK = _ALNUM_UNDERSCORE | frozenset(".")
_PHONE_LEFT_BLOCK = _ALNUM_UNDERSCORE | frozenset("+.-")

_EMAIL_PLACEHOLDER_DOMAINS = frozenset(
    {
        "example.com",
        "example.org",
        "example.net",
        "example.edu",
        "test.com",
        "localhost",
        "invalid",
        "domain.com",
    }
)
_EMAIL_RESERVED_TLDS = (".example", ".test", ".localhost", ".invalid")
_NON_EMAIL_TLDS = frozenset(
    {
        "png",
        "jpg",
        "jpeg",
        "gif",
        "webp",
        "svg",
        "css",
        "js",
        "ts",
        "jsx",
        "tsx",
        "py",
    }
)
_DUMMY_SSNS = frozenset(
    {
        "123-45-6789",
        "078-05-1120",
        "219-09-9999",
        "111-11-1111",
        "987-65-4321",
    }
)
_PHONE_DATE_PREFIX_RE = re.compile(r"\+(?:19|20)[0-9]{2}-[0-9]{2}-[0-9]{2}(?![0-9])")

# ISO 13616 official per-country IBAN lengths.
_IBAN_LENGTHS: dict[str, int] = {
    item[:2]: int(item[2:])
    for item in (
        "AD24",
        "AE23",
        "AL28",
        "AT20",
        "AZ28",
        "BA20",
        "BE16",
        "BG22",
        "BH22",
        "BI27",
        "BR29",
        "BY28",
        "CH21",
        "CR22",
        "CY28",
        "CZ24",
        "DE22",
        "DJ27",
        "DK18",
        "DO28",
        "EE20",
        "EG29",
        "ES24",
        "FI18",
        "FK18",
        "FO18",
        "FR27",
        "GB22",
        "GE22",
        "GI23",
        "GL18",
        "GR27",
        "GT28",
        "HN28",
        "HR21",
        "HU28",
        "IE22",
        "IL23",
        "IQ23",
        "IS26",
        "IT27",
        "JO30",
        "KW30",
        "KZ20",
        "LB28",
        "LC32",
        "LI21",
        "LT20",
        "LU20",
        "LV21",
        "LY25",
        "MC27",
        "MD24",
        "ME22",
        "MK19",
        "MN20",
        "MR27",
        "MT31",
        "MU30",
        "NI28",
        "NL18",
        "NO15",
        "OM23",
        "PK24",
        "PL28",
        "PS29",
        "PT25",
        "QA29",
        "RO24",
        "RS22",
        "RU33",
        "SA24",
        "SC31",
        "SD18",
        "SE24",
        "SI19",
        "SK24",
        "SM27",
        "SO23",
        "ST25",
        "SV28",
        "TL23",
        "TN24",
        "TR26",
        "UA29",
        "VA22",
        "VG24",
        "XK20",
        "YE30",
    )
}

_PII_RULES: dict[str, re.Pattern[str]] = {
    "email": re.compile(
        r"[A-Za-z0-9_][A-Za-z0-9._%'+-]{0,63}"
        r"@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}"
        r"(?![A-Za-z0-9_-]|\.[A-Za-z0-9])"
    ),
    "credit_card": re.compile(
        r"(?<![0-9])"
        r"(?=(?:4|5[1-5]|222[1-9]|22[3-9][0-9]|2[3-6][0-9]{2}|27[01][0-9]|2720"
        r"|3[47]|6011|65|64[4-9]|352[89]|35[3-8][0-9]|30[0-5]|3[68]))"
        r"(?:[0-9]{4}(?:-[0-9]{1,6}){2,4}|[0-9]{4}(?: [0-9]{1,6}){2,4}|[0-9]{13,19})"
        r"(?![0-9])"
    ),
    "iban": re.compile(r"[A-Z]{2}[0-9]{2}(?=[A-Z0-9]| [A-Z0-9])"),
    "ssn": re.compile(r"(?<![0-9-])[0-9]{3}-[0-9]{2}-[0-9]{4}(?![0-9-])"),
    "ip": re.compile(r"(?<![0-9.])[0-9]{1,3}(?:\.[0-9]{1,3}){3}(?![0-9]|\.[0-9])"),
    "phone": re.compile(
        r"\+[1-9](?:[0-9]{9,14}(?![0-9])"
        r"|[0-9]{0,2}(?:[ -]?\([0-9]{1,4}\))?(?:[ -]?[0-9]){5,14})"
    ),
}

_PII_PREFILTERS: dict[str, str] = {
    "email": "@",
    "ssn": "-",
    "ip": ".",
    "phone": "+",
}


def _is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _has_clean_boundary_for(text: str, start: int, blocked: frozenset[str]) -> bool:
    if start <= 0:
        return True
    prev = text[start - 1]
    if prev not in blocked:
        return True
    return prev in "nrt" and start >= 2 and text[start - 2] == "\\"


def _luhn_valid(digits: str) -> bool:
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = ord(ch) - 48
        if idx & 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _valid_card_iin(digits: str) -> bool:
    length = len(digits)
    p2 = int(digits[:2])
    p3 = int(digits[:3])
    p4 = int(digits[:4])
    return (
        (digits.startswith("4") and length in (13, 16, 19))
        or ((51 <= p2 <= 55 or 2221 <= p4 <= 2720) and length == 16)
        or (p2 in (34, 37) and length == 15)
        or (
            (digits.startswith(("6011", "65")) or 644 <= p3 <= 649)
            and 16 <= length <= 19
        )
        or (3528 <= p4 <= 3589 and 16 <= length <= 19)
        or ((300 <= p3 <= 305 or p2 in (36, 38)) and 14 <= length <= 19)
    )


def _iban_mod97_valid(iban: str) -> bool:
    rearranged = iban[4:] + iban[:4]
    expanded = "".join(str(ord(c) - 55) if c.isalpha() else c for c in rearranged)
    return int(expanded) % 97 == 1


def _strip_escaped_email_prefix(text: str, start: int, end: int) -> int | None:
    if (
        start > 0
        and text[start - 1] == "\\"
        and text[start] in "nrt"
        and start + 1 < end
    ):
        bs = 0
        pos = start - 1
        while pos >= 0 and text[pos] == "\\":
            bs += 1
            pos -= 1
        if bs % 2 == 1:
            start += 1
            if text[start] not in _ALNUM_UNDERSCORE:
                return None
    return start


def _is_valid_email(text: str, start: int, end: int) -> bool:
    if (
        not _has_clean_left_boundary(text, start)
        or (start > 0 and text[start - 1] in ".%@")
        or (end < len(text) and text[end] in _EMAIL_RIGHT_BLOCK)
    ):
        return False
    # Reject SSH git-style URLs like git@github.com:org/repo or git@host:/path.
    if (
        end + 1 < len(text)
        and text[end] == ":"
        and text[end + 1] in _SSH_PATH_START_CHARS
    ):
        return False
    local, domain = text[start:end].split("@", 1)
    if not local or local.endswith(".") or ".." in local:
        return False
    domain_lower = domain.lower()
    labels = domain_lower.split(".")
    if labels[-1] in _NON_EMAIL_TLDS or any(
        not lbl or len(lbl) > 63 or lbl[0] == "-" or lbl[-1] == "-" for lbl in labels
    ):
        return False
    return (
        domain_lower not in _EMAIL_PLACEHOLDER_DOMAINS
        and not any(domain_lower.endswith("." + d) for d in _EMAIL_PLACEHOLDER_DOMAINS)
        and not domain_lower.endswith(_EMAIL_RESERVED_TLDS)
    )


def _extract_valid_credit_card(text: str, start: int, end: int) -> int | None:
    if not _has_clean_left_boundary(text, start):
        return None
    if start >= 2 and text[start - 1] == "-" and _is_ascii_digit(text[start - 2]):
        return None
    cand_end = end
    while True:
        raw = text[start:cand_end]
        digits = raw.replace(" ", "").replace("-", "")
        if len(digits) < 13:
            return None
        right_ok = cand_end < end or (
            not (cand_end < len(text) and text[cand_end] in _ALNUM_UNDERSCORE)
            and not (
                cand_end + 1 < len(text)
                and text[cand_end] == "-"
                and _is_ascii_digit(text[cand_end + 1])
            )
        )
        if (
            right_ok
            and 13 <= len(digits) <= 19
            and len(set(digits)) > 1
            and _valid_card_iin(digits)
            and _luhn_valid(digits)
        ):
            return cand_end
        last_sep = max(raw.rfind(" "), raw.rfind("-"))
        if last_sep < 0:
            return None
        cand_end = start + last_sep


def _extract_valid_iban(text: str, start: int) -> tuple[int, str] | None:
    expected_len = _IBAN_LENGTHS.get(text[start : start + 2])
    if expected_len is None or not _has_clean_left_boundary(text, start):
        return None
    chars = list(text[start : start + 4])
    pos = start + 4
    n = len(text)
    prev_space = False
    while pos < n and len(chars) < expected_len:
        ch = text[pos]
        if ch == " " and not prev_space:
            prev_space = True
        elif ("A" <= ch <= "Z") or ("0" <= ch <= "9"):
            chars.append(ch)
            prev_space = False
        else:
            return None
        pos += 1
    if len(chars) != expected_len or (pos < n and text[pos].isalnum()):
        return None
    compact = "".join(chars)
    return (pos, compact) if _iban_mod97_valid(compact) else None


def _is_valid_ssn(text: str, start: int, end: int) -> bool:
    if not _has_clean_left_boundary(text, start):
        return False
    if end < len(text) and text[end] in _ALNUM_UNDERSCORE:
        return False
    raw = text[start:end]
    if raw in _DUMMY_SSNS:
        return False
    area = int(raw[:3])
    group = int(raw[4:6])
    serial = int(raw[7:11])
    if area in (0, 666) or area >= 900:
        return False
    return group != 0 and serial != 0


def _is_valid_ip(text: str, start: int, end: int) -> bool:
    if start > 0 and text[start - 1] in "vV":
        return False
    if not _has_clean_boundary_for(text, start, _IP_LEFT_BLOCK):
        return False
    if end < len(text) and text[end] in _ALNUM_UNDERSCORE:
        return False
    if end + 1 < len(text) and text[end] == "." and _is_ascii_digit(text[end + 1]):
        return False
    try:
        addr = ipaddress.IPv4Address(text[start:end])
    except ValueError:
        return False
    return addr.is_global and not addr.is_multicast


def _extract_valid_phone(text: str, start: int, end: int) -> int | None:
    if not _has_clean_boundary_for(text, start, _PHONE_LEFT_BLOCK):
        return None
    if _PHONE_DATE_PREFIX_RE.match(text[start:end]):
        return None
    cand_end = end
    while True:
        raw = text[start:cand_end]
        digits = "".join(ch for ch in raw if _is_ascii_digit(ch))
        if len(digits) < 10:
            return None
        right_ok = cand_end < end or (
            not (cand_end < len(text) and text[cand_end] in _ALNUM_UNDERSCORE)
            and not (
                cand_end + 1 < len(text)
                and text[cand_end] == "-"
                and _is_ascii_digit(text[cand_end + 1])
            )
        )
        if (
            right_ok
            and 10 <= len(digits) <= 15
            and len(set(digits)) > 1
            and len(set(digits[1:])) > 1
        ):
            return cand_end
        last_space = raw.rfind(" ")
        if last_space < 0:
            return None
        tail = raw[last_space + 1 :]
        if not tail or not all(_is_ascii_digit(c) for c in tail):
            return None
        cand_end = start + last_space


def _iter_pattern_spans(
    chunks: Iterator[tuple[int, str, int, int]],
    compiled_pats: Sequence[tuple[str, re.Pattern[str]]],
    allowed: set[str],
) -> Iterator[tuple[int, int, str]]:
    next_offsets = [0] * len(compiled_pats)
    for base_offset, text, skip_before, emit_end in chunks:
        for idx, (rule, pat) in enumerate(compiled_pats):
            local_start = max(skip_before, next_offsets[idx] - base_offset)
            if local_start >= emit_end:
                continue
            for m in pat.finditer(text, local_start):
                start = m.start()
                if start >= emit_end:
                    break
                next_offsets[idx] = base_offset + m.end()
                if _is_custom_allowed(m, allowed):
                    continue
                yield base_offset + start, base_offset + m.end(), rule


def _scan_patterns_require(
    chunks: Iterator[tuple[int, str, int, int]],
    compiled_pats: Sequence[tuple[str, re.Pattern[str]]],
    allowed: set[str],
) -> Check:
    remaining = {name for name, _ in compiled_pats}
    next_offsets = [0] * len(compiled_pats)
    read_error: str | None = None
    try:
        for base_offset, text, skip_before, emit_end in chunks:
            if not remaining:
                continue
            for idx, (rule, pat) in enumerate(compiled_pats):
                if rule not in remaining:
                    continue
                local_start = max(skip_before, next_offsets[idx] - base_offset)
                if local_start >= emit_end:
                    continue
                for m in pat.finditer(text, local_start):
                    start = m.start()
                    if start >= emit_end:
                        break
                    next_offsets[idx] = base_offset + m.end()
                    if _is_custom_allowed(m, allowed):
                        continue
                    remaining.discard(rule)
                    break
    except _FileReadError as exc:
        read_error = f"read_error: {exc.exc_type}"

    if read_error is not None:
        return Check(status="error", error=read_error)
    if remaining:
        missing = sorted(remaining)
        return Check(
            status="fail",
            rules=missing,
            details=_cap_details([f"{r}: missing" for r in missing]),
        )
    return Check(status="pass")


def _scan_patterns(
    value: Any,
    *,
    patterns: tuple[tuple[str, str, int], ...],
    mode: Literal["forbid", "require"],
    allow: tuple[str, ...],
) -> Check:
    if value is None:
        return Check(status="error", error="missing_input: No text to scan")
    allowed = {_normalize_newlines(a) for a in allow}
    compiled_pats = [
        (name, _get_compiled_pattern(pat, flags)) for name, pat, flags in patterns
    ]
    chunks = _iter_chunks(value, overlap_chars=_overlap_for(allow, 64))
    if mode == "require":
        return _scan_patterns_require(chunks, compiled_pats, allowed)
    cursor = _ChunkCursor(chunks)
    spans = _iter_pattern_spans(iter(cursor), compiled_pats, allowed)
    return _collect_check(spans, broad_rules=frozenset(), cursor=cursor)


def patterns(
    col: str,
    patterns: Mapping[str, str | re.Pattern[str]],
    *,
    mode: Literal["forbid", "require"] = "forbid",
    allow: Sequence[str] = (),
) -> CheckSpec:
    r"""Scan a column against named regex patterns locally without an LLM.

    Streams strings, `File`s, models, or JSON values inside `.map()`. Use
    `mode="forbid"` to flag matches or `mode="require"` to verify every named
    pattern appears at least once. Matched values are never stored—`details`
    records only rule-tagged offsets (`"<rule>@offset N"`) or missing rules.

    Args:
        col: Column to scan (string, `File`, `BaseModel`, or JSON value).
        patterns: Non-empty mapping of rule names (`^[a-z][a-z0-9_]{0,63}$`) to
            bounded regex strings or compiled `re.Pattern[str]` objects.
        mode: `"forbid"` fails when any pattern matches; `"require"` fails when
            any named pattern is absent.
        allow: Exact matched strings or capture-group values to ignore.

    Returns:
        A `Check` column with `status` (`"pass"`, `"fail"`, or `"error"`),
        `rules`, `details`, and `error`.

    Example:
        ```py
        checked = chain.map(
            fmt=checks.patterns(
                "text", {"heading": r"#{1,3} [^\n]{1,120}"}, mode="require"
            )
        )
        ```
    """
    compiled = _compile_user_patterns(patterns)
    if not compiled:
        raise ValueError("At least one pattern is required")
    if mode not in ("forbid", "require"):
        raise ValueError(f"mode must be 'forbid' or 'require', got {mode!r}")
    sorted_allow = tuple(sorted(set(_strings(allow))))
    return CheckSpec(
        name="checks.patterns",
        col=col,
        fn=_scan_patterns,
        config=(
            ("allow", sorted_allow),
            ("mode", mode),
            ("patterns", compiled),
        ),
    )


def _iter_trimmed_rule_spans(
    base_offset: int,
    text: str,
    skip_before: int,
    emit_end: int,
    rule: str,
    pat: re.Pattern[str],
    extractor: Any,
    next_offsets: dict[str, int],
    allowed: set[str],
) -> Iterator[tuple[int, int, str]]:
    pos = max(skip_before, next_offsets.get(rule, 0) - base_offset)
    while pos < emit_end:
        m = pat.search(text, pos)
        if m is None or m.start() >= emit_end:
            break
        start = m.start()
        valid_end = extractor(text, start, m.end())
        if valid_end is None:
            pos = start + 1
            continue
        next_offsets[rule] = base_offset + valid_end
        pos = valid_end
        if allowed and _normalize_newlines(text[start:valid_end]) in allowed:
            continue
        yield base_offset + start, base_offset + valid_end, rule


def _iter_iban_spans(
    base_offset: int,
    text: str,
    skip_before: int,
    emit_end: int,
    pat: re.Pattern[str],
    allowed: set[str],
    allowed_iban: set[str],
) -> Iterator[tuple[int, int, str]]:
    for m in pat.finditer(text):
        start = m.start()
        if start < skip_before or start >= emit_end:
            continue
        extracted = _extract_valid_iban(text, start)
        if extracted is None:
            continue
        end, compact = extracted
        raw = _normalize_newlines(text[start:end])
        if allowed and (raw in allowed or compact in allowed_iban):
            continue
        yield base_offset + start, base_offset + end, "iban"


def _iter_email_spans(
    base_offset: int,
    text: str,
    skip_before: int,
    emit_end: int,
    pat: re.Pattern[str],
    allowed: set[str],
) -> Iterator[tuple[int, int, str]]:
    for m in pat.finditer(text):
        end = m.end()
        adj_start = _strip_escaped_email_prefix(text, m.start(), end)
        if adj_start is None or adj_start < skip_before or adj_start >= emit_end:
            continue
        if not _is_valid_email(text, adj_start, end):
            continue
        if allowed and _normalize_newlines(text[adj_start:end]) in allowed:
            continue
        yield base_offset + adj_start, base_offset + end, "email"


def _iter_pii_builtin_spans(
    base_offset: int,
    text: str,
    skip_before: int,
    emit_end: int,
    rules: Sequence[tuple[str, re.Pattern[str]]],
    allowed: set[str],
    allowed_iban: set[str],
    builtin_next_offsets: dict[str, int],
) -> Iterator[tuple[int, int, str]]:
    for rule, pat in rules:
        if (needle := _PII_PREFILTERS.get(rule)) is not None and needle not in text:
            continue
        if rule == "iban":
            yield from _iter_iban_spans(
                base_offset, text, skip_before, emit_end, pat, allowed, allowed_iban
            )
            continue
        if rule in ("credit_card", "phone"):
            extractor = (
                _extract_valid_credit_card
                if rule == "credit_card"
                else _extract_valid_phone
            )
            yield from _iter_trimmed_rule_spans(
                base_offset,
                text,
                skip_before,
                emit_end,
                rule,
                pat,
                extractor,
                builtin_next_offsets,
                allowed,
            )
            continue
        if rule == "email":
            yield from _iter_email_spans(
                base_offset, text, skip_before, emit_end, pat, allowed
            )
            continue
        validator = _is_valid_ssn if rule == "ssn" else _is_valid_ip
        for m in pat.finditer(text):
            start, end = m.start(), m.end()
            if start < skip_before or start >= emit_end:
                continue
            if not validator(text, start, end):
                continue
            if allowed and _normalize_newlines(text[start:end]) in allowed:
                continue
            yield base_offset + start, base_offset + end, rule


def _iter_pii_spans(
    chunks: Iterator[tuple[int, str, int, int]],
    builtin_rules: Sequence[tuple[str, re.Pattern[str]]],
    custom_rules: Sequence[tuple[str, re.Pattern[str]]],
    allowed: set[str],
    allowed_iban: set[str],
) -> Iterator[tuple[int, int, str]]:
    builtin_next_offsets: dict[str, int] = {}
    custom_next_offsets = [0] * len(custom_rules)
    for base_offset, text, skip_before, emit_end in chunks:
        yield from _iter_pii_builtin_spans(
            base_offset,
            text,
            skip_before,
            emit_end,
            builtin_rules,
            allowed,
            allowed_iban,
            builtin_next_offsets,
        )
        for idx, (rule, pat) in enumerate(custom_rules):
            local_start = max(skip_before, custom_next_offsets[idx] - base_offset)
            if local_start >= emit_end:
                continue
            for m in pat.finditer(text, local_start):
                start = m.start()
                if start >= emit_end:
                    break
                custom_next_offsets[idx] = base_offset + m.end()
                if _is_custom_allowed(m, allowed):
                    continue
                yield base_offset + start, base_offset + m.end(), rule


def _scan_pii(
    value: Any,
    *,
    rules: tuple[str, ...],
    allow: tuple[str, ...],
    patterns: tuple[tuple[str, str, int], ...] = (),
) -> Check:
    if value is None:
        return Check(status="error", error="missing_input: No text to scan")
    allowed = {_normalize_newlines(a) for a in allow}
    allowed_iban = allowed | {a.replace(" ", "") for a in allowed}
    chunks = _ChunkCursor(_iter_chunks(value, overlap_chars=_overlap_for(allow, 64)))
    builtin_rules = [(rule, _PII_RULES[rule]) for rule in rules]
    custom_rules = [
        (name, _get_compiled_pattern(pat, flags)) for name, pat, flags in patterns
    ]
    spans = _iter_pii_spans(
        iter(chunks), builtin_rules, custom_rules, allowed, allowed_iban
    )
    return _collect_check(spans, broad_rules=frozenset(), cursor=chunks)


def pii(
    col: str,
    *,
    rules: Literal["default"] | Sequence[str] | None = "default",
    patterns: Mapping[str, str | re.Pattern[str]] | None = None,
    allow: Sequence[str] = (),
) -> CheckSpec:
    """Scan a column for structured PII locally without an LLM.

    Runs high-precision deterministic rules (`email`, `credit_card`, `iban`,
    `ssn`, `ip`, `phone`) with checksum and format validation over strings,
    streamed `File`s, models, or JSON values inside `.map()`. Matched values
    are never stored—`details` records only rule-tagged offsets
    (`"<rule>@offset N"`).

    Args:
        col: Column to scan (string, `File`, `BaseModel`, or JSON value).
        rules: `"default"` for all built-in PII rules (`email`, `credit_card`,
            `iban`, `ssn`, `ip`, `phone`), a subset, or `None` / `()` to run
            only custom `patterns`.
        patterns: Optional mapping of custom rule names to bounded regex
            patterns (strings or compiled `re.Pattern[str]`).
        allow: Exact matched strings (or custom capture-group values) to ignore.

    Returns:
        A `Check` column with `status` (`"pass"`, `"fail"`, or `"error"`),
        `rules`, `details`, and `error`.

    Example:
        ```py
        checked = chain.map(pii=checks.pii("text"))
        clean = checked.filter(C("pii.status") == "pass")
        ```
    """
    if rules == "default":
        names = tuple(_PII_RULES)
    elif rules is None:
        names = ()
    else:
        names = _strings(rules)
    if unknown := set(names).difference(_PII_RULES):
        raise ValueError(f"Unknown PII rules: {sorted(unknown)}")
    compiled_patterns = (
        _compile_user_patterns(patterns, reserved_names=frozenset(_PII_RULES))
        if patterns is not None
        else ()
    )
    if not names and not compiled_patterns:
        raise ValueError("At least one PII rule is required")
    sorted_rules = tuple(sorted(set(names)))
    sorted_allow = tuple(sorted(set(_strings(allow))))
    pats = tuple((_PII_RULES[r].pattern, _PII_RULES[r].flags) for r in sorted_rules)
    config: list[tuple[str, Any]] = [("allow", sorted_allow), ("rules", sorted_rules)]
    if compiled_patterns:
        config.insert(1, ("patterns", compiled_patterns))
    return CheckSpec(
        name="checks.pii",
        col=col,
        fn=_scan_pii,
        config=tuple(config),
        salt=(pats, _PII_FP_VERSION),
    )
