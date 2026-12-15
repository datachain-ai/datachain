import builtins
import io
import json
import os
import subprocess
import sys
import types
import wave
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Optional, Self, Union, cast

import pytest
from PIL import Image
from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)
from pydantic_core import PydanticCustomError

import datachain as dc
from datachain import C, checks, func
from datachain.checks import security
from tests.utils import reset_session_job_state

if TYPE_CHECKING:
    from datachain.checks import Check


def _file(tmp_path: Path, name: str, content: str | bytes) -> dc.File:
    path = tmp_path / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return dc.File.at(path)


def _image_bytes(fmt: str, size: tuple[int, int] = (16, 16)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(80, 140, 220)).save(buf, format=fmt)
    return buf.getvalue()


def _wav_bytes(nframes: int = 200) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x01\x02" * nframes)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# checks.patterns()
# ---------------------------------------------------------------------------


def test_patterns_forbid_require_allow_and_streaming(
    tmp_path: Path, monkeypatch
) -> None:
    # Forbid mode with allowlist (full match & capture group); values never stored.
    forbid = checks.patterns(
        "text",
        {"todo": r"TODO: ([A-Z]{2,8})", "generic": r"FIXME"},
        allow=["KEEP"],
    )
    assert forbid.evaluate("TODO: KEEP is fine").status == "pass"
    res = forbid.evaluate("xx TODO: DROP and FIXME")
    assert (res.status, res.rules, res.details) == (
        "fail",
        ["todo", "generic"],
        ["todo@offset 3", "generic@offset 18"],
    )
    assert "DROP" not in res.model_dump_json()

    # Require mode checks every named pattern matches at least once.
    req = checks.patterns(
        "text",
        {"heading": r"#{1,3} [^\n]{1,64}", "footer": r"END_MARKER"},
        mode="require",
        allow=["# Ignored"],
    )
    assert req.evaluate("# Title\nbody\nEND_MARKER").status == "pass"
    missing = req.evaluate("# Ignored\nbody")
    assert (missing.status, missing.rules, missing.details, missing.error) == (
        "fail",
        ["footer", "heading"],
        ["footer: missing", "heading: missing"],
        None,
    )

    # Chunk-boundary streaming for File inputs.
    monkeypatch.setattr(security, "_SCAN_CHUNK_CHARS", 1024)
    monkeypatch.setattr(security, "_SCAN_OVERLAP_CHARS", 128)
    body = (" " * 1018) + "END_MARKER" + (" " * 300)
    streamed = _file(tmp_path, "stream.txt", body)
    assert (
        checks.patterns("f", {"marker": r"END_MARKER"}, mode="require")
        .evaluate(streamed)
        .status
        == "pass"
    )
    hit = checks.patterns("f", {"marker": r"END_MARKER"}).evaluate(streamed)
    assert (hit.status, hit.rules, hit.details) == (
        "fail",
        ["marker"],
        ["marker@offset 1018"],
    )

    # Missing input & validation errors.
    assert forbid.evaluate(None).status == "error"
    with pytest.raises(ValueError, match="At least one pattern"):
        checks.patterns("x", {})
    with pytest.raises(ValueError, match="mode"):
        checks.patterns("x", {"a": r"foo"}, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        checks.patterns("x", {"a": r"foo"}, redact=True)  # type: ignore[call-arg]

    # Checkpoint identity distinguishes mode, allow, patterns.
    base_id = checks.patterns("x", {"a": r"foo"}).identity()
    assert base_id != checks.patterns("x", {"a": r"foo"}, mode="require").identity()
    assert base_id != checks.patterns("x", {"a": r"foo"}, allow=["foo"]).identity()
    assert base_id != checks.patterns("x", {"a": r"bar"}).identity()


def test_patterns_io_error_isolation(tmp_path: Path, monkeypatch) -> None:
    sample = _file(tmp_path, "f.txt", "placeholder")
    monkeypatch.setattr(security, "_SCAN_CHUNK_CHARS", 1024)
    monkeypatch.setattr(security, "_SCAN_OVERLAP_CHARS", 128)

    class _MidFailStream:
        def __init__(self, chunk1: str) -> None:
            self._chunk1 = chunk1
            self._reads = 0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def read(self, _n: int = -1) -> str:
            self._reads += 1
            if self._reads == 1:
                return self._chunk1
            raise OSError("connection dropped")

    # Forbid mode preserves finding from chunk 1 alongside read_error.
    monkeypatch.setattr(
        dc.File, "open", lambda *_a, **_kw: _MidFailStream("BOOM" + " " * 1024)
    )
    f_res = checks.patterns("f", {"boom": r"BOOM"}).evaluate(sample)
    assert (f_res.status, f_res.rules, f_res.error) == (
        "fail",
        ["boom"],
        "read_error: OSError",
    )

    # Require mode: if I/O fails before all required patterns are seen, return
    # status="error" with read_error rather than falsely claiming missing.
    r_missing = checks.patterns(
        "f", {"a": r"BOOM", "b": r"LATER"}, mode="require"
    ).evaluate(sample)
    assert (r_missing.status, r_missing.rules, r_missing.error) == (
        "error",
        [],
        "read_error: OSError",
    )

    # Require mode: an interrupted read NEVER returns status="pass" even if all
    # required patterns were already matched before the I/O failure.
    r_seen = checks.patterns("f", {"a": r"BOOM"}, mode="require").evaluate(sample)
    assert (r_seen.status, r_seen.rules, r_seen.error) == (
        "error",
        [],
        "read_error: OSError",
    )


def test_checks_patterns_import_order_per_rule_dedup_and_chunk_alignment(
    tmp_path: Path, monkeypatch
) -> None:
    # P0 regression: accessing checks.pii before checks.patterns must not
    # shadow checks.patterns with a submodule.
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else src_dir
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from datachain import checks; "
                "checks.pii('x'); "
                "res = checks.patterns('x', {'a': 'foo'}).evaluate('foo'); "
                "assert res.status == 'fail' and res.rules == ['a']"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Docstring renders \n literally (raw docstring).
    assert r"[^\n]" in (checks.patterns.__doc__ or "")

    # Forbid mode deduplicates per named rule rather than merging distinct rules.
    ov = checks.patterns("text", {"one": r"abc", "two": r"bc"}).evaluate("abc")
    assert (ov.status, ov.rules, ov.details) == (
        "fail",
        ["one", "two"],
        ["one@offset 0", "two@offset 1"],
    )

    # Per-pattern alignment across chunks: an allowed match spanning into the
    # overlap region must not shift finditer alignment and suppress a later hit.
    monkeypatch.setattr(security, "_SCAN_CHUNK_CHARS", 320)
    monkeypatch.setattr(security, "_SCAN_OVERLAP_CHARS", 32)
    monkeypatch.setattr(security, "_SCAN_LOOKBEHIND_CHARS", 17)
    # Chunk 1 emits up to 320 - 32 = 288. Place "a"*286 + "ab" + "ac" so
    # "ab" spans [286, 288) or [287, 289) into the overlap region while the
    # odd lookbehind (17) would shift unaligned chunk-2 finditer phase.
    body = ("a" * 287) + "abac" + ("z" * 64)
    f = _file(tmp_path, "align.txt", body)
    pat_spec = checks.patterns("f", {"tok": r"[ab][a-z]"}, allow=["aa", "ab"])
    expected_str = pat_spec.evaluate(body)
    streamed_res = pat_spec.evaluate(f)
    assert (streamed_res.status, streamed_res.rules, streamed_res.details) == (
        expected_str.status,
        expected_str.rules,
        expected_str.details,
    )
    assert streamed_res.status == "fail" and streamed_res.rules == ["tok"]

    # Same alignment & lookbehind behavior for secrets() and pii() custom patterns.
    sec_spec = checks.secrets(
        "f", rules=None, patterns={"tok": r"[ab][a-z]"}, allow=["aa", "ab"]
    )
    assert sec_spec.evaluate(f).details == sec_spec.evaluate(body).details
    pii_spec = checks.pii(
        "f", rules=None, patterns={"tok": r"[ab][a-z]"}, allow=["aa", "ab"]
    )
    assert pii_spec.evaluate(f).details == pii_spec.evaluate(body).details
    assert checks.pii(
        "t", rules=None, patterns={"lb": r"(?<=token)[A-Z0-9]{20}"}
    ).evaluate("xtokenABCDEFGHIJ1234567890").rules == ["lb"]


# ---------------------------------------------------------------------------
# checks.pii()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rule", "sample"),
    [
        ("email", "alice.smith+dev@acme-corp.io"),
        ("credit_card", "4532-0151-1283-0366"),
        ("credit_card", "5425 2334 3010 9903"),
        ("credit_card", "3782 822463 10005"),
        ("credit_card", "6011111111111117"),
        ("credit_card", "3530111333300000"),
        ("credit_card", "30569309025904"),
        ("iban", "DE89370400440532013000"),
        ("iban", "DE89 3704 0044 0532 0130 00"),
        ("iban", "GB82 WEST 1234 5698 7654 32"),
        ("iban", "FR7630006000011234567890189"),
        ("ssn", "234-56-7890"),
        ("ip", "8.8.8.8"),
        ("ip", "93.184.216.34"),
        ("phone", "+1-415-555-0199"),
        ("phone", "+44 20 7946 0958"),
        ("phone", "+14155550199"),
        ("phone", "+1 (415) 555-0199"),
    ],
)
def test_pii_builtin_rules_detect_valid_samples(rule: str, sample: str) -> None:
    res = checks.pii("text").evaluate(f"value: {sample} PAID")
    assert res.status == "fail"
    assert res.rules == [rule]
    assert res.details == [f"{rule}@offset 7"]
    assert sample not in res.model_dump_json()
    assert (
        checks.pii("text", rules=[rule], allow=[sample]).evaluate(sample).status
        == "pass"
    )


@pytest.mark.parametrize(
    "text",
    [
        # Placeholder / invalid emails
        "alice@example.com",
        "bob@sub.example.org",
        "qa@test.com",
        "admin@localhost",
        "user@domain.com",
        "x@foo.invalid",
        "icon@2x.png",
        # Invalid Luhn, invalid IIN, 20-digit number, repeated digits
        "4532-0151-1283-0367",
        "1234-5678-9012-3452",
        "45320151128303661234",
        "4444444444444444",
        # Invalid IBAN checksum / wrong country length
        "DE89370400440532013001",
        "DE893704004405320130",
        "ZZ89370400440532013000",
        # Invalid / dummy SSNs
        "000-12-3456",
        "666-12-3456",
        "900-12-3456",
        "234-00-7890",
        "234-56-0000",
        "123-45-6789",
        "078-05-1120",
        "219-09-9999",
        "111-11-1111",
        "987-65-4321",
        # Private / reserved / documentation / multicast / version IPs
        "10.0.0.1",
        "127.0.0.1",
        "192.168.1.1",
        "172.16.0.1",
        "169.254.1.1",
        "100.64.0.1",
        "192.0.2.1",
        "198.51.100.1",
        "203.0.113.1",
        "224.0.0.1",
        "v8.8.8.8",
        "8.8.8.8.1",
        "999.8.8.8",
        # Invalid / placeholder phones
        "+1-111-111-1111",
        "+1-000-000-0000",
        "+2026-04-11-1234",
        "+12345",
        "+1234567890123456",
        "a+14155550199",
    ],
)
def test_pii_false_positives_rejected(text: str) -> None:
    assert checks.pii("x").evaluate(text).status == "pass"


def test_pii_custom_patterns_precedence_streaming_and_chain(
    test_session, tmp_path: Path
) -> None:
    # Custom pattern preserves built-in email; rules=None runs custom only.
    res = checks.pii(
        "text",
        patterns={"corp_email": r"[a-z]{1,64}@acme\.io"},
    ).evaluate("contact alice@acme.io")
    assert (res.status, res.rules, res.details) == (
        "fail",
        ["corp_email", "email"],
        ["corp_email@offset 8", "email@offset 8"],
    )

    custom_only = checks.pii(
        "text",
        rules=None,
        patterns={"mrn": r"MRN-[0-9]{6,10}"},
        allow=["MRN-000000"],
    )
    assert custom_only.evaluate("alice@acme.io MRN-000000").status == "pass"
    f = _file(tmp_path, "patient.txt", "id=MRN-987654")
    f_res = custom_only.evaluate(f)
    assert (f_res.status, f_res.rules, f_res.details) == (
        "fail",
        ["mrn"],
        ["mrn@offset 3"],
    )

    with pytest.raises(ValueError, match="At least one PII rule"):
        checks.pii("x", rules=None)
    with pytest.raises(ValueError, match="Unknown PII rules"):
        checks.pii("x", rules=["nope"])
    with pytest.raises(ValueError, match="conflicts with a built-in rule"):
        checks.pii("x", rules=None, patterns={"email": r"[a-z]{1,32}@a\.co"})

    # Chain integration + array.contains filtering.
    chain = dc.read_values(
        text=["clean", "email alice@acme.io", None], session=test_session
    ).map(pii=checks.pii("text"))
    assert chain.filter(C("pii.status") == "pass").count() == 1
    assert chain.filter(C("pii.status") == "fail").count() == 1
    assert chain.filter(C("pii.status") == "error").count() == 1
    assert chain.filter(C("pii.status") != "pass").count() == 2
    assert chain.filter(func.array.contains("pii.rules", "email")).count() == 1
    assert chain.filter(C("pii.error").is_not(None)).count() == 1


def test_pii_edge_cases_trimming_boundaries_unicode_and_allow() -> None:
    # Credit cards followed by expiry, CVV, or another adjacent card.
    cc_exp = checks.pii("t", rules=["credit_card"]).evaluate(
        "Card: 4532 0151 1283 0366 12/30"
    )
    assert (cc_exp.status, cc_exp.rules, cc_exp.details) == (
        "fail",
        ["credit_card"],
        ["credit_card@offset 6"],
    )
    assert (
        checks.pii("t", rules=["credit_card"], allow=["4532 0151 1283 0366"])
        .evaluate("Card: 4532 0151 1283 0366 12/30")
        .status
        == "pass"
    )

    cc_cvv = checks.pii("t", rules=["credit_card"]).evaluate("4242 4242 4242 4242 123")
    assert (cc_cvv.status, cc_cvv.rules, cc_cvv.details) == (
        "fail",
        ["credit_card"],
        ["credit_card@offset 0"],
    )

    two_cards = checks.pii("t", rules=["credit_card"]).evaluate(
        "4532 0151 1283 0366 5425 2334 3010 9903"
    )
    assert (two_cards.status, two_cards.rules, two_cards.details) == (
        "fail",
        ["credit_card"],
        ["credit_card@offset 0", "credit_card@offset 20"],
    )

    # Phone numbers beside year, ZIP code, ISO date, or trailing numeric token.
    for sample, allowed_phone in (
        ("+44 20 7946 0958 2024", "+44 20 7946 0958"),
        ("+1 415 555 0199 10001", "+1 415 555 0199"),
        ("+1 415 555 0199 2026-01-01", "+1 415 555 0199"),
        ("+14155550199 123", "+14155550199"),
    ):
        res = checks.pii("t", rules=["phone"]).evaluate(sample)
        assert (res.status, res.rules, res.details) == (
            "fail",
            ["phone"],
            ["phone@offset 0"],
        )
        assert (
            checks.pii("t", rules=["phone"], allow=[allowed_phone])
            .evaluate(sample)
            .status
            == "pass"
        )

    # Sentence-final IP matches while 5-octet version is rejected.
    ip_res = checks.pii("t", rules=["ip"]).evaluate("DNS is 8.8.8.8.")
    assert (ip_res.status, ip_res.rules, ip_res.details) == (
        "fail",
        ["ip"],
        ["ip@offset 7"],
    )
    assert checks.pii("t", rules=["ip"]).evaluate("1.2.3.4.5").status == "pass"

    # Email: _, ', sentence-final dot, reject .123, reject SSH git URL, \n escape.
    for good in (
        "_admin@acme.io",
        "o'brien@acme.io",
        "Reach john@acme.io.",
        "Email john@acme.io: please reply",
    ):
        assert checks.pii("t", rules=["email"]).evaluate(good).rules == ["email"]
    assert (
        checks.pii("t", rules=["email"]).evaluate("john@acme.io.123").status == "pass"
    )
    assert (
        checks.pii("t", rules=["email"]).evaluate("git@github.com:org/repo").status
        == "pass"
    )
    assert (
        checks.pii("t", rules=["email"]).evaluate("git@github.com:/org/repo").status
        == "pass"
    )

    escaped_jsonl = r'{"msg": "hi\njohn@acme.io"}'
    esc_res = checks.pii("t", rules=["email"]).evaluate(escaped_jsonl)
    assert (esc_res.status, esc_res.rules, esc_res.details) == (
        "fail",
        ["email"],
        [f"email@offset {escaped_jsonl.index('john@acme.io')}"],
    )
    assert (
        checks.pii("t", rules=["email"], allow=["john@acme.io"])
        .evaluate(escaped_jsonl)
        .status
        == "pass"
    )

    # IBAN bidirectional allow normalization (formatted allow suppresses compact).
    assert (
        checks.pii("t", rules=["iban"], allow=["DE89 3704 0044 0532 0130 00"])
        .evaluate("DE89370400440532013000")
        .status
        == "pass"
    )

    # Full-width Unicode digits must never trigger or crash Luhn / SSN / IP / phone.
    def _to_fullwidth(s: str) -> str:
        return "".join(chr(ord(c) + 0xFEE0) if "0" <= c <= "9" else c for c in s)

    for sample in (
        "4532 0151 1283 0366",
        "123-45-6789",
        "234-56-7890",
        "8.8.8.8",
        "+1-415-555-0199",
    ):
        assert checks.pii("t").evaluate(_to_fullwidth(sample)).status == "pass"


# ---------------------------------------------------------------------------
# checks.schema()
# ---------------------------------------------------------------------------


class _InnerSchema(BaseModel):
    age: int = Field(ge=0)


class _UserSchema(BaseModel):
    name: str
    inner: _InnerSchema
    bio: str = Field(min_length=8)


class _OtherModel(BaseModel):
    name: str
    inner: _InnerSchema
    bio: str


def test_schema_validation_inputs_redaction_and_identity(
    test_session, tmp_path: Path
) -> None:
    spec = checks.schema("payload", _UserSchema)

    valid_dict = {"name": "Ada", "inner": {"age": 36}, "bio": "abcdefgh"}
    valid_json = json.dumps(valid_dict)
    assert spec.evaluate(valid_json).status == "pass"
    assert spec.evaluate(valid_json.encode()).status == "pass"
    assert spec.evaluate(bytearray(valid_json.encode())).status == "pass"
    assert spec.evaluate(valid_dict).status == "pass"
    assert (
        spec.evaluate(
            _OtherModel(name="Ada", inner=_InnerSchema(age=36), bio="abcdefgh")
        ).status
        == "pass"
    )
    assert spec.evaluate(_file(tmp_path, "ok.json", valid_json)).status == "pass"

    # JSON syntax error -> invalid_json.
    bad_json = spec.evaluate("{not valid json")
    assert bad_json.status == "fail"
    assert bad_json.rules == ["invalid_json"]
    assert len(bad_json.details) == 1

    # Nested errors, deduplicated rule names, and sensitive values NEVER leaked.
    sensitive_val = "SUPER_SENSITIVE_INPUT_VALUE"
    bad = spec.evaluate({"name": "Ada", "inner": {"age": sensitive_val}, "bio": "tiny"})
    assert bad.status == "fail"
    assert bad.rules == ["int_parsing", "string_too_short"]
    assert any(d.startswith("inner.age:") for d in bad.details)
    assert any(d.startswith("bio:") for d in bad.details)
    assert sensitive_val not in bad.model_dump_json()
    assert "tiny" not in bad.model_dump_json()

    # Unique rules while details preserve per-field diagnostics.
    missing = spec.evaluate({})
    assert missing.status == "fail"
    assert missing.rules == ["missing"]
    assert len(missing.details) == 3

    # Invalid UTF-8 bytes return invalid_json without crashing.
    bad_utf8 = spec.evaluate(b"\xff\xfe")
    assert (bad_utf8.status, bad_utf8.rules, bad_utf8.details) == (
        "fail",
        ["invalid_json"],
        ["Invalid JSON"],
    )

    # Missing input & File read error.
    none_res = spec.evaluate(None)
    assert none_res.status == "error" and "missing_input" in (none_res.error or "")

    missing_file = dc.File.at(tmp_path / "does_not_exist.json")
    err_res = spec.evaluate(missing_file)
    assert err_res.status == "error" and (err_res.error or "").startswith(
        "read_error: "
    )

    # Checkpoint identity reacts to schema changes; rejects non-BaseModel.
    class _UserSchemaV2(BaseModel):
        name: str
        inner: _InnerSchema
        bio: str = Field(min_length=12)

    assert spec.identity() != checks.schema("payload", _UserSchemaV2).identity()
    with pytest.raises(TypeError, match="BaseModel"):
        checks.schema("payload", dict)  # type: ignore[arg-type]

    # End-to-end chain .map().
    checked = dc.read_values(payload=[valid_json, "{bad"], session=test_session).map(
        s=checks.schema("payload", _UserSchema)
    )
    assert checked.filter(C("s.status") == "pass").count() == 1
    assert checked.filter(C("s.status") == "fail").count() == 1
    assert checked.filter(func.array.contains("s.rules", "invalid_json")).count() == 1


def test_schema_sanitization_aliases_bom_salt_and_arbitrary_types(
    tmp_path: Path,
) -> None:
    class _Color(Enum):
        RED = "red"

    class _BranchA(BaseModel):
        kind: Literal["a"]
        x: int

    class _BranchB(BaseModel):
        kind: Literal["b"]
        y: str

    class _StrictModel(BaseModel):
        model_config = ConfigDict(extra="forbid")
        item: Union[_BranchA, _BranchB] = Field(discriminator="kind")  # noqa: UP007
        color: _Color
        lit: Literal["ok"]
        data: dict[str, int]
        checked: str

        @field_validator("checked")
        @classmethod
        def _validate_checked(cls, v: str) -> str:
            if v == "SECRET_VAL_ERR":
                raise ValueError(f"bad value: {v}")
            assert v != "SECRET_ASSERT", f"asserted: {v}"
            return v

    spec = checks.schema("p", _StrictModel)
    bad = spec.evaluate(
        {
            "item": {"kind": "SECRET_TAG"},
            "color": "SECRET_COLOR",
            "lit": "SECRET_LIT",
            "data": {"SECRET_DICT_KEY": "not_int"},
            "checked": "SECRET_VAL_ERR",
            "SECRET_EXTRA_KEY": 1,
        }
    )
    assert bad.status == "fail"
    assert bad.rules == list(dict.fromkeys(bad.rules))
    assert len(bad.details) >= len(bad.rules)
    dumped = bad.model_dump_json()
    for secret in (
        "SECRET_TAG",
        "SECRET_COLOR",
        "SECRET_LIT",
        "SECRET_DICT_KEY",
        "SECRET_VAL_ERR",
        "SECRET_EXTRA_KEY",
    ):
        assert secret not in dumped
    assert any("data.<key>:" in d for d in bad.details)
    assert any(d.startswith("<key>:") for d in bad.details)

    bad_assert = spec.evaluate(
        {
            "item": {"kind": "a", "x": 1},
            "color": "red",
            "lit": "ok",
            "data": {},
            "checked": "SECRET_ASSERT",
        }
    )
    assert bad_assert.status == "fail"
    assert "SECRET_ASSERT" not in bad_assert.model_dump_json()
    assert bad_assert.details == ["checked: Assertion failed"]

    # Aliased BaseModel instance validates cleanly against its own schema.
    class _AliasedModel(BaseModel):
        user_name: str = Field(alias="userName")

    aliased_spec = checks.schema("p", _AliasedModel)
    inst = _AliasedModel(userName="Ada")
    assert aliased_spec.evaluate(inst).status == "pass"

    # UTF-8 BOM in bytes, str, and File inputs.
    bom_bytes = b'\xef\xbb\xbf{"userName": "Ada"}'
    assert aliased_spec.evaluate(bom_bytes).status == "pass"
    assert aliased_spec.evaluate('\ufeff{"userName": "Ada"}').status == "pass"
    assert (
        aliased_spec.evaluate(_file(tmp_path, "bom.json", bom_bytes)).status == "pass"
    )

    # Checkpoint salt reflects model_config flags and validator implementations.
    class _NonStrict(BaseModel):
        x: int

    class _Strict(BaseModel):
        model_config = ConfigDict(strict=True)
        x: int

    assert (
        checks.schema("p", _NonStrict).identity()
        != checks.schema("p", _Strict).identity()
    )

    class _ValV1(BaseModel):
        x: int

        @field_validator("x")
        @classmethod
        def _chk(cls, v: int) -> int:
            if v < 0:
                raise ValueError("neg")
            return v

    class _ValV2(BaseModel):
        x: int

        @field_validator("x")
        @classmethod
        def _chk(cls, v: int) -> int:
            if v < 10:
                raise ValueError("small")
            return v

    assert (
        checks.schema("p", _ValV1).identity() != checks.schema("p", _ValV2).identity()
    )

    # arbitrary_types_allowed=True constructs and evaluates without JSON schema crash.
    class _Opaque:
        pass

    class _ArbModel(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        obj: _Opaque
        label: str

    arb_spec = checks.schema("p", _ArbModel)
    assert arb_spec.evaluate({"obj": _Opaque(), "label": "ok"}).status == "pass"
    assert arb_spec.evaluate({"obj": "not_opaque", "label": "ok"}).status == "fail"

    # Custom PydanticCustomError message NEVER leaks raw input (allowlist fallback).
    class _CustomErrModel(BaseModel):
        secret: str

        @field_validator("secret")
        @classmethod
        def _reject(cls, v: str) -> str:
            raise PydanticCustomError(
                "custom_secret_err", "rejected secret value {val}", {"val": v}
            )

    custom_res = checks.schema("p", _CustomErrModel).evaluate(
        {"secret": "TOP_SECRET_LEAK_999"}
    )
    assert custom_res.status == "fail"
    assert custom_res.rules == ["custom_secret_err"]
    assert custom_res.details == ["secret: Validation failed"]
    assert "TOP_SECRET_LEAK_999" not in custom_res.model_dump_json()

    # Annotated, AliasPath, AliasChoices, list[Model], dict[str, Model], [key] locs,
    # and >100 error detail cap.
    class _Leaf(BaseModel):
        x: int

    class _ComplexLocModel(BaseModel):
        a: Annotated[int, Field(gt=0)] = Field(validation_alias="alpha")
        b: int = Field(validation_alias=AliasPath("nested", "beta"))
        c: int = Field(
            validation_alias=AliasChoices("gamma", AliasPath("alt", "delta"))
        )
        items: list[_Leaf] = Field(default_factory=list)
        mapping: dict[int, _Leaf] = Field(default_factory=dict)
        branch: Union[_BranchA, _BranchB] | None = None  # noqa: UP007

    cl_spec = checks.schema("p", _ComplexLocModel)
    cl_res = cl_spec.evaluate(
        {
            "alpha": -1,
            "nested": {"beta": "bad"},
            "gamma": "bad",
            "items": [{"x": "bad"}],
            "mapping": {"not_an_int": {"x": "bad"}},
            "branch": {"kind": "a", "x": "bad"},
        }
    )
    assert cl_res.status == "fail"
    assert any("items.0.x:" in d for d in cl_res.details)
    assert any("mapping.<key>.x:" in d for d in cl_res.details)
    assert any("[key]" in d for d in cl_res.details)
    assert any("_BranchA" in d for d in cl_res.details)

    class _ListModel(BaseModel):
        nums: list[int]

    cap_res = checks.schema("p", _ListModel).evaluate({"nums": ["x"] * 120})
    assert cap_res.status == "fail"
    assert cap_res.rules == ["int_parsing"]
    assert len(cap_res.details) == 101
    assert cap_res.details[-1] == "... (+20 more)"


def test_schema_nested_fingerprint_cache_invalidation_and_cycles(
    test_session, monkeypatch
) -> None:
    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)
    monkeypatch.delenv("DATACHAIN_IGNORE_CHECKPOINTS", raising=False)

    def _make_parent(*, strict: bool) -> type[BaseModel]:
        class _Child(BaseModel):
            model_config = ConfigDict(strict=strict)
            age: int

        class _Parent(BaseModel):
            user: _Child

        return _Parent

    parent_loose = _make_parent(strict=False)
    parent_strict = _make_parent(strict=True)
    assert (
        checks.schema("payload", parent_loose).identity()
        != checks.schema("payload", parent_strict).identity()
    )

    dc.read_values(
        payload=['{"user": {"age": "15"}}'],
        session=test_session,
    ).save("nested_schema_src")

    reset_session_job_state()
    dc.read_dataset("nested_schema_src", session=test_session).map(
        ok=checks.schema("payload", parent_loose)
    ).save("cachetest")
    first = cast(
        "Check", dc.read_dataset("cachetest", session=test_session).to_values("ok")[0]
    )
    assert first.status == "pass"

    # Switching only the nested model to strict=True must invalidate the checkpoint.
    reset_session_job_state()
    dc.read_dataset("nested_schema_src", session=test_session).map(
        ok=checks.schema("payload", parent_strict)
    ).save("cachetest")
    second = cast(
        "Check", dc.read_dataset("cachetest", session=test_session).to_values("ok")[0]
    )
    assert second.status == "fail"
    assert "int_type" in second.rules

    # Nested models inside list, dict, Optional/Union, tuple, and Annotated validators.
    def _make_container_parent(
        *,
        strict: bool,
        min_v: int,
        annotated_fn,
    ) -> type[BaseModel]:
        class _Item(BaseModel):
            model_config = ConfigDict(strict=strict)
            x: Annotated[int, AfterValidator(annotated_fn)]

            @field_validator("x")
            @classmethod
            def _chk(cls, v: int) -> int:
                if v < min_v:
                    raise ValueError("too small")
                return v

        class _Wrap(BaseModel):
            items: list[_Item]
            by_key: dict[str, _Item]
            opt: _Item | None = None
            pair: tuple[_Item, int]
            tagged: list[Annotated[int, AfterValidator(annotated_fn)]] = Field(
                default_factory=list
            )

        return _Wrap

    def _pos_a(v: int) -> int:
        if v < 0:
            raise ValueError("neg")
        return v

    def _pos_b(v: int) -> int:
        if v < 5:
            raise ValueError("small")
        return v

    base_wrap = _make_container_parent(strict=False, min_v=0, annotated_fn=_pos_a)
    assert (
        checks.schema("p", base_wrap).identity()
        == checks.schema("p", base_wrap).identity()
    )
    assert (
        checks.schema("p", base_wrap).identity()
        != checks.schema(
            "p", _make_container_parent(strict=True, min_v=0, annotated_fn=_pos_a)
        ).identity()
    )
    assert (
        checks.schema("p", base_wrap).identity()
        != checks.schema(
            "p", _make_container_parent(strict=False, min_v=0, annotated_fn=_pos_b)
        ).identity()
    )

    # Nested @field_validator body change also invalidates the fingerprint.
    class _NestedValA(BaseModel):
        n: int

        @field_validator("n")
        @classmethod
        def _chk(cls, v: int) -> int:
            if v < 0:
                raise ValueError("neg")
            return v

    class _NestedValB(BaseModel):
        n: int

        @field_validator("n")
        @classmethod
        def _chk(cls, v: int) -> int:
            if v < 100:
                raise ValueError("small")
            return v

    class _OuterValA(BaseModel):
        items: list[_NestedValA]

    class _OuterValB(BaseModel):
        items: list[_NestedValB]

    assert (
        checks.schema("p", _OuterValA).identity()
        != checks.schema("p", _OuterValB).identity()
    )


def test_schema_fingerprint_tracks_annotated_callables_and_generics() -> None:
    from typing import Generic, TypeVar

    _T = TypeVar("_T")

    class _MinCheck:
        def __init__(self, lo: int) -> None:
            self.lo = lo

        def __call__(self, v: int) -> int:
            if v < self.lo:
                raise ValueError("too low")
            return v

    class _GenBox(BaseModel, Generic[_T]):
        item: _T

    class _InnerA(BaseModel):
        model_config = ConfigDict(strict=False)
        n: int

    class _InnerB(BaseModel):
        model_config = ConfigDict(strict=True)
        n: int

    class _MetaA(BaseModel):
        lam: Annotated[int, AfterValidator(lambda v: v + 1)]
        obj: Annotated[int, AfterValidator(_MinCheck(1))]
        fld: Annotated[int, Field(ge=0)] = 0
        box: _GenBox[_InnerA]

    class _MetaB(BaseModel):
        lam: Annotated[int, AfterValidator(lambda v: v + 2)]
        obj: Annotated[int, AfterValidator(_MinCheck(9))]
        fld: Annotated[int, Field(ge=5)] = 5
        box: _GenBox[_InnerB]

    assert (
        checks.schema("p", _MetaA).identity() != checks.schema("p", _MetaB).identity()
    )

    # Cyclic / self-referential model must not infinite-loop and remains deterministic.
    class _CyclicNode(BaseModel):
        value: int
        child: Optional["_CyclicNode"] = None
        children: list["_CyclicNode"] = Field(default_factory=list)

    _CyclicNode.model_rebuild(_types_namespace={"_CyclicNode": _CyclicNode})
    cyc_spec = checks.schema("p", _CyclicNode)
    assert cyc_spec.identity() == checks.schema("p", _CyclicNode).identity()
    assert (
        cyc_spec.evaluate(
            {"value": 1, "child": {"value": 2, "children": [{"value": 3}]}}
        ).status
        == "pass"
    )
    assert cyc_spec.evaluate({"value": 1, "child": {"value": "bad"}}).status == "fail"


# ---------------------------------------------------------------------------
# checks.media()
# ---------------------------------------------------------------------------


def test_media_images_wav_mismatch_empty_and_text(tmp_path: Path) -> None:
    # Valid & truncated PNG and JPEG.
    for ext, fmt in ((".png", "PNG"), (".jpg", "JPEG")):
        raw = _image_bytes(fmt)
        valid_f = _file(tmp_path, f"good{ext}", raw)
        assert checks.media("file", mode="header").evaluate(valid_f).status == "pass"
        assert checks.media("file", mode="decode").evaluate(valid_f).status == "pass"

        trunc_f = _file(tmp_path, f"trunc{ext}", raw[: len(raw) // 2])
        res = checks.media("file", mode="decode").evaluate(trunc_f)
        assert res.status == "fail" and res.rules == ["corrupt_image"]

    # HTML / PNG saved as .jpg -> extension_mismatch.
    html_jpg = _file(tmp_path, "error.jpg", b"<!DOCTYPE html><html>404</html>")
    m1 = checks.media().evaluate(html_jpg)
    assert (m1.status, m1.rules, m1.details) == (
        "fail",
        ["extension_mismatch"],
        ["expected jpeg, got html"],
    )
    png_as_jpg = _file(tmp_path, "wrong.jpg", _image_bytes("PNG"))
    m2 = checks.media().evaluate(png_as_jpg)
    assert (m2.status, m2.rules, m2.details) == (
        "fail",
        ["extension_mismatch"],
        ["expected jpeg, got png"],
    )

    # Empty / too small file.
    empty_f = _file(tmp_path, "empty.jpg", b"")
    e_res = checks.media().evaluate(empty_f)
    assert (e_res.status, e_res.rules, e_res.details) == (
        "fail",
        ["empty_file"],
        ["size 0 < 1"],
    )
    tiny_f = _file(tmp_path, "tiny.txt", b"hi")
    t_res = checks.media(min_size=10).evaluate(tiny_f)
    assert (t_res.status, t_res.rules, t_res.details) == (
        "fail",
        ["empty_file"],
        ["size 2 < 10"],
    )

    # Valid & truncated WAV (stdlib wave).
    wav_raw = _wav_bytes(200)
    wav_ok = _file(tmp_path, "ok.wav", wav_raw)
    assert checks.media(mode="header").evaluate(wav_ok).status == "pass"
    assert checks.media(mode="decode").evaluate(wav_ok).status == "pass"

    wav_trunc = _file(tmp_path, "trunc.wav", wav_raw[:-80])
    wt_res = checks.media(mode="decode").evaluate(wav_trunc)
    assert wt_res.status == "fail" and wt_res.rules == ["corrupt_audio"]

    # JSON / JSONL / UTF-8 text (including multi-byte char across 4096 boundary).
    ok_json = _file(tmp_path, "ok.json", '{"a": 1}')
    bad_json = _file(tmp_path, "bad.json", '{"a": }')
    assert checks.media(mode="decode").evaluate(ok_json).status == "pass"
    bj = checks.media(mode="decode").evaluate(bad_json)
    assert bj.status == "fail" and bj.rules == ["invalid_json"]

    ok_jsonl = _file(tmp_path, "ok.jsonl", '{"a": 1}\n\n{"b": 2}\n')
    bad_jsonl = _file(tmp_path, "bad.jsonl", '{"a": 1}\n{bad}\n')
    assert checks.media(mode="decode").evaluate(ok_jsonl).status == "pass"
    bjl = checks.media(mode="decode").evaluate(bad_jsonl)
    assert bjl.status == "fail" and bjl.rules == ["invalid_json"]
    assert bjl.details[0].startswith("line 2:")

    # Multi-byte UTF-8 character straddling byte 4096 must pass header mode.
    utf8_boundary = _file(tmp_path, "utf8.txt", (b"a" * 4095) + "é".encode() + b"tail")
    assert checks.media(mode="header").evaluate(utf8_boundary).status == "pass"
    assert checks.media(mode="decode").evaluate(utf8_boundary).status == "pass"

    bad_utf8 = _file(tmp_path, "bad.txt", b"hello \xff\xfe world")
    bad_utf8_res = checks.media(mode="header").evaluate(bad_utf8)
    assert bad_utf8_res.status == "fail" and bad_utf8_res.rules == ["invalid_utf8"]

    # Unrecognized / unsupported file formats return unsupported_format (not pass).
    for fname, data, expected_ext in (
        ("doc.pdf", b"%PDF-1.7\n%body", ".pdf"),
        ("blob.bin", b"\x00\x01\x02\x03", ".bin"),
        ("icon_plain.svg", b"<svg></svg>", ".svg"),
        ("README", b"no extension here", "unknown"),
    ):
        u_res = checks.media(mode="header").evaluate(_file(tmp_path, fname, data))
        assert u_res.status == "error"
        assert u_res.error == f"unsupported_format: {expected_ext}"

    # Disguised HTML saved as .pdf still fails extension_mismatch before unsupported.
    fake_pdf = _file(tmp_path, "fake.pdf", b"<!DOCTYPE html><html>404</html>")
    fp_res = checks.media(mode="header").evaluate(fake_pdf)
    assert (fp_res.status, fp_res.rules, fp_res.details) == (
        "fail",
        ["extension_mismatch"],
        ["expected pdf, got html"],
    )


def test_media_video_mock_missing_deps_io_errors_and_chain(
    test_session, tmp_path: Path, monkeypatch
) -> None:
    # Mocked corrupt video -> corrupt_video (not crash).
    mp4_header = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
    vid_file = _file(tmp_path, "clip.mp4", mp4_header)

    class _FakeAvError(Exception):
        pass

    def _fail_av_open(*_a, **_kw):
        raise _FakeAvError("moov missing")

    fake_av = types.SimpleNamespace(open=_fail_av_open)
    monkeypatch.setitem(sys.modules, "av", fake_av)
    v_res = checks.media(mode="header").evaluate(vid_file)
    assert v_res.status == "fail" and v_res.rules == ["corrupt_video"]

    # Missing dependency handling (Pillow, av, soundfile).
    real_import = builtins.__import__

    def _block_import(blocked: set[str]):
        def _imp(name: str, *args, **kwargs):
            if name.split(".", maxsplit=1)[0] in blocked:
                raise ImportError(f"blocked {name}")
            return real_import(name, *args, **kwargs)

        return _imp

    monkeypatch.delitem(sys.modules, "av", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_import({"av"}))
    miss_av = checks.media().evaluate(vid_file)
    assert miss_av.status == "error" and miss_av.error == "missing_dependency: av"

    flac_file = _file(tmp_path, "sound.flac", b"fLaC" + b"\x00" * 64)
    monkeypatch.setattr(builtins, "__import__", _block_import({"soundfile", "av"}))
    miss_sf = checks.media().evaluate(flac_file)
    assert (
        miss_sf.status == "error" and miss_sf.error == "missing_dependency: soundfile"
    )

    png_file = _file(tmp_path, "ok.png", _image_bytes("PNG"))
    monkeypatch.setattr(builtins, "__import__", _block_import({"PIL"}))
    miss_pil = checks.media().evaluate(png_file)
    assert miss_pil.status == "error" and miss_pil.error == "missing_dependency: Pillow"
    monkeypatch.setattr(builtins, "__import__", real_import)

    # Storage I/O error during Pillow decode returns read_error, not corrupt_image.
    raw_png = _image_bytes("PNG")

    class _MidFailBinaryStream:
        def __init__(self) -> None:
            self._buf = io.BytesIO(raw_png)
            self._pos_calls = 0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def seekable(self) -> bool:
            return True

        def seek(self, off: int, whence: int = 0) -> int:
            return self._buf.seek(off, whence)

        def tell(self) -> int:
            return self._buf.tell()

        def read(self, n: int = -1) -> bytes:
            self._pos_calls += 1
            # Succeed for initial header sniff (calls 1..2), then fail during decode.
            if self._pos_calls >= 3:
                raise OSError("S3 stream reset")
            return self._buf.read(n)

    monkeypatch.setattr(dc.File, "open", lambda *_a, **_kw: _MidFailBinaryStream())
    io_res = checks.media(mode="decode").evaluate(png_file)
    assert (io_res.status, io_res.rules, io_res.error) == (
        "error",
        [],
        "read_error: OSError",
    )
    monkeypatch.undo()

    # Non-File, None, invalid args, checkpoint identity.
    assert checks.media().evaluate(None).status == "error"
    bad_type = checks.media().evaluate("not a file")
    assert bad_type.status == "error" and "invalid_input" in (bad_type.error or "")

    with pytest.raises(ValueError, match="mode"):
        checks.media(mode="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="min_size"):
        checks.media(min_size=True)
    with pytest.raises(ValueError, match="min_size"):
        checks.media(min_size=-1)

    assert (
        checks.media(mode="header").identity() != checks.media(mode="decode").identity()
    )
    assert checks.media(min_size=1).identity() != checks.media(min_size=10).identity()

    # End-to-end chain .map() over storage files.
    media_dir = tmp_path / "media_chain"
    media_dir.mkdir()
    (media_dir / "good.png").write_bytes(_image_bytes("PNG"))
    (media_dir / "bad.jpg").write_bytes(b"<html>404</html>")
    checked = (
        dc.read_storage(media_dir.as_uri(), session=test_session)
        .settings(prefetch=0)
        .map(ok=checks.media("file", mode="decode"))
    )
    rows = cast("list[tuple[dc.File, Check]]", list(checked.to_iter("file", "ok")))
    by_name = {f.name: c for f, c in rows}
    assert by_name["good.png"].status == "pass"
    assert by_name["bad.jpg"].rules == ["extension_mismatch"]


def test_media_tiff_gif_json_and_determinism(tmp_path: Path, monkeypatch) -> None:
    # TIFF (exercises _TrackedStream.readline()).
    tiff_f = _file(tmp_path, "sample.tiff", _image_bytes("TIFF"))
    assert checks.media(mode="header").evaluate(tiff_f).status == "pass"
    assert checks.media(mode="decode").evaluate(tiff_f).status == "pass"

    # Multi-frame GIF decode: valid 2-frame GIF passes; frame-2 failure caught.
    gif_buf = io.BytesIO()
    f1 = Image.new("RGB", (32, 32), color=(255, 0, 0))
    f2 = Image.new("RGB", (32, 32), color=(0, 255, 0))
    f1.save(gif_buf, format="GIF", save_all=True, append_images=[f2])
    gif_raw = gif_buf.getvalue()
    gif_ok = _file(tmp_path, "anim.gif", gif_raw)
    assert checks.media(mode="decode").evaluate(gif_ok).status == "pass"
    gif_trunc = _file(tmp_path, "anim_trunc.gif", gif_raw[: len(gif_raw) - 20])
    assert checks.media(mode="header").evaluate(gif_trunc).status == "pass"
    gif_bad = checks.media(mode="decode").evaluate(gif_trunc)
    assert gif_bad.status == "fail" and gif_bad.rules == ["corrupt_image"]

    # JSON / JSONL: 5000-digit int passes, NaN/Infinity rejected, UTF-8 BOM passes.
    big_int_json = _file(tmp_path, "big.json", '{"n": ' + ("9" * 5000) + "}")
    assert checks.media(mode="decode").evaluate(big_int_json).status == "pass"
    big_int_jsonl = _file(tmp_path, "big.jsonl", '{"n": ' + ("9" * 5000) + "}\n")
    assert checks.media(mode="decode").evaluate(big_int_jsonl).status == "pass"

    for bad_const in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
        bf = _file(tmp_path, "nan.json", bad_const)
        r = checks.media(mode="decode").evaluate(bf)
        assert r.status == "fail" and r.rules == ["invalid_json"]
        bjl = _file(tmp_path, "nan.jsonl", bad_const + "\n")
        rjl = checks.media(mode="decode").evaluate(bjl)
        assert rjl.status == "fail" and rjl.rules == ["invalid_json"]

    bom_json = _file(tmp_path, "bom.json", b'\xef\xbb\xbf{"ok": true}')
    assert checks.media(mode="decode").evaluate(bom_json).status == "pass"
    bom_jsonl = _file(tmp_path, "bom.jsonl", b'\xef\xbb\xbf{"ok": true}\n')
    assert checks.media(mode="decode").evaluate(bom_jsonl).status == "pass"

    # Deterministic details: repeated checks on identical corrupt image match
    # byte-for-byte with no 0x... object memory addresses.
    corrupt_png = _file(tmp_path, "corrupt.png", b"\x89PNG\r\n\x1a\n" + b"junk" * 10)
    r1 = checks.media(mode="decode").evaluate(corrupt_png)
    r2 = checks.media(mode="decode").evaluate(corrupt_png)
    assert r1.status == "fail" and r1.rules == ["corrupt_image"]
    assert r1.details == r2.details
    assert not any("0x" in d for d in r1.details)

    # Unsupported image format (.svg on ImageFile) & DecompressionBombError.
    svg_path = tmp_path / "icon.svg"
    svg_path.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>')
    svg_res = checks.media(mode="header").evaluate(dc.ImageFile.at(svg_path))
    assert svg_res.status == "error" and svg_res.error == "unsupported_format: .svg"

    def _raise_bomb(*_a, **_kw):
        raise Image.DecompressionBombError("Image size exceeds limit")

    png_f = _file(tmp_path, "bomb.png", _image_bytes("PNG"))
    monkeypatch.setattr(Image, "open", _raise_bomb)
    bomb_res = checks.media(mode="header").evaluate(png_f)
    assert bomb_res.status == "error"
    assert (bomb_res.error or "").startswith("decompression_bomb:")


def test_media_audio_fallbacks_nonseekable_and_full_decode(
    tmp_path: Path, monkeypatch
) -> None:
    import av
    import numpy as np
    import soundfile as sf

    samples = np.linspace(-0.5, 0.5, 800, dtype=np.float32)

    # IEEE float WAV (format 3): wave raises wave.Error, falls back to soundfile.
    float_wav_buf = io.BytesIO()
    sf.write(float_wav_buf, samples, 8000, format="WAV", subtype="FLOAT")
    float_wav_f = _file(tmp_path, "float32.wav", float_wav_buf.getvalue())
    assert checks.media(mode="header").evaluate(float_wav_f).status == "pass"
    assert checks.media(mode="decode").evaluate(float_wav_f).status == "pass"

    # Non-seekable FLAC & OGG streams spool cleanly and pass.
    class _NonSeekableBytes:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def seekable(self) -> bool:
            return False

        def readable(self) -> bool:
            return True

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

    for ext, fmt in ((".flac", "FLAC"), (".ogg", "OGG")):
        abuf = io.BytesIO()
        sf.write(abuf, samples, 8000, format=fmt)
        raw_audio = abuf.getvalue()
        af = _file(tmp_path, f"stream{ext}", raw_audio)
        monkeypatch.setattr(
            dc.File, "open", lambda *_a, _d=raw_audio, **_kw: _NonSeekableBytes(_d)
        )
        assert checks.media(mode="header").evaluate(af).status == "pass"
        assert checks.media(mode="decode").evaluate(af).status == "pass"
    monkeypatch.undo()

    # ID3v2-tagged FLAC is not misidentified as mp3 extension_mismatch.
    flac_buf = io.BytesIO()
    sf.write(flac_buf, samples, 8000, format="FLAC")
    flac_raw = flac_buf.getvalue()
    id3_header = b"ID3\x03\x00\x00\x00\x00\x00\x00"
    id3_flac = _file(tmp_path, "tagged.flac", id3_header + flac_raw)
    id3_res = checks.media(mode="header").evaluate(id3_flac)
    assert "extension_mismatch" not in id3_res.rules

    # AudioFile with .mp4 routes to audio probe (not video).
    mp4_audio_path = tmp_path / "audio_only.mp4"
    with av.open(str(mp4_audio_path), mode="w", format="mp4") as out:
        astream = out.add_stream("aac", rate=16000)
        frame = av.AudioFrame.from_ndarray(
            np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono"
        )
        frame.sample_rate = 16000
        for pkt in astream.encode(frame):
            out.mux(pkt)
        for pkt in astream.encode(None):
            out.mux(pkt)
    af_mp4 = dc.AudioFile.at(mp4_audio_path)
    assert checks.media(mode="header").evaluate(af_mp4).status == "pass"
    assert checks.media(mode="decode").evaluate(af_mp4).status == "pass"


def test_media_decode_exhaustion_and_decoder_fallbacks(
    tmp_path: Path, monkeypatch
) -> None:
    import numpy as np
    import soundfile as sf

    samples = np.linspace(-0.5, 0.5, 800, dtype=np.float32)
    flac_buf = io.BytesIO()
    sf.write(flac_buf, samples, 8000, format="FLAC")
    flac_raw = flac_buf.getvalue()

    # Full mode="decode" exhaustion catches corruption on frame 2 (video & audio).
    class _FakeContainer:
        def __init__(self, kind: str) -> None:
            self.streams = [
                types.SimpleNamespace(
                    type=kind,
                    codec_context=types.SimpleNamespace(
                        width=16, height=16, sample_rate=8000, channels=1
                    ),
                )
            ]

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def decode(self, **_kw):
            yield types.SimpleNamespace(samples=100)
            raise RuntimeError("corrupt frame 2 at 0xdeadbeef")

    vid_av = types.SimpleNamespace(open=lambda *_a, **_kw: _FakeContainer("video"))
    monkeypatch.setitem(sys.modules, "av", vid_av)
    mp4_stub = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    vid_f = _file(tmp_path, "two_frames.mp4", mp4_stub)
    vid_res = checks.media(mode="decode").evaluate(vid_f)
    assert vid_res.status == "fail" and vid_res.rules == ["corrupt_video"]
    assert not any("0xdeadbeef" in d for d in vid_res.details)

    aud_av = types.SimpleNamespace(open=lambda *_a, **_kw: _FakeContainer("audio"))
    monkeypatch.setitem(sys.modules, "av", aud_av)
    af_mp4 = dc.AudioFile.at(tmp_path / "two_frames.mp4")
    aud_res = checks.media(mode="decode").evaluate(af_mp4)
    assert aud_res.status == "fail" and aud_res.rules == ["corrupt_audio"]
    assert not any("0xdeadbeef" in d for d in aud_res.details)
    monkeypatch.undo()

    # soundfile OSError on import (missing libsndfile) falls back to av.
    real_import = builtins.__import__

    def _oserror_soundfile(name: str, *args, **kwargs):
        if name.split(".", maxsplit=1)[0] == "soundfile":
            raise OSError("cannot load library libsndfile")
        return real_import(name, *args, **kwargs)

    flac_ok = _file(tmp_path, "fb.flac", flac_raw)
    monkeypatch.delitem(sys.modules, "soundfile", raising=False)
    monkeypatch.setattr(builtins, "__import__", _oserror_soundfile)
    assert checks.media(mode="decode").evaluate(flac_ok).status == "pass"
    monkeypatch.undo()

    # soundfile format error (when io_error is None) rewinds and falls back to av.
    class _FailingSF:
        def __init__(self, *_a, **_kw) -> None:
            raise RuntimeError("unsupported format")

    monkeypatch.setitem(
        sys.modules, "soundfile", types.SimpleNamespace(SoundFile=_FailingSF)
    )
    assert checks.media(mode="decode").evaluate(flac_ok).status == "pass"
    monkeypatch.undo()

    # Non-seekable stream mid-spool storage error returns read_error (not corrupt).
    class _MidFailNonSeekable:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self._calls = 0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def seekable(self) -> bool:
            return False

        def readable(self) -> bool:
            return True

        def read(self, n: int = -1) -> bytes:
            self._calls += 1
            if self._calls == 1:
                return self._data[:64]
            raise OSError("network dropped mid-spool")

    monkeypatch.setattr(
        dc.File,
        "open",
        lambda *_a, _d=flac_raw, **_kw: _MidFailNonSeekable(_d),
    )
    spool_err = checks.media(mode="header").evaluate(flac_ok)
    assert (spool_err.status, spool_err.rules, spool_err.error) == (
        "error",
        [],
        "read_error: OSError",
    )


def test_media_magic_and_stream_branches(tmp_path: Path, monkeypatch) -> None:
    from datachain.checks import validation

    # Magic detection: WEBP, AVI, BMP, MKV, WEBM, empty, unknown RIFF, invalid ID3v2.
    assert validation._detect_magic(b"") is None
    assert validation._detect_magic(b"RIFF\x00\x00\x00\x00WEBP") == "webp"
    assert validation._detect_magic(b"RIFF\x00\x00\x00\x00AVI ") == "avi"
    assert validation._detect_magic(b"RIFF\x00\x00\x00\x00XXXX") is None
    assert validation._detect_magic(b"BM\x00\x00\x00\x00\x00\x00\x00\x00xxxx") == "bmp"
    assert validation._detect_magic(b"\x1a\x45\xdf\xa3" + b"\x00" * 10) == "mkv"
    assert validation._detect_magic(b"\x1a\x45\xdf\xa3webm" + b"\x00" * 10) == "webm"
    assert validation._detect_magic(b"ID3\x03\x00\x00\xff\x00\x00\x00") == "id3"
    assert validation._detect_magic(b"ID3\x03\x00\x10\x00\x00\x00\x00") == "id3"

    # Non-seekable stream with min_size > 4096 and _PrefixStream read branches.
    raw_txt = b"a" * 5000 + b"\xff\xfe"

    class _NonSeek:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def seekable(self) -> bool:
            return False

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

    txt_f = _file(tmp_path, "big_bad.txt", raw_txt)
    monkeypatch.setattr(dc.File, "open", lambda *_a, **_kw: _NonSeek(raw_txt))
    t_res = checks.media(mode="decode", min_size=4500).evaluate(txt_f)
    assert t_res.status == "fail" and t_res.rules == ["invalid_utf8"]

    # Non-seekable short file fails min_size cleanly.
    monkeypatch.setattr(dc.File, "open", lambda *_a, **_kw: _NonSeek(b"short"))
    s_res = checks.media(mode="header", min_size=5000).evaluate(txt_f)
    assert s_res.status == "fail" and s_res.rules == ["empty_file"]
    monkeypatch.undo()

    # _PrefixStream full read and sub-prefix read.
    ps = validation._PrefixStream(b"hello", validation._TrackedStream(io.BytesIO(b"!")))
    assert ps.read(2) == b"he"
    assert ps.read(-1) == b"llo!"

    # JSONL invalid UTF-8 and trailing bad JSON line (without final newline).
    bad_utf8_jl = _file(tmp_path, "u.jsonl", b'{"a":1}\n\xff\xfe\n')
    assert checks.media(mode="decode").evaluate(bad_utf8_jl).rules == ["invalid_utf8"]
    bad_tail_jl = _file(tmp_path, "tail.jsonl", b'{"a":1}\n{broken}')
    tail_res = checks.media(mode="decode").evaluate(bad_tail_jl)
    assert tail_res.status == "fail" and tail_res.rules == ["invalid_json"]
    assert tail_res.details[0].startswith("line 2:")


def test_media_probe_error_branches(tmp_path: Path, monkeypatch) -> None:
    # Video & audio probe edge errors: no stream, invalid metadata, 0 frames.
    class _EmptyContainer:
        def __init__(self, streams) -> None:
            self.streams = streams

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def decode(self, **_kw):
            return iter(())

    mp4_stub = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    vid_f = _file(tmp_path, "v.mp4", mp4_stub)
    af_mp4 = dc.AudioFile.at(tmp_path / "v.mp4")
    probe_cases = [
        (vid_f, [], "corrupt_video", "no video stream"),
        (
            vid_f,
            [
                types.SimpleNamespace(
                    type="video",
                    codec_context=types.SimpleNamespace(width=0, height=0),
                )
            ],
            "corrupt_video",
            "invalid video dimensions",
        ),
        (
            vid_f,
            [
                types.SimpleNamespace(
                    type="video",
                    codec_context=types.SimpleNamespace(width=16, height=16),
                )
            ],
            "corrupt_video",
            "no decodable video frames",
        ),
        (af_mp4, [], "corrupt_audio", "no audio stream"),
        (
            af_mp4,
            [
                types.SimpleNamespace(
                    type="audio",
                    codec_context=types.SimpleNamespace(sample_rate=0, channels=0),
                )
            ],
            "corrupt_audio",
            "invalid audio stream metadata",
        ),
        (
            af_mp4,
            [
                types.SimpleNamespace(
                    type="audio",
                    codec_context=types.SimpleNamespace(sample_rate=8000, channels=1),
                )
            ],
            "corrupt_audio",
            "no decodable audio frames",
        ),
    ]
    for target_file, streams, expected_rule, expected_detail in probe_cases:
        monkeypatch.setitem(
            sys.modules,
            "av",
            types.SimpleNamespace(
                open=lambda *_a, _s=streams, **_kw: _EmptyContainer(_s)
            ),
        )
        res = checks.media(mode="decode").evaluate(target_file)
        assert (res.status, res.rules, res.details) == (
            "fail",
            [expected_rule],
            [expected_detail],
        )
    monkeypatch.undo()

    # SoundFile invalid metadata & 0 decodable frames.
    class _ZeroSF:
        def __init__(self, frames: int) -> None:
            self.channels = 1
            self.samplerate = 8000
            self.frames = frames

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def blocks(self, **_kw):
            return iter(())

    flac_f = _file(tmp_path, "empty.flac", b"fLaC" + b"\x00" * 32)
    monkeypatch.setitem(sys.modules, "av", None)
    for frames in (0, 10):
        monkeypatch.setitem(
            sys.modules,
            "soundfile",
            types.SimpleNamespace(SoundFile=lambda *_a, _f=frames, **_kw: _ZeroSF(_f)),
        )
        sres = checks.media(mode="decode").evaluate(flac_f)
        assert sres.status == "fail" and sres.rules == ["corrupt_audio"]
    monkeypatch.undo()


def test_media_stream_io_error_branches(tmp_path: Path, monkeypatch) -> None:
    # Open error, seek error, and close error merging (pass vs fail).
    open_err = checks.media().evaluate(dc.File.at(tmp_path / "missing.png"))
    assert open_err.status == "error" and (open_err.error or "").startswith(
        "read_error:"
    )

    class _FaultyStream:
        def __init__(
            self, data: bytes, *, fail_seek: bool = False, fail_close: bool = False
        ) -> None:
            self._buf = io.BytesIO(data)
            self._fail_seek = fail_seek
            self._fail_close = fail_close

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc) -> None:
            if self._fail_close:
                raise OSError("close failed")

        def seekable(self) -> bool:
            return True

        def seek(self, off: int, whence: int = 0) -> int:
            if self._fail_seek:
                raise OSError("seek failed")
            return self._buf.seek(off, whence)

        def tell(self) -> int:
            return self._buf.tell()

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

    png_bytes = _image_bytes("PNG")
    png_f = _file(tmp_path, "ok2.png", png_bytes)
    monkeypatch.setattr(
        dc.File, "open", lambda *_a, **_kw: _FaultyStream(png_bytes, fail_seek=True)
    )
    seek_err = checks.media().evaluate(png_f)
    assert seek_err.status == "error" and seek_err.error == "read_error: OSError"

    # Close error on clean file -> status="error"; on failed file -> preserves failure.
    monkeypatch.setattr(
        dc.File, "open", lambda *_a, **_kw: _FaultyStream(png_bytes, fail_close=True)
    )
    cf_ok = checks.media().evaluate(png_f)
    assert cf_ok.status == "error" and cf_ok.error == "read_error: OSError"

    bad_jpg = _file(tmp_path, "bad_close.jpg", b"<html>404</html>")
    monkeypatch.setattr(
        dc.File,
        "open",
        lambda *_a, **_kw: _FaultyStream(b"<html>404</html>", fail_close=True),
    )
    cf_fail = checks.media().evaluate(bad_jpg)
    assert (cf_fail.status, cf_fail.rules, cf_fail.error) == (
        "fail",
        ["extension_mismatch"],
        "read_error: OSError",
    )
    monkeypatch.undo()


def test_pii_boundary_and_format_false_positives() -> None:
    # Real-world boundary/format lookalikes that must not trigger PII false positives.
    clean_samples = [
        r'escaped \"\\@acme.com" and foo..bar@acme.com and .alice@acme.com',
        "glued card ID4532-0151-1283-0366 and 9-4532-0151-1283-0366",
        "bad iban separator DE89-3704-0044-0532-0130-00",
        "glued ssn A123-45-6789 and 123-45-6789X",
        "version/oid host8.8.8.8 and 8.8.8.8X and 8.8.8.8.1",
        "short/non-digit phone tail +1 234 567 abc",
    ]
    pii_check = checks.pii("text")
    for sample in clean_samples:
        assert pii_check.evaluate(sample) == checks.Check(status="pass"), sample


def test_media_non_seekable_streaming_zero_wav_and_io_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Stream:
        def __init__(
            self,
            data: bytes,
            *,
            seekable: bool = False,
            fail_on: str | None = None,
            fail_read_after: int | None = None,
        ) -> None:
            self._buf = io.BytesIO(data)
            self._seekable = seekable
            self._fail_on = fail_on
            self._fail_read_after = fail_read_after
            self._reads = 0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def seekable(self) -> bool:
            if self._fail_on == "seekable":
                raise OSError("seekable broken")
            return self._seekable

        def read(self, n: int = -1) -> bytes:
            self._reads += 1
            if self._fail_on == "read" or (
                self._fail_read_after is not None
                and self._reads > self._fail_read_after
            ):
                raise OSError("mid-read failed")
            return self._buf.read(n)

        def readline(self, n: int = -1) -> bytes:
            if self._fail_on == "readline":
                raise OSError("readline failed")
            return self._buf.readline(n)

        def seek(self, off: int, whence: int = 0) -> int:
            if self._fail_on == "seek":
                raise OSError("seek failed")
            return self._buf.seek(off, whence)

        def tell(self) -> int:
            if self._fail_on == "tell":
                raise OSError("tell failed")
            return self._buf.tell()

    # Large PNG (> 512 header sniff bytes) over non-seekable stream:
    # passes min_size=1 (peek branch) and min_size=600, fails min_size > len(data).
    big_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(80, 140, 220)).save(
        big_buf, format="PNG", compress_level=0
    )
    big_png = big_buf.getvalue()
    assert len(big_png) > 520
    big_f = _file(tmp_path, "stream.png", big_png)
    with monkeypatch.context() as mp:
        mp.setattr(dc.File, "open", lambda *_a, **_kw: _Stream(big_png, seekable=False))
        assert checks.media(min_size=1).evaluate(big_f) == checks.Check(status="pass")
        assert checks.media(min_size=600).evaluate(big_f) == checks.Check(status="pass")
        too_small = checks.media(min_size=len(big_png) + 100).evaluate(big_f)
        assert too_small.status == "fail" and too_small.rules == ["empty_file"]

    # Zero-frame WAV header -> corrupt_audio (never passes silently).
    zero_wav_buf = io.BytesIO()
    with wave.open(zero_wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"")
    zero_wav = _file(tmp_path, "empty_frames.wav", zero_wav_buf.getvalue())
    wav_res = checks.media().evaluate(zero_wav)
    assert wav_res.status == "fail" and wav_res.rules == ["corrupt_audio"]

    # Storage I/O errors during mid-stream decode, tell(), and seekable() isolate.
    big_jsonl = (b'{"key": "value"}\n') * 60
    jsonl_f = _file(tmp_path, "log.jsonl", big_jsonl)
    with monkeypatch.context() as mp:
        mp.setattr(
            dc.File,
            "open",
            lambda *_a, **_kw: _Stream(big_jsonl, seekable=False, fail_read_after=2),
        )
        mid_err = checks.media(mode="decode").evaluate(jsonl_f)
        assert mid_err.status == "error" and mid_err.error == "read_error: OSError"

    wav_bytes = _wav_bytes()
    wav_f = _file(tmp_path, "ok_err.wav", wav_bytes)
    with monkeypatch.context() as mp:
        mp.setattr(
            dc.File,
            "open",
            lambda *_a, **_kw: _Stream(wav_bytes, seekable=True, fail_on="tell"),
        )
        tell_err = checks.media().evaluate(wav_f)
        assert tell_err.status == "error" and tell_err.error == "read_error: OSError"

    with monkeypatch.context() as mp:
        mp.setattr(
            dc.File,
            "open",
            lambda *_a, **_kw: _Stream(big_png, seekable=False, fail_on="seekable"),
        )
        assert checks.media().evaluate(big_f) == checks.Check(status="pass")


def test_media_audio_missing_deps_and_base_exception_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing optional audio deps: .m4a needs av; corrupt WAV keeps wave error.
    m4a_f = _file(tmp_path, "clip.m4a", b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 32)
    bad_wav = _file(
        tmp_path, "bad_hdr.wav", b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20
    )
    with monkeypatch.context() as mp:
        from datachain.checks import validation as chk_val

        mp.setattr(chk_val, "_try_import_av", lambda: None)
        mp.setattr(chk_val, "_try_import_soundfile", lambda: None)
        m4a_res = checks.media().evaluate(m4a_f)
        assert m4a_res.status == "error" and m4a_res.error == "missing_dependency: av"
        wav_bad = checks.media().evaluate(bad_wav)
        assert wav_bad.status == "fail" and wav_bad.rules == ["corrupt_audio"]

    # BaseException (e.g. KeyboardInterrupt) closes the file handle and propagates.
    closed_flag = False
    img_f = _file(tmp_path, "abort.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    class _AbortStream:
        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            nonlocal closed_flag
            closed_flag = True

        def read(self, _n: int = -1) -> bytes:
            raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(dc.File, "open", lambda *_a, **_kw: _AbortStream())
        with pytest.raises(KeyboardInterrupt):
            checks.media().evaluate(img_f)
    assert closed_flag is True


def test_media_deeply_nested_json_returns_invalid_json_without_crash(
    tmp_path: Path, test_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as stdlib_json

    deep = ("[" * 12000) + ("]" * 12000)
    deep_json = _file(tmp_path, "deep.json", deep)
    deep_jsonl = _file(tmp_path, "deep.jsonl", '{"ok": 1}\n' + deep + "\n")
    good_json = _file(tmp_path, "good.json", '{"ok": true}')

    # Deeply nested JSON never crashes with RecursionError on any Python version
    # (Python 3.14's non-recursive parser parses 12,000 levels cleanly).
    assert checks.media(mode="decode").evaluate(deep_json).status in {"pass", "fail"}
    assert checks.media(mode="decode").evaluate(deep_jsonl).status in {"pass", "fail"}

    real_loads = stdlib_json.loads

    def _recursion_on_deep(s: str, *args: Any, **kwargs: Any) -> Any:
        if s.strip() == deep:
            raise RecursionError("maximum recursion depth exceeded")
        return real_loads(s, *args, **kwargs)

    monkeypatch.setattr(stdlib_json, "loads", _recursion_on_deep)

    res_json = checks.media(mode="decode").evaluate(deep_json)
    assert res_json.status == "fail" and res_json.rules == ["invalid_json"]

    res_jsonl = checks.media(mode="decode").evaluate(deep_jsonl)
    assert res_jsonl.status == "fail" and res_jsonl.rules == ["invalid_json"]
    assert res_jsonl.details[0].startswith("line 2:")

    statuses = (
        dc.read_values(
            id=[1, 2, 3],
            file=[deep_json, deep_jsonl, good_json],
            session=test_session,
        )
        .map(ok=checks.media("file", mode="decode"))
        .order_by("id")
        .to_values("ok.status")
    )
    assert statuses == ["fail", "fail", "pass"]


class _CallableMinCheck:
    def __init__(self, lo: int) -> None:
        self.lo = lo

    def __call__(self, v: int) -> int:
        if v < self.lo:
            raise ValueError("too low")
        return v

    def validate(self, v: int) -> int:
        return self(v)


def _make_after_model(fn: Any) -> type[BaseModel]:
    class _Model(BaseModel):
        x: Annotated[int, AfterValidator(fn)]

    return _Model


def test_schema_fingerprint_tracks_stateful_callables_and_closures() -> None:
    import functools
    import re

    class _SlotMinCheck:
        __slots__ = ("__lo",)

        def __init__(self, lo: int) -> None:
            self.__lo = lo

        def __call__(self, v: int) -> int:
            if v < self.__lo:
                raise ValueError("too low")
            return v

    def _clamp(lo: int, v: int) -> int:
        return max(lo, v)

    def _with_tag(tag: Any, v: int, *, cfg: dict[str, int] | None = None) -> int:
        return v

    def _make_closure_model(min_v: int) -> type[BaseModel]:
        def _after(v: int) -> int:
            if v < min_v:
                raise ValueError("too low")
            return v

        class _Model(BaseModel):
            x: Annotated[int, AfterValidator(_after)]

            @field_validator("x")
            @classmethod
            def _chk(cls, v: int) -> int:
                if v < min_v:
                    raise ValueError("too small")
                return v

        return _Model

    def _make_recursive_closure(limit: int) -> type[BaseModel]:
        def _chk(v: Any) -> Any:
            if isinstance(v, list):
                return [_chk(item) for item in v]
            if v > limit:
                raise ValueError("too big")
            return v

        class _Model(BaseModel):
            x: Annotated[Any, AfterValidator(_chk)]

        return _Model

    assert (
        checks.schema("p", _make_after_model(_CallableMinCheck(1))).identity()
        == checks.schema("p", _make_after_model(_CallableMinCheck(1))).identity()
    )
    assert (
        checks.schema("p", _make_after_model(_CallableMinCheck(1))).identity()
        != checks.schema("p", _make_after_model(_CallableMinCheck(9))).identity()
    )
    assert (
        checks.schema("p", _make_after_model(_CallableMinCheck(1).validate)).identity()
        != checks.schema(
            "p", _make_after_model(_CallableMinCheck(9).validate)
        ).identity()
    )
    assert (
        checks.schema("p", _make_after_model(functools.partial(_clamp, 1))).identity()
        != checks.schema(
            "p", _make_after_model(functools.partial(_clamp, 9))
        ).identity()
    )
    assert (
        checks.schema(
            "p", _make_after_model(functools.partial(_with_tag, b"ab"))
        ).identity()
        != checks.schema(
            "p", _make_after_model(functools.partial(_with_tag, b"cd"))
        ).identity()
    )

    # Builtin methods (including bytes re.Pattern) and slotted callables succeed
    # deterministically without TypeError or uuid4() cache-busting.
    bytes_pat = re.compile(b"ab")
    assert (
        checks.schema("p", _make_after_model(bytes_pat.fullmatch)).identity()
        == checks.schema("p", _make_after_model(bytes_pat.fullmatch)).identity()
    )
    assert (
        checks.schema(
            "p", _make_after_model(re.compile(r"[a-z]+").fullmatch)
        ).identity()
        == checks.schema(
            "p", _make_after_model(re.compile(r"[a-z]+").fullmatch)
        ).identity()
    )
    assert (
        checks.schema("p", _make_after_model(lambda v, _p=bytes_pat: v)).identity()
        == checks.schema("p", _make_after_model(lambda v, _p=bytes_pat: v)).identity()
    )
    slot_a = _SlotMinCheck(1)
    assert (
        checks.schema("p", _make_after_model(slot_a)).identity()
        == checks.schema("p", _make_after_model(_SlotMinCheck(1))).identity()
    )

    assert (
        checks.schema("p", _make_closure_model(0)).identity()
        == checks.schema("p", _make_closure_model(0)).identity()
    )
    assert (
        checks.schema("p", _make_closure_model(0)).identity()
        != checks.schema("p", _make_closure_model(10)).identity()
    )
    assert (
        checks.schema("p", _make_recursive_closure(5)).identity()
        == checks.schema("p", _make_recursive_closure(5)).identity()
    )
    assert (
        checks.schema("p", _make_recursive_closure(5)).identity()
        != checks.schema("p", _make_recursive_closure(10)).identity()
    )

    # Small scalar dicts preserve insertion order; opaque objects stay deterministic.
    assert (
        checks.schema(
            "p",
            _make_after_model(functools.partial(_with_tag, 1, cfg={"a": 1, "b": 2})),
        ).identity()
        != checks.schema(
            "p",
            _make_after_model(functools.partial(_with_tag, 1, cfg={"b": 2, "a": 1})),
        ).identity()
    )
    opaque = object()
    opaque_default_model = _make_after_model(lambda v, _ref=opaque: v)
    assert (
        checks.schema("p", opaque_default_model).identity()
        == checks.schema("p", opaque_default_model).identity()
    )
    opaque_closure_model = _make_after_model(
        lambda v: v if opaque is not None else v + 1
    )
    assert (
        checks.schema("p", opaque_closure_model).identity()
        == checks.schema("p", opaque_closure_model).identity()
    )


def test_schema_stateful_callable_invalidates_checkpoint(
    test_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("datachain.query.session.is_script_run", lambda: True)
    monkeypatch.delenv("DATACHAIN_IGNORE_CHECKPOINTS", raising=False)
    dc.read_values(payload=['{"x": 5}'], session=test_session).save("mincheck_src")

    reset_session_job_state()
    dc.read_dataset("mincheck_src", session=test_session).map(
        ok=checks.schema("payload", _make_after_model(_CallableMinCheck(1)))
    ).save("mincheck_cache")
    first = cast(
        "Check",
        dc.read_dataset("mincheck_cache", session=test_session).to_values("ok")[0],
    )
    assert first.status == "pass"

    reset_session_job_state()
    dc.read_dataset("mincheck_src", session=test_session).map(
        ok=checks.schema("payload", _make_after_model(_CallableMinCheck(9)))
    ).save("mincheck_cache")
    second = cast(
        "Check",
        dc.read_dataset("mincheck_cache", session=test_session).to_values("ok")[0],
    )
    assert second.status == "fail"
