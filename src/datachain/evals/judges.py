import hashlib
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

from pydantic import BaseModel, Field

from datachain.evals.types import Score, ScoreVerdict
from datachain.lib.file import File, FileError
from datachain.lib.udf import BindContext, BoundSpec
from datachain.lib.utils import DataChainParamsError
from datachain.llm import engine
from datachain.llm.content import (
    DEFAULT_FRAMES,
    DEFAULT_MAX_EDGE,
    Text,
    _single_user_message,
    resolve_parts,
    to_text,
)
from datachain.llm.spec import (
    LLMConfigError,
    _canonical,
    _lazy_params,
    _sanitize_error,
    _snapshot,
    _validate_call_args,
    _without_secrets,
)
from datachain.llm.types import Usage, _sum_costs, _sum_tokens

if TYPE_CHECKING:
    from datachain.lib.settings import Settings

logger = logging.getLogger("datachain")

JudgeKind = Literal["pass_fail", "score"]
TruncateMode = Literal["head_tail", "tail"]
WindowAgg = Literal["any_fail", "all_pass", "min", "max"]
JUDGE_KINDS = get_args(JudgeKind)
TRUNCATE_MODES = get_args(TruncateMode)
WINDOW_AGGS = get_args(WindowAgg)


@dataclass(frozen=True)
class Windowed:
    """Windowed splitting config for `evals.judge`.

    Args:
        overlap_tokens: Token overlap between adjacent windows (`>= 0`,
            `< max_input_tokens`).
        max_windows: Max windows per row (`>= 1`). Excess inputs return
            `verdict="abstain"` when `allow_abstain=True`, else `Score.error`,
            with no LLM calls.
        agg: Window aggregation mode (defaults: `"any_fail"` for `pass_fail`,
            `"min"` for `score`):
            - `"any_fail"`: stops early only on `"fail"`; keeps scanning past
              errors or `"abstain"` so a later `"fail"` wins (else returns
              first error, then `"abstain"`).
            - `"all_pass"`: stops early on the first non-`"pass"` window
              (`"fail"`, `"abstain"`, or error).
            - `"min"` / `"max"`: takes the min/max score across windows,
              stopping early on the first error (scanning past `"abstain"` so
              a later error still takes precedence).
    """

    overlap_tokens: int = 512
    max_windows: int = 8
    agg: WindowAgg | None = None

    def __post_init__(self) -> None:
        for name, val, minimum in (
            ("overlap_tokens", self.overlap_tokens, 0),
            ("max_windows", self.max_windows, 1),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val < minimum:
                raise ValueError(f"{name} must be an int >= {minimum}, got {val!r}")
        if self.agg is not None and self.agg not in WINDOW_AGGS:
            raise ValueError(
                f"agg must be 'any_fail', 'all_pass', 'min', or 'max', got {self.agg!r}"
            )


JudgeStrategy = Literal["head_tail", "tail", "windowed"] | Windowed

_CHARS_PER_TOKEN = 4
_MAX_MEDIA_LABEL_CHARS = 256
_LOCAL_HASH_MAX_BYTES = 10 * 1024 * 1024
_TRUNCATE_MARKER = "\n...[truncated]...\n"
_MISPLACED_JUDGE_PARAMS: dict[str, str] = {
    "overlap_tokens": "strategy=Windowed(overlap_tokens=...)",
    "max_windows": "strategy=Windowed(max_windows=...)",
    "agg": "strategy=Windowed(agg=...)",
    "window_overlap_tokens": "strategy=Windowed(overlap_tokens=...)",
    "window_agg": "strategy=Windowed(agg=...)",
    "truncate": "strategy='head_tail' / 'tail' or strategy=Windowed(...)",
    "context_col": "context=...",
}
_JUDGE_RESERVED_PARAMS = (
    engine.RESERVED_PARAMS | {"on_error"} | frozenset(_MISPLACED_JUDGE_PARAMS)
)


class _PassFailVerdict(BaseModel):
    passed: bool
    rationale: str = ""


class _PassFailAbstainVerdict(BaseModel):
    verdict: ScoreVerdict
    rationale: str = ""


class _NumericVerdict(BaseModel):
    value: float = Field(allow_inf_nan=False)
    rationale: str = ""


class _NumericAbstainVerdict(BaseModel):
    abstain: bool = False
    value: float | None = Field(default=None, allow_inf_nan=False)
    rationale: str = ""


_VERDICT_SCHEMAS: dict[tuple[JudgeKind, bool], type[BaseModel]] = {
    ("pass_fail", False): _PassFailVerdict,
    ("pass_fail", True): _PassFailAbstainVerdict,
    ("score", False): _NumericVerdict,
    ("score", True): _NumericAbstainVerdict,
}


def _truncate_chars(
    text: str, max_chars: int, mode: Literal["tail", "head_tail"] = "head_tail"
) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= len(_TRUNCATE_MARKER) + 2:
        return text[-max_chars:] if mode == "tail" else text[:max_chars]
    keep = max_chars - len(_TRUNCATE_MARKER)
    if mode == "tail":
        return _TRUNCATE_MARKER.lstrip("\n") + text[-keep:]
    head = keep // 2
    return text[:head] + _TRUNCATE_MARKER + text[-(keep - head) :]


def _file_fingerprint(value: File) -> dict[str, Any]:
    fp: dict[str, Any] = {
        "kind": "file",
        "hash": value.get_hash(),
        "size": value.size,
    }
    if (
        value.path
        and not value.etag
        and (not value.source or value.source.startswith("file://"))
    ):
        try:
            fs_path = value.get_fs_path()
            st = os.stat(fs_path)
            fp["size"] = st.st_size
            if st.st_size <= _LOCAL_HASH_MAX_BYTES:
                with open(fs_path, "rb") as f:
                    fp["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            else:
                fp["mtime_ns"] = st.st_mtime_ns
        except (OSError, FileError):
            pass
    return fp


def _value_fingerprint(value: Any, _seen: frozenset[int] = frozenset()) -> Any:  # noqa: PLR0911
    if value is None:
        return {"kind": "none"}
    if isinstance(value, File):
        return _file_fingerprint(value)
    if isinstance(value, bytes):
        return {"kind": "bytes", "sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, (BaseModel, dict, list, tuple, set, frozenset)):
        obj_id = id(value)
        if obj_id in _seen:
            return {"kind": "cycle"}
        seen = _seen | {obj_id}
        if isinstance(value, BaseModel):
            fields = {
                name: _value_fingerprint(getattr(value, name), seen)
                for name in type(value).model_fields
            }
            if value.model_extra:
                fields["__extra__"] = {
                    k: _value_fingerprint(v, seen)
                    for k, v in sorted(value.model_extra.items())
                }
            return {"kind": "model", "type": type(value).__qualname__, "fields": fields}
        if isinstance(value, dict):
            items = [
                (
                    type(k).__qualname__,
                    json.dumps(
                        _value_fingerprint(k, seen),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    _value_fingerprint(v, seen),
                )
                for k, v in value.items()
            ]
            items.sort(key=lambda item: (item[0], item[1]))
            return {"kind": "dict", "items": items}
        if isinstance(value, (set, frozenset)):
            encoded = sorted(
                json.dumps(
                    _value_fingerprint(v, seen), sort_keys=True, separators=(",", ":")
                )
                for v in value
            )
            return {"kind": "set", "items": encoded}
        return {"kind": "seq", "items": [_value_fingerprint(v, seen) for v in value]}
    return {"kind": "value", "type": type(value).__qualname__, "text": str(value)}


def _compute_input_hash(value: Any, context: Any = None) -> str:
    """Compute a deterministic SHA-256 digest of a judge row's input and context."""
    payload = {
        "input": _value_fingerprint(value),
        "context": _value_fingerprint(context),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_media_label(parts: list[Any], idx: int, max_chars: int) -> bool:
    part = parts[idx]
    return (
        isinstance(part, Text)
        and idx + 1 < len(parts)
        and not isinstance(parts[idx + 1], Text)
        and bool(part.text.strip())
        and len(part.text) <= max_chars
    )


def _apply_text_budget(
    input_parts: list[Any],
    ctx_parts: list[Any],
    max_input_tokens: int,
    strategy: TruncateMode,
) -> list[Any]:
    budget = max_input_tokens * _CHARS_PER_TOKEN
    all_parts = [*input_parts, *ctx_parts]
    total_all = sum(len(p.text) for p in all_parts if isinstance(p, Text))
    if total_all <= budget:
        return all_parts

    pinned_idx = {
        i
        for i in range(len(input_parts))
        if _is_media_label(input_parts, i, _MAX_MEDIA_LABEL_CHARS)
    }
    text_pos = [
        i
        for i, p in enumerate(input_parts)
        if isinstance(p, Text) and i not in pinned_idx
    ]
    pinned_chars = sum(len(input_parts[i].text) for i in pinned_idx)
    avail = max(0, budget - pinned_chars)

    # Preserve short context intact (capped at half of avail when input needs space).
    kept_ctx = list(ctx_parts)
    ctx_chars = sum(len(p.text) for p in kept_ctx if isinstance(p, Text))
    input_total = sum(len(input_parts[i].text) for i in text_pos)
    if kept_ctx and ctx_chars > 0:
        max_ctx = max(0, avail - input_total)
        ctx_cap = max(max_ctx, avail // 2) if text_pos else avail
        if ctx_chars > ctx_cap:
            ctx_text = kept_ctx[0].text
            prefix = "Context:\n" if ctx_text.startswith("Context:\n") else ""
            body_cap = max(0, ctx_cap - len(prefix))
            truncated_ctx = (
                prefix + _truncate_chars(ctx_text[len(prefix) :], body_cap, strategy)
                if body_cap > 0
                else _truncate_chars(ctx_text, ctx_cap, strategy)
            )
            kept_ctx = [Text(truncated_ctx)] if truncated_ctx else []
            ctx_chars = len(truncated_ctx)

    out = list(input_parts)
    rem_budget = max(0, avail - ctx_chars)
    rem_total = input_total
    for idx, pos in enumerate(text_pos):
        text = input_parts[pos].text
        alloc = (
            rem_budget
            if idx == len(text_pos) - 1
            else max(0, int(rem_budget * (len(text) / max(1, rem_total))))
        )
        out[pos] = Text(_truncate_chars(text, alloc, strategy))
        rem_budget = max(0, rem_budget - len(out[pos].text))
        rem_total = max(1, rem_total - len(text))

    combined = [*out, *kept_ctx]
    non_empty = [p for p in combined if not (isinstance(p, Text) and not p.text)]
    return non_empty or combined


def _verdict_field_desc(kind: JudgeKind, *, allow_abstain: bool) -> str:
    if allow_abstain:
        return (
            '`verdict` (`"pass"`, `"fail"`, or `"abstain"` if evidence is insufficient)'
            if kind == "pass_fail"
            else "numeric `value` (or `abstain: true` and `value: null` "
            "if evidence is insufficient)"
        )
    return "boolean `passed`" if kind == "pass_fail" else "numeric `value`"


def _judge_messages(
    prompt: str, kind: JudgeKind, parts: list[Any], *, allow_abstain: bool
) -> list[dict[str, Any]]:
    field_desc = _verdict_field_desc(kind, allow_abstain=allow_abstain)
    instruction = (
        f"{prompt}\n\nReturn a JSON object with {field_desc} and brief `rationale`."
    )
    return _single_user_message(
        [Text(instruction).as_part(), *(p.as_part() for p in parts)]
    )


def _partition_windowed_parts(
    input_parts: list[Any], budget_chars: int
) -> tuple[str, list[Any], int]:
    """Split input parts into narrative text and ordered pinned media/label pairs."""
    narrative: list[str] = []
    pinned: list[Any] = []
    pinned_chars = 0
    max_label = min(_MAX_MEDIA_LABEL_CHARS, budget_chars - 1)
    i = 0
    while i < len(input_parts):
        part = input_parts[i]
        if isinstance(part, Text):
            if _is_media_label(input_parts, i, max_label):
                pinned.extend((part, input_parts[i + 1]))
                pinned_chars += len(part.text)
                i += 2
                continue
            narrative.append(part.text)
        else:
            pinned.append(part)
        i += 1
    return "\n\n".join(narrative), pinned, pinned_chars


def _sum_usage(usages: list[Usage | None]) -> Usage | None:
    present = [u for u in usages if u is not None]
    if not present:
        return None
    models = {u.model for u in present if u.model}
    return Usage(
        input_tokens=_sum_tokens(u.input_tokens for u in present) or 0,
        output_tokens=_sum_tokens(u.output_tokens for u in present) or 0,
        model=next(iter(models)) if len(models) == 1 else "",
        cache_read_tokens=_sum_tokens(u.cache_read_tokens for u in present),
        reasoning_tokens=_sum_tokens(u.reasoning_tokens for u in present),
        cost_usd=_sum_costs(u.cost_usd if u is not None else None for u in usages),
    )


def _error_score(exc: Exception, common: dict[str, Any]) -> Score:
    safe_err = _sanitize_error(exc)
    logger.warning("evals.judge failed for a row, recording Score.error: %s", safe_err)
    raw_usage = getattr(exc, "usage", None)
    usage = raw_usage if isinstance(raw_usage, Usage) else None
    source = usage.model if usage is not None and usage.model else common["source"]
    return Score(error=safe_err, usage=usage, **{**common, "source": source})


def _window_result(
    idx: int, win: Score, n_windows: int, scores: list[Score], common: dict[str, Any]
) -> Score:
    tag = f"[window {idx}/{n_windows}]"
    usage = _sum_usage([s.usage for s in scores])
    source = win.source or (usage.model if usage else "") or common["source"]
    patch: dict[str, Any] = (
        {"error": f"{tag} {win.error}"}
        if win.error is not None
        else {"rationale": f"{tag} {win.rationale}" if win.rationale else tag}
    )
    return win.model_copy(update={"source": source, "usage": usage, **patch})


def _normalize_strategy(
    strategy: Any, kind: JudgeKind, max_input_tokens: int
) -> TruncateMode | Windowed:
    if strategy == "windowed":
        strategy = Windowed()
    elif isinstance(strategy, Windowed):
        pass
    elif isinstance(strategy, str) and strategy in TRUNCATE_MODES:
        return cast("TruncateMode", strategy)
    else:
        raise ValueError(
            "strategy must be 'head_tail', 'tail', 'windowed', or a Windowed "
            f"instance, got {strategy!r}"
        )

    if strategy.overlap_tokens >= max_input_tokens:
        raise ValueError(
            f"Windowed.overlap_tokens ({strategy.overlap_tokens}) must be "
            f"< max_input_tokens ({max_input_tokens})"
        )
    allowed = ("min", "max") if kind == "score" else ("any_fail", "all_pass")
    if strategy.agg is None:
        return replace(strategy, agg=allowed[0])
    if strategy.agg not in allowed:
        raise ValueError(
            f"Windowed.agg must be {' or '.join(map(repr, allowed))} "
            f"for kind={kind!r}, got {strategy.agg!r}"
        )
    return strategy


@dataclass
class JudgeSpec(BoundSpec):
    """A configured `evals.judge()` operation for `.map()`."""

    col: str
    prompt: str
    kind: JudgeKind = "pass_fail"
    context_col: str | None = None
    allow_abstain: bool = False
    strategy: JudgeStrategy = "head_tail"
    max_input_tokens: int = 32_000
    frames: int = DEFAULT_FRAMES
    max_edge: int = DEFAULT_MAX_EDGE
    llm: str | None = None
    retries: int = 2
    fallback: str | list[str] | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.col, str) or not self.col:
            raise ValueError("col must be a non-empty column name")
        if self.context_col is not None and (
            not isinstance(self.context_col, str) or not self.context_col
        ):
            raise ValueError("context must be a non-empty column name")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if self.llm is not None and (
            not isinstance(self.llm, str) or not self.llm.strip()
        ):
            raise ValueError("llm must be a non-empty 'provider/model' string or None")
        if self.kind not in JUDGE_KINDS:
            raise ValueError(f"kind must be 'pass_fail' or 'score', got {self.kind!r}")
        if not isinstance(self.allow_abstain, bool):
            raise ValueError(  # noqa: TRY004
                f"allow_abstain must be a bool, got {self.allow_abstain!r}"
            )
        if (
            not isinstance(self.max_input_tokens, int)
            or isinstance(self.max_input_tokens, bool)
            or self.max_input_tokens < 1
        ):
            raise ValueError(
                f"max_input_tokens must be an int >= 1, got {self.max_input_tokens!r}"
            )
        self.strategy = _normalize_strategy(
            self.strategy, self.kind, self.max_input_tokens
        )
        misplaced = sorted(_MISPLACED_JUDGE_PARAMS.keys() & self.params.keys())
        if misplaced:
            hints = "; ".join(
                f"{name} -> pass via {_MISPLACED_JUDGE_PARAMS[name]}"
                for name in misplaced
            )
            raise ValueError(f"unsupported evals.judge() keyword argument(s): {hints}")
        _validate_call_args(
            col=self.col,
            context_col=self.context_col,
            retries=self.retries,
            fallback=self.fallback,
            frames=self.frames,
            max_edge=self.max_edge,
            params=self.params,
            reserved=_JUDGE_RESERVED_PARAMS,
            owner="datachain.evals.judge",
        )

    def _resolve_model(self, settings: "Settings") -> str:
        model = self.llm or settings.llm
        if not model or (isinstance(model, str) and not model.strip()):
            raise LLMConfigError(
                "no model configured for evals.judge(); set one with "
                '.settings(llm="provider/model") or a per-call llm="provider/model".'
            )
        return model

    def _identity_payload(
        self, model: str | None = None, llm_params: Any = None
    ) -> dict[str, Any]:
        if model is not None and not isinstance(model, str):
            raise TypeError(f"model must be a str or None, got {type(model).__name__}")
        resolved_model = self.llm if model is None else model
        merged = (
            {**llm_params, **self.params}
            if isinstance(llm_params, dict)
            else self.params
        )
        payload: dict[str, Any] = {
            "llm": resolved_model,
            "col": self.col,
            "context_col": self.context_col,
            "prompt": self.prompt,
            "kind": self.kind,
            "allow_abstain": self.allow_abstain,
            "retries": self.retries,
            "frames": self.frames,
            "max_edge": self.max_edge,
            "max_input_tokens": self.max_input_tokens,
            "params": repr(_canonical(_without_secrets(merged))),
        }
        if isinstance(self.strategy, Windowed):
            payload["strategy"] = {
                "mode": "windowed",
                "overlap_tokens": self.strategy.overlap_tokens,
                "max_windows": self.strategy.max_windows,
                "agg": self.strategy.agg,
            }
        else:
            payload["strategy"] = self.strategy
        if (fallbacks := engine._fallbacks(self.fallback)) is not None:
            payload["fallback"] = fallbacks
        return payload

    def identity(self, model: str | None = None, llm_params: Any = None) -> str:
        """Deterministic config hash over static judge settings.

        Callable `llm_params` are excluded from the hash (they are evaluated at
        worker startup for credentials/tokens).
        """
        payload = self._identity_payload(model, llm_params)
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _verdict_to_score(
        self,
        verdict: BaseModel,
        usage: Usage | None,
        common: dict[str, Any],
    ) -> Score:
        fields: dict[str, Any] = {
            **common,
            "source": (usage.model if usage else "") or common["source"],
            "usage": usage,
            "rationale": verdict.rationale or None,  # type: ignore[attr-defined]
        }
        if self.kind == "pass_fail":
            v: ScoreVerdict = (
                verdict.verdict  # type: ignore[attr-defined]
                if self.allow_abstain
                else ("pass" if verdict.passed else "fail")  # type: ignore[attr-defined]
            )
            passed = None if v == "abstain" else (v == "pass")
            fields.update(
                value=None if passed is None else float(passed),
                passed=passed,
                verdict=v,
            )
        elif self.allow_abstain and verdict.abstain:  # type: ignore[attr-defined]
            fields["verdict"] = "abstain"
        elif verdict.value is None:  # type: ignore[attr-defined]
            fields["rationale"] = None
            fields["error"] = (
                "missing_value: judge returned abstain=False with value=None"
            )
            return Score(**fields)
        else:
            fields["value"] = verdict.value  # type: ignore[attr-defined]
        return Score(**fields)

    def _call_window(
        self,
        model: str,
        params: dict[str, Any],
        parts: list[Any],
        common: dict[str, Any],
    ) -> Score:
        try:
            messages = _judge_messages(
                self.prompt, self.kind, parts, allow_abstain=self.allow_abstain
            )
            verdict, usage = engine.complete_structured(
                model,
                messages,
                _VERDICT_SCHEMAS[(self.kind, self.allow_abstain)],
                self.retries,
                self.fallback,
                params,
            )
            return self._verdict_to_score(verdict, usage, common)
        except ImportError:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate judge errors in Score.error
            return _error_score(exc, common)

    def _aggregate_windows(
        self,
        strategy: Windowed,
        scores: list[Score],
        n_windows: int,
        common: dict[str, Any],
    ) -> Score:
        first = next(
            ((i, s) for i, s in enumerate(scores, 1) if s.error is not None), None
        ) or next(
            ((i, s) for i, s in enumerate(scores, 1) if s.verdict == "abstain"), None
        )
        if first is not None:
            return _window_result(*first, n_windows, scores, common)
        if self.kind == "pass_fail":
            rationale = " | ".join(
                f"[window {i}/{n_windows}] {s.rationale}"
                if s.rationale
                else f"[window {i}/{n_windows}]"
                for i, s in enumerate(scores, 1)
            )
            sources = {s.source for s in scores if s.source}
            source = next(iter(sources)) if len(sources) == 1 else common["source"]
            return scores[0].model_copy(
                update={
                    "source": source,
                    "rationale": rationale,
                    "usage": _sum_usage([s.usage for s in scores]),
                }
            )
        best_i, best_s = (min if strategy.agg == "min" else max)(
            enumerate(scores, 1), key=lambda item: cast("float", item[1].value)
        )
        return _window_result(best_i, best_s, n_windows, scores, common)

    def _refuse(self, msg: str, common: dict[str, Any]) -> Score:
        if self.allow_abstain:
            return Score(verdict="abstain", rationale=msg, **common)
        return Score(error=msg, **common)

    def _run_windowed(
        self,
        strategy: Windowed,
        model: str,
        params: dict[str, Any],
        input_parts: list[Any],
        ctx_parts: list[Any],
        common: dict[str, Any],
    ) -> Score:
        budget = self.max_input_tokens * _CHARS_PER_TOKEN
        text_str, pinned_parts, pinned_chars = _partition_windowed_parts(
            input_parts, budget
        )
        avail = budget - pinned_chars
        if avail <= 0:
            return self._refuse(
                "pinned context exceeds max_input_tokens budget", common
            )
        # Account for "Context:\n..." plus the "\n\n" separator added in messages.
        ctx_chars = len(ctx_parts[0].text) + 2 if ctx_parts else 0
        min_window = max(1, avail // 2)
        if (
            ctx_parts
            and (avail - ctx_chars) < min_window
            and len(text_str) > avail - ctx_chars
        ):
            # Reserve at least half of avail for the window so oversized context
            # falls back to head_tail truncation instead of hard-failing every row.
            ctx_budget = (avail // 2) - 2
            prefix = "Context:\n" if ctx_parts[0].text.startswith("Context:\n") else ""
            body_budget = ctx_budget - len(prefix)
            if body_budget <= 0:
                return self._refuse("context exceeds max_input_tokens budget", common)
            body = ctx_parts[0].text[len(prefix) :]
            ctx_parts = [Text(prefix + _truncate_chars(body, body_budget, "head_tail"))]
            ctx_chars = len(ctx_parts[0].text) + 2
        remaining = avail - ctx_chars
        if len(text_str) <= remaining:
            return self._call_window(model, params, [*input_parts, *ctx_parts], common)

        overlap = min(strategy.overlap_tokens * _CHARS_PER_TOKEN, remaining // 2)
        stride = remaining - overlap
        n_windows = 1 + (len(text_str) - remaining + stride - 1) // stride
        if n_windows > strategy.max_windows:
            msg = (
                f"input requires {n_windows} windows > max_windows="
                f"{strategy.max_windows}"
            )
            return self._refuse(msg, common)

        scores: list[Score] = []
        for idx in range(1, n_windows + 1):
            start = (idx - 1) * stride
            chunk = text_str[start : start + remaining]
            win = self._call_window(
                model,
                params,
                [
                    Text(f"[Window {idx}/{n_windows}]\n{chunk}"),
                    *pinned_parts,
                    *ctx_parts,
                ],
                common,
            )
            scores.append(win)
            if (
                (
                    strategy.agg == "any_fail"
                    and win.error is None
                    and win.passed is False
                )
                or (
                    strategy.agg == "all_pass"
                    and (win.error is not None or win.passed is not True)
                )
                or (strategy.agg in ("min", "max") and win.error is not None)
            ):
                return _window_result(idx, win, n_windows, scores, common)
        return self._aggregate_windows(strategy, scores, n_windows, common)

    def _run_strategy(
        self,
        model: str,
        params: dict[str, Any],
        value: Any,
        context: Any,
        common: dict[str, Any],
    ) -> Score:
        input_parts: list[Any] = list(
            resolve_parts(value, frames=self.frames, max_edge=self.max_edge)
        )
        ctx_parts = (
            [Text(f"Context:\n{ctx_text}")]
            if context is not None and (ctx_text := to_text(context))
            else []
        )
        if isinstance(self.strategy, Windowed):
            return self._run_windowed(
                self.strategy, model, params, input_parts, ctx_parts, common
            )
        if self.strategy == "windowed":
            raise AssertionError("strategy='windowed' should be normalized")
        parts = _apply_text_budget(
            input_parts, ctx_parts, self.max_input_tokens, self.strategy
        )
        return self._call_window(model, params, parts, common)

    def _run(
        self,
        model: str,
        params: dict[str, Any] | Callable[[], dict[str, Any]],
        value: Any,
        context: Any = None,
        *,
        config_hash: str | None = None,
    ) -> Score:
        common: dict[str, Any] = {
            "source": model,
            "config_hash": (
                self.identity(model, None if callable(params) else params)
                if config_hash is None
                else config_hash
            ),
            "input_hash": "",
        }
        try:
            common["input_hash"] = _compute_input_hash(value, context)
            if value is None:
                return Score(error="missing_input", **common)
            resolved_params = params() if callable(params) else params
            return self._run_strategy(model, resolved_params, value, context, common)
        except ImportError:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate judge errors in Score.error
            return _error_score(exc, common)

    def bind(self, ctx: BindContext) -> Callable:
        if ctx.target is not None and (
            getattr(ctx.target, "is_output_batched", False)
            or getattr(ctx.target, "is_input_batched", False)
        ):
            raise DataChainParamsError(
                "evals.judge() processes one row at a time; use .map()"
            )
        model = self._resolve_model(ctx.settings)
        llm_params = (
            _snapshot(ctx.settings.llm_params)
            if isinstance(ctx.settings.llm_params, dict)
            else ctx.settings.llm_params
        )
        config_hash = self.identity(model, llm_params)
        spec = replace(
            self,
            fallback=(
                list(self.fallback)
                if isinstance(self.fallback, list)
                else self.fallback
            ),
            params=_snapshot(self.params),
        )
        params = _lazy_params(llm_params, spec.params)

        if spec.context_col:

            def run_with_context(value, context, _id=config_hash) -> Score:
                return spec._run(model, params, value, context, config_hash=config_hash)

            fn: Callable = run_with_context
        else:

            def run(value, _id=config_hash) -> Score:
                return spec._run(model, params, value, None, config_hash=config_hash)

            fn = run

        fn.__name__ = fn.__qualname__ = "evals_judge"
        return fn

    def input_columns(self) -> list[str]:
        return [self.col, self.context_col] if self.context_col else [self.col]

    @property
    def output_count(self) -> int:
        return 1


def judge(
    col: str,
    prompt: str,
    *,
    kind: JudgeKind = "pass_fail",
    context: str | None = None,
    allow_abstain: bool = False,
    strategy: JudgeStrategy = "head_tail",
    max_input_tokens: int = 32_000,
    frames: int = DEFAULT_FRAMES,
    max_edge: int = DEFAULT_MAX_EDGE,
    llm: str | None = None,
    retries: int = 2,
    fallback: str | list[str] | None = None,
    **params: Any,
) -> JudgeSpec:
    """Score each row with an LLM judge inside `.map()`.

    Uses per-call `llm=` or inherits `.settings(llm="openai/gpt-4o-mini")` at
    bind time (raising `LLMConfigError` if neither is set). Errors go into
    `Score.error` and never become `0.0` or `passed=False`.

    Args:
        col: Input column to judge (text, image, video, or model).
        prompt: Grading instructions.
        kind: `"pass_fail"` (sets `passed` and `0.0`/`1.0`) or `"score"` (numeric).
        context: Optional extra column sent as context.
        allow_abstain: If `True`, allow the judge to return `"abstain"` when
            evidence is insufficient (`Score(value=None, passed=None,
            verdict="abstain")`), distinct from `Score.error`.
        strategy: Long-input handling strategy: `"head_tail"` (default), `"tail"`,
            `"windowed"` (uses `Windowed()` defaults), or a `Windowed(...)`
            configuration object.
        max_input_tokens: Approximate character-based text budget (~4 chars/token)
            for the input (+ context) per call/window.
        frames: Frames sampled from a `VideoFragment` input.
        max_edge: Longest side in pixels for sampled video frames.
        llm: Per-call model override (e.g. `"anthropic/claude-haiku-4-5"`) over
            `.settings(llm=...)`.
        retries: Transient provider error retry budget.
        fallback: Model string(s) tried if the primary model fails.
        **params: Extra arguments forwarded to the underlying model call.

    Returns:
        A column of `Score` values on the chain, each containing `value`,
        `passed`, `verdict`, `rationale`, `error`, `usage`, `source`,
        `config_hash`, and `input_hash`.

    Example:
        ```py
        import datachain as dc
        from datachain import evals

        chain = dc.read_values(question=["What is 2+2?"], answer=["4"])
        scored = chain.settings(llm="openai/gpt-4o-mini").map(
            grade=evals.judge("answer", "Is the answer correct?", context="question"),
        )
        print(scored.to_values("grade"))
        # [Score(value=1.0, passed=True, verdict="pass", rationale="...", ...)]
        ```
    """
    return JudgeSpec(
        col=col,
        prompt=prompt,
        kind=kind,
        context_col=context,
        allow_abstain=allow_abstain,
        strategy=strategy,
        max_input_tokens=max_input_tokens,
        frames=frames,
        max_edge=max_edge,
        llm=llm,
        retries=retries,
        fallback=fallback,
        params=params,
    )
