import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

from pydantic import BaseModel, Field

from datachain.evals.types import Score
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
            `status="abstain"` when `allow_abstain=True`, else `status="error"`,
            with no LLM calls.
        agg: Window aggregation mode (defaults: `"any_fail"` for `pass_fail`,
            `"min"` for `score`):
            - `"any_fail"`: stops early only on fail (`0.0`); keeps scanning
              past errors or `"abstain"` so a later fail wins (else returns
              first error, then `"abstain"`).
            - `"all_pass"`: stops early on the first non-pass window
              (`0.0`, `"abstain"`, or `"error"`).
            - `"min"` / `"max"`: takes the min/max score across windows,
              stopping early on the first `"error"` (scanning past `"abstain"`
              so a later error still takes precedence).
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
    verdict: Literal["pass", "fail", "abstain"]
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


def _error_result(exc: Exception) -> tuple[Score, Usage | None]:
    safe_err = _sanitize_error(exc)
    logger.warning(
        "evals.judge failed for a row, recording status='error': %s", safe_err
    )
    raw_usage = getattr(exc, "usage", None)
    usage = raw_usage if isinstance(raw_usage, Usage) else None
    return Score(status="error", reason=safe_err), usage


def _window_result(
    idx: int,
    win: Score,
    n_windows: int,
    results: list[tuple[Score, Usage | None]],
) -> tuple[Score, Usage | None]:
    tag = f"[window {idx}/{n_windows}]"
    reason = f"{tag} {win.reason}" if win.reason else tag
    return (
        win.model_copy(update={"reason": reason}),
        _sum_usage([u for _, u in results]),
    )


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
    include_usage: bool = False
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
        if not isinstance(self.include_usage, bool):
            raise ValueError(  # noqa: TRY004
                f"include_usage must be a bool, got {self.include_usage!r}"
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
                '.settings(llm="openai/gpt-4o-mini") or a per-call llm=...'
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
            "include_usage": self.include_usage,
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

    def _verdict_to_result(
        self, verdict: BaseModel, usage: Usage | None
    ) -> tuple[Score, Usage | None]:
        reason: str = verdict.rationale or ""  # type: ignore[attr-defined]
        if self.kind == "pass_fail":
            if self.allow_abstain:
                v: str = verdict.verdict  # type: ignore[attr-defined]
                if v == "abstain":
                    return Score(status="abstain", reason=reason), usage
                return Score(
                    value=1.0 if v == "pass" else 0.0, status="ok", reason=reason
                ), usage
            passed: bool = verdict.passed  # type: ignore[attr-defined]
            return Score(value=float(passed), status="ok", reason=reason), usage
        if self.allow_abstain and verdict.abstain:  # type: ignore[attr-defined]
            return Score(status="abstain", reason=reason), usage
        if verdict.value is None:  # type: ignore[attr-defined]
            return (
                Score(
                    status="error",
                    reason=(
                        "missing_value: judge returned abstain=False with value=None"
                    ),
                ),
                usage,
            )
        return Score(value=verdict.value, status="ok", reason=reason), usage  # type: ignore[attr-defined]

    def _call_window(
        self, model: str, params: dict[str, Any], parts: list[Any]
    ) -> tuple[Score, Usage | None]:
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
            return self._verdict_to_result(verdict, usage)
        except ImportError:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate judge errors in Score
            return _error_result(exc)

    def _aggregate_windows(
        self,
        strategy: Windowed,
        results: list[tuple[Score, Usage | None]],
        n_windows: int,
    ) -> tuple[Score, Usage | None]:
        first = next(
            ((i, s) for i, (s, _) in enumerate(results, 1) if s.status == "error"),
            None,
        ) or next(
            ((i, s) for i, (s, _) in enumerate(results, 1) if s.status == "abstain"),
            None,
        )
        if first is not None:
            return _window_result(*first, n_windows, results)
        if self.kind == "pass_fail":
            reason = " | ".join(
                f"[window {i}/{n_windows}] {s.reason}"
                if s.reason
                else f"[window {i}/{n_windows}]"
                for i, (s, _) in enumerate(results, 1)
            )
            return (
                results[0][0].model_copy(update={"reason": reason}),
                _sum_usage([u for _, u in results]),
            )
        best_i, (best_s, _) = (min if strategy.agg == "min" else max)(
            enumerate(results, 1), key=lambda item: cast("float", item[1][0].value)
        )
        return _window_result(best_i, best_s, n_windows, results)

    def _refuse(self, msg: str) -> tuple[Score, Usage | None]:
        status: Literal["abstain", "error"] = (
            "abstain" if self.allow_abstain else "error"
        )
        return Score(status=status, reason=msg), None

    def _run_windowed(
        self,
        strategy: Windowed,
        model: str,
        params: dict[str, Any],
        input_parts: list[Any],
        ctx_parts: list[Any],
    ) -> tuple[Score, Usage | None]:
        budget = self.max_input_tokens * _CHARS_PER_TOKEN
        text_str, pinned_parts, pinned_chars = _partition_windowed_parts(
            input_parts, budget
        )
        avail = budget - pinned_chars
        if avail <= 0:
            return self._refuse("pinned context exceeds max_input_tokens budget")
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
                return self._refuse("context exceeds max_input_tokens budget")
            body = ctx_parts[0].text[len(prefix) :]
            ctx_parts = [Text(prefix + _truncate_chars(body, body_budget, "head_tail"))]
            ctx_chars = len(ctx_parts[0].text) + 2
        remaining = avail - ctx_chars
        if len(text_str) <= remaining:
            return self._call_window(model, params, [*input_parts, *ctx_parts])

        overlap = min(strategy.overlap_tokens * _CHARS_PER_TOKEN, remaining // 2)
        stride = remaining - overlap
        n_windows = 1 + (len(text_str) - remaining + stride - 1) // stride
        if n_windows > strategy.max_windows:
            msg = (
                f"input requires {n_windows} windows > max_windows="
                f"{strategy.max_windows}"
            )
            return self._refuse(msg)

        results: list[tuple[Score, Usage | None]] = []
        for idx in range(1, n_windows + 1):
            start = (idx - 1) * stride
            chunk = text_str[start : start + remaining]
            win, usage = self._call_window(
                model,
                params,
                [
                    Text(f"[Window {idx}/{n_windows}]\n{chunk}"),
                    *pinned_parts,
                    *ctx_parts,
                ],
            )
            results.append((win, usage))
            if (
                (strategy.agg == "any_fail" and win.status == "ok" and win.value == 0.0)
                or (
                    strategy.agg == "all_pass"
                    and (win.status != "ok" or win.value != 1.0)
                )
                or (strategy.agg in ("min", "max") and win.status == "error")
            ):
                return _window_result(idx, win, n_windows, results)
        return self._aggregate_windows(strategy, results, n_windows)

    def _run_strategy(
        self, model: str, params: dict[str, Any], value: Any, context: Any
    ) -> tuple[Score, Usage | None]:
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
                self.strategy, model, params, input_parts, ctx_parts
            )
        if self.strategy == "windowed":
            raise AssertionError("strategy='windowed' should be normalized")
        parts = _apply_text_budget(
            input_parts, ctx_parts, self.max_input_tokens, self.strategy
        )
        return self._call_window(model, params, parts)

    def _run(
        self,
        model: str,
        params: dict[str, Any] | Callable[[], dict[str, Any]],
        value: Any,
        context: Any = None,
    ) -> Any:
        try:
            if value is None:
                score, usage = Score(status="error", reason="missing_input"), None
            else:
                resolved_params = params() if callable(params) else params
                score, usage = self._run_strategy(
                    model, resolved_params, value, context
                )
        except ImportError:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate judge errors in Score
            score, usage = _error_result(exc)
        if self.include_usage:
            return (score, usage if usage is not None else Usage())
        return score

    def return_annotation(self) -> Any:
        return tuple[Score, Usage] if self.include_usage else Score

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

            def run_with_context(value, context, _id=config_hash):
                return spec._run(model, params, value, context)

            fn: Callable = run_with_context
        else:

            def run(value, _id=config_hash):
                return spec._run(model, params, value, None)

            fn = run

        fn.__annotations__["return"] = spec.return_annotation()
        fn.__name__ = fn.__qualname__ = "evals_judge"
        return fn

    def input_columns(self) -> list[str]:
        return [self.col, self.context_col] if self.context_col else [self.col]

    @property
    def output_count(self) -> int:
        return 2 if self.include_usage else 1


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
    include_usage: bool = False,
    **params: Any,
) -> JudgeSpec:
    """Score each row with an LLM judge inside `.map()`.

    Uses per-call `llm=` or inherits `.settings(llm="openai/gpt-4o-mini")` at
    bind time (raising `LLMConfigError` if neither is set). Errors set
    `status="error"` (`value=None`) and never become `0.0`.

    Args:
        col: Input column to judge (text, image, video, or model).
        prompt: Grading instructions.
        kind: `"pass_fail"` (`value` is `1.0`/`0.0`) or `"score"` (numeric).
        context: Optional extra column sent as context.
        allow_abstain: If `True`, allow the judge to return `status="abstain"`
            (`value=None`) when evidence is insufficient, distinct from
            `status="error"`.
        strategy: How to handle inputs longer than `max_input_tokens`:
            `"head_tail"` (default) keeps the start and end in one call,
            `"tail"` keeps only the end in one call, and `"windowed"` (or
            `Windowed(...)` for custom settings) scans the whole text in
            overlapping chunks.
        max_input_tokens: Approximate character-based text budget (~4 chars/token)
            for the input (+ context) per call/window.
        frames: Frames sampled from a `VideoFragment` input.
        max_edge: Longest side in pixels for sampled video frames.
        llm: Per-call model override (e.g. `"anthropic/claude-haiku-4-5"`) over
            `.settings(llm=...)`.
        retries: Transient provider error retry budget.
        fallback: Model string(s) tried if the primary model fails.
        include_usage: If `True`, return `(Score, Usage)` as two columns
            (`chain.map(evals.judge(..., include_usage=True), output=["g", "u"])`).
        **params: Extra arguments forwarded to the underlying model call.

    Returns:
        A `Score` column with `value`, `status` (`"ok"`, `"abstain"`, `"error"`),
        and `reason` (or `(Score, Usage)` when `include_usage=True`).

    Example:
        ```py
        import datachain as dc
        from datachain import evals

        chain = dc.read_values(question=["What is 2+2?"], answer=["4"])
        scored = chain.settings(llm="openai/gpt-4o-mini").map(
            grade=evals.judge("answer", "Is the answer correct?", context="question"),
        )
        print(scored.to_values("grade"))
        # [Score(value=1.0, status="ok", reason="...")]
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
        include_usage=include_usage,
        params=params,
    )
