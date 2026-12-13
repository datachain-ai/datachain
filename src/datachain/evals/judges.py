import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast, get_args

from pydantic import BaseModel, Field

from datachain.evals.types import Score
from datachain.lib.udf import BindContext, BoundSpec
from datachain.lib.utils import DataChainParamsError
from datachain.llm import engine
from datachain.llm.content import (
    DEFAULT_FRAMES,
    DEFAULT_MAX_EDGE,
    Text,
    _format_messages,
    resolve_parts,
    to_text,
)
from datachain.llm.spec import (
    _bind_single_runner,
    _lazy_params,
    _merged_public_params,
    _resolve_model,
    _sanitize_error,
    _snapshot,
    _snapshot_fallback,
    _snapshot_llm_params,
    _validate_call_args,
)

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
_CTX_PREFIX_LEN = len("Context:\n")
_TRUNCATE_MARKER = "\n...[truncated]...\n"
_JUDGE_RESERVED_PARAMS = engine.RESERVED_PARAMS | {
    "on_error",
    "include_usage",
    "max_windows",
    "overlap_tokens",
    "agg",
    "context_col",
}


class _Verdict(BaseModel):
    rationale: str = ""

    def to_score(self) -> Score:
        raise NotImplementedError


class _PassFailVerdict(_Verdict):
    passed: bool

    def to_score(self) -> Score:
        return Score(value=float(self.passed), status="ok", reason=self.rationale)


class _PassFailAbstainVerdict(_Verdict):
    verdict: Literal["pass", "fail", "abstain"]

    def to_score(self) -> Score:
        if self.verdict == "abstain":
            return Score(status="abstain", reason=self.rationale)
        return Score(
            value=1.0 if self.verdict == "pass" else 0.0,
            status="ok",
            reason=self.rationale,
        )


class _NumericVerdict(_Verdict):
    value: float = Field(allow_inf_nan=False)

    def to_score(self) -> Score:
        return Score(value=self.value, status="ok", reason=self.rationale)


class _NumericAbstainVerdict(_Verdict):
    abstain: bool = False
    value: float | None = Field(default=None, allow_inf_nan=False)

    def to_score(self) -> Score:
        if self.abstain:
            return Score(status="abstain", reason=self.rationale)
        if self.value is None:
            return Score(
                status="error",
                reason="missing_value: judge returned abstain=False with value=None",
            )
        return Score(value=self.value, status="ok", reason=self.rationale)


_VERDICT_SCHEMAS: dict[tuple[JudgeKind, bool], type[_Verdict]] = {
    ("pass_fail", False): _PassFailVerdict,
    ("pass_fail", True): _PassFailAbstainVerdict,
    ("score", False): _NumericVerdict,
    ("score", True): _NumericAbstainVerdict,
}


def _truncate_chars(text: str, max_chars: int, mode: TruncateMode = "head_tail") -> str:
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


def _apply_text_budget(
    input_parts: list[Any],
    ctx_text: str | None,
    max_input_tokens: int,
    strategy: TruncateMode,
) -> tuple[list[Any] | None, str | None]:
    budget = max_input_tokens * _CHARS_PER_TOKEN
    ctx_len = (_CTX_PREFIX_LEN + len(ctx_text)) if ctx_text else 0
    is_single_text = len(input_parts) == 1 and isinstance(input_parts[0], Text)

    if not is_single_text:
        media_text_chars = sum(len(p.text) for p in input_parts if isinstance(p, Text))
        if media_text_chars >= budget:
            return None, None
        avail = budget - media_text_chars
        if ctx_text and ctx_len > avail:
            body_cap = avail - _CTX_PREFIX_LEN
            if body_cap <= 0:
                return None, None
            ctx_text = _truncate_chars(ctx_text, body_cap, strategy)
        return input_parts, ctx_text

    text = input_parts[0].text
    if len(text) + ctx_len <= budget:
        return input_parts, ctx_text

    # Preserve short context intact (capped at half of budget when input needs space).
    if ctx_text:
        ctx_cap = max(0, budget - len(text), budget // 2)
        if ctx_len > ctx_cap:
            body_cap = ctx_cap - _CTX_PREFIX_LEN
            ctx_text = (
                _truncate_chars(ctx_text, body_cap, strategy) if body_cap > 0 else None
            )
            ctx_len = (_CTX_PREFIX_LEN + len(ctx_text)) if ctx_text else 0

    truncated = _truncate_chars(text, max(0, budget - ctx_len), strategy)
    return ([Text(truncated)] if truncated else []), ctx_text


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
    prompt: str,
    kind: JudgeKind,
    parts: list[Any],
    ctx_text: str | None,
    *,
    allow_abstain: bool,
) -> list[dict[str, Any]]:
    field_desc = _verdict_field_desc(kind, allow_abstain=allow_abstain)
    instruction = (
        f"{prompt}\n\nReturn a JSON object with {field_desc} and brief `rationale`."
    )
    return _format_messages(instruction, parts, ctx_text)


def _error_result(exc: Exception) -> Score:
    if isinstance(exc, ImportError):
        raise exc
    safe_err = _sanitize_error(exc)
    logger.warning(
        "evals.judge failed for a row, recording status='error': %s", safe_err
    )
    return Score(status="error", reason=safe_err)


def _window_result(idx: int, win: Score, n_windows: int) -> Score:
    tag = f"[window {idx}/{n_windows}]"
    reason = f"{tag} {win.reason}" if win.reason else tag
    return win.model_copy(update={"reason": reason})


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

    def identity(self, model: str | None = None, llm_params: Any = None) -> str:
        """Deterministic config hash over static judge settings.

        Callable `llm_params` are excluded from the hash (they are evaluated at
        worker startup for credentials/tokens).
        """
        payload: dict[str, Any] = {
            "llm": self.llm if model is None else model,
            "col": self.col,
            "context_col": self.context_col,
            "prompt": self.prompt,
            "kind": self.kind,
            "allow_abstain": self.allow_abstain,
            "retries": self.retries,
            "frames": self.frames,
            "max_edge": self.max_edge,
            "max_input_tokens": self.max_input_tokens,
            "params": repr(_merged_public_params(self.params, llm_params)),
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
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _call_window(
        self,
        model: str,
        params: dict[str, Any],
        parts: list[Any],
        ctx_text: str | None,
    ) -> Score:
        try:
            messages = _judge_messages(
                self.prompt,
                self.kind,
                parts,
                ctx_text,
                allow_abstain=self.allow_abstain,
            )
            verdict, _ = engine.complete_structured(
                model,
                messages,
                _VERDICT_SCHEMAS[(self.kind, self.allow_abstain)],
                self.retries,
                self.fallback,
                params,
            )
            return verdict.to_score()
        except Exception as exc:  # noqa: BLE001 - isolate judge errors in Score
            return _error_result(exc)

    def _aggregate_windows(
        self, strategy: Windowed, results: list[Score], n_windows: int
    ) -> Score:
        first = next(
            ((i, s) for i, s in enumerate(results, 1) if s.status == "error"),
            None,
        ) or next(
            ((i, s) for i, s in enumerate(results, 1) if s.status == "abstain"),
            None,
        )
        if first is not None:
            return _window_result(*first, n_windows)
        if self.kind == "pass_fail":
            reason = " | ".join(
                f"[window {i}/{n_windows}] {s.reason}"
                if s.reason
                else f"[window {i}/{n_windows}]"
                for i, s in enumerate(results, 1)
            )
            return results[0].model_copy(update={"reason": reason})
        best_i, best_s = (min if strategy.agg == "min" else max)(
            enumerate(results, 1), key=lambda item: cast("float", item[1].value)
        )
        return _window_result(best_i, best_s, n_windows)

    def _refuse(self, msg: str) -> Score:
        status: Literal["abstain", "error"] = (
            "abstain" if self.allow_abstain else "error"
        )
        return Score(status=status, reason=msg)

    def _run_windowed(
        self,
        strategy: Windowed,
        model: str,
        params: dict[str, Any],
        text_str: str,
        ctx_text: str | None,
    ) -> Score:
        budget = self.max_input_tokens * _CHARS_PER_TOKEN
        # Account for "Context:\n..." plus the "\n\n" separator added in messages.
        ctx_chars = (_CTX_PREFIX_LEN + len(ctx_text) + 2) if ctx_text else 0
        min_window = max(1, budget // 2)
        if (
            ctx_text
            and (budget - ctx_chars) < min_window
            and len(text_str) > budget - ctx_chars
        ):
            # Reserve at least half of budget for the window so oversized context
            # falls back to head_tail truncation instead of hard-failing every row.
            body_budget = (budget // 2) - 2 - _CTX_PREFIX_LEN
            if body_budget <= 0:
                return self._refuse("context exceeds max_input_tokens budget")
            ctx_text = _truncate_chars(ctx_text, body_budget, "head_tail")
            ctx_chars = _CTX_PREFIX_LEN + len(ctx_text) + 2
        remaining = budget - ctx_chars
        if len(text_str) <= remaining:
            return self._call_window(model, params, [Text(text_str)], ctx_text)

        overlap = min(strategy.overlap_tokens * _CHARS_PER_TOKEN, remaining // 2)
        stride = remaining - overlap
        n_windows = 1 + (len(text_str) - remaining + stride - 1) // stride
        if n_windows > strategy.max_windows:
            return self._refuse(
                f"input requires {n_windows} windows > max_windows="
                f"{strategy.max_windows}"
            )

        results: list[Score] = []
        for idx in range(1, n_windows + 1):
            start = (idx - 1) * stride
            chunk = text_str[start : start + remaining]
            win = self._call_window(
                model,
                params,
                [Text(f"[Window {idx}/{n_windows}]\n{chunk}")],
                ctx_text,
            )
            results.append(win)
            if (
                (strategy.agg == "any_fail" and win.status == "ok" and win.value == 0.0)
                or (
                    strategy.agg == "all_pass"
                    and (win.status != "ok" or win.value != 1.0)
                )
                or (strategy.agg in ("min", "max") and win.status == "error")
            ):
                return _window_result(idx, win, n_windows)
        return self._aggregate_windows(strategy, results, n_windows)

    def _run_strategy(
        self, model: str, params: dict[str, Any], value: Any, context: Any
    ) -> Score:
        input_parts: list[Any] = list(
            resolve_parts(value, frames=self.frames, max_edge=self.max_edge)
        )
        ctx_text = to_text(context) if context is not None else None
        ctx_text = ctx_text or None
        if isinstance(self.strategy, Windowed) and (
            len(input_parts) == 1 and isinstance(input_parts[0], Text)
        ):
            return self._run_windowed(
                self.strategy, model, params, input_parts[0].text, ctx_text
            )
        mode: TruncateMode = (
            "head_tail"
            if isinstance(self.strategy, Windowed)
            else cast("TruncateMode", self.strategy)
        )
        parts, budgeted_ctx = _apply_text_budget(
            input_parts, ctx_text, self.max_input_tokens, mode
        )
        if parts is None:
            return self._refuse("media labels exceed max_input_tokens budget")
        return self._call_window(model, params, parts, budgeted_ctx)

    def _run(
        self,
        model: str,
        params: dict[str, Any] | Callable[[], dict[str, Any]],
        value: Any,
        context: Any = None,
    ) -> Score:
        try:
            if value is None:
                return Score(status="error", reason="missing_input")
            resolved_params = params() if callable(params) else params
            return self._run_strategy(model, resolved_params, value, context)
        except Exception as exc:  # noqa: BLE001 - isolate judge errors in Score
            return _error_result(exc)

    def bind(self, ctx: BindContext) -> Callable:
        if ctx.target is not None and (
            getattr(ctx.target, "is_output_batched", False)
            or getattr(ctx.target, "is_input_batched", False)
        ):
            raise DataChainParamsError(
                "evals.judge() processes one row at a time; use .map()"
            )
        model = _resolve_model(self.llm, ctx.settings, op="evals.judge()")
        llm_params = _snapshot_llm_params(ctx.settings.llm_params)
        config_hash = self.identity(model, llm_params)
        spec = replace(
            self,
            fallback=_snapshot_fallback(self.fallback),
            params=_snapshot(self.params),
        )
        params = _lazy_params(llm_params, spec.params)
        return _bind_single_runner(
            spec.context_col is not None,
            config_hash,
            lambda value, context: spec._run(model, params, value, context),
            return_type=Score,
            name="evals_judge",
        )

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
            `Windowed(...)` for custom settings) scans text in overlapping
            chunks.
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
        A `Score` column with `value`, `status` (`"ok"`, `"abstain"`, `"error"`),
        and `reason`.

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
        params=params,
    )
