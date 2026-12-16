from collections.abc import Sequence
from typing import Any

from datachain.llm.content import DEFAULT_FRAMES, DEFAULT_MAX_EDGE, Media
from datachain.llm.engine import LLMError
from datachain.llm.spec import (
    ColInput,
    LLMConfigError,
    LLMSpec,
    OnError,
    UsageSpec,
    _warn_include_usage,
)
from datachain.llm.types import Usage


def complete(
    col: ColInput,
    prompt: str | None = None,
    *,
    schema: Any = None,
    context: str | None = None,
    type: Media | None = None,
    llm: str | None = None,
    retries: int = 1,
    fallback: str | list[str] | None = None,
    include_usage: bool = False,
    frames: int = DEFAULT_FRAMES,
    max_edge: int = DEFAULT_MAX_EDGE,
    on_error: OnError = "raise",
    **params: Any,
) -> LLMSpec:
    """Generate text or extract a structured object from one or more columns.

    Output is ``str`` when no ``schema`` is given and the Pydantic ``schema`` model
    when it is. A ``list[Model]`` schema returns many items: use ``.flat_map()``
    (or ``.gen()`` to drop parent columns) to fan them out one row each, or
    ``.map()`` to keep them as one ``list[Model]`` column.

    Args:
        col (str | Sequence[str] | Mapping[str, str]): Input column, ordered
            sequence of columns, or ``{label: column}`` mapping. Each column's
            type decides its encoding (text files and strings as text,
            images/frames as vision input, ``VideoFragment`` as sampled frames);
            for raw ``bytes`` or an untyped ``File`` in a single column set
            ``type``. See the Inputs section.
        prompt (str | None): Instruction text added before the input.
        schema (type | None): Pydantic model (or ``list[Model]``) for structured
            output. When omitted, the output is plain ``str``.
        context (str | None): Column whose value is serialized into the prompt.
        type ("text" | "image" | "document" | None): Override how a single
            ``col`` is encoded. Needed for raw ``bytes`` or an untyped ``File``:
            e.g. ``type="image"`` for an image-bytes column, ``type="document"``
            for a PDF (sent to a document-capable model).
        llm (str | None): Per-call model override, taking precedence over
            ``settings(llm=...)``.
        retries (int): Transient and schema-validation retry budget.
        fallback (str | list[str] | None): Model string(s) tried if the primary
            model fails.
        include_usage (bool): Deprecated; pass ``usage=llm.usage()`` in the
            same ``.map()`` instead. When True, returns a tuple
            ``(value, dc.llm.Usage)``.
        frames (int): Frames sampled from each ``VideoFragment`` input.
        max_edge (int): Longest side, in pixels, of each sampled video frame.
        on_error ("raise" | "null"): ``"null"`` stores ``None`` for a row whose
            input cannot be read, whose output cannot be parsed, or that hits a
            transient provider error (no rows in ``.gen()``) and logs a warning,
            instead of failing the whole job. Fatal configuration, auth,
            not-found, and invalid-request errors still raise immediately.
        params (Any): Extra arguments forwarded to the underlying model call.

    Returns:
        LLMSpec: A spec used inside ``.map()`` (1:1) or ``.flat_map()`` /
            ``.gen()`` (1:N).

    Example:
        ```py
        .map(scene=llm.complete("file", schema=Scene))
        .flat_map(chunk=llm.complete("file", schema=list[Chunk], prompt="split"))
        ```
    """
    _warn_include_usage(include_usage)
    return LLMSpec(
        kind="complete",
        col=col,
        prompt=prompt,
        schema=schema,
        context_col=context,
        type=type,
        llm=llm,
        retries=retries,
        fallback=fallback,
        include_usage=include_usage,
        frames=frames,
        max_edge=max_edge,
        on_error=on_error,
        params=params,
    )


def classify(
    col: ColInput,
    into: Sequence[str],
    prompt: str | None = None,
    *,
    context: str | None = None,
    type: Media | None = None,
    llm: str | None = None,
    retries: int = 1,
    fallback: str | list[str] | None = None,
    include_usage: bool = False,
    frames: int = DEFAULT_FRAMES,
    max_edge: int = DEFAULT_MAX_EDGE,
    on_error: OnError = "raise",
    **params: Any,
) -> LLMSpec:
    """Categorize one or more columns into exactly one of the given labels.

    Args:
        col (str | Sequence[str] | Mapping[str, str]): Input column, sequence of
            columns, or ``{label: column}`` mapping passed to the model.
        into (list[str]): Allowed categories; the output is constrained to one.
        prompt (str | None): Optional extra guidance added to the instruction.
        context (str | None): Column whose value is serialized into the prompt.
        type ("text" | "image" | "document" | None): Override how a single ``col``
            is encoded (see ``complete``).
        llm (str | None): Per-call model override.
        retries (int): Transient and schema-validation retry budget.
        fallback (str | list[str] | None): Model string(s) tried on failure.
        include_usage (bool): Deprecated; pass ``usage=llm.usage()`` in the
            same ``.map()`` instead. See ``complete`` for ``frames``,
            ``max_edge``, ``on_error``, and ``params``.

    Returns:
        LLMSpec: A spec whose output type is ``str``.
    """
    if isinstance(into, str):
        raise ValueError(  # noqa: TRY004 - a config value error, not a type guard
            "llm.classify(into=...) expects a list of categories, not a single string"
        )
    _warn_include_usage(include_usage)
    return LLMSpec(
        kind="classify",
        col=col,
        prompt=prompt,
        into=list(into),
        context_col=context,
        type=type,
        llm=llm,
        retries=retries,
        fallback=fallback,
        include_usage=include_usage,
        frames=frames,
        max_edge=max_edge,
        on_error=on_error,
        params=params,
    )


def score(
    col: ColInput,
    prompt: str | None = None,
    *,
    context: str | None = None,
    type: Media | None = None,
    llm: str | None = None,
    retries: int = 1,
    fallback: str | list[str] | None = None,
    include_usage: bool = False,
    frames: int = DEFAULT_FRAMES,
    max_edge: int = DEFAULT_MAX_EDGE,
    on_error: OnError = "raise",
    **params: Any,
) -> LLMSpec:
    """Numeric scoring of one or more columns against a prompt.

    Args:
        col (str | Sequence[str] | Mapping[str, str]): Input column, sequence of
            columns, or ``{label: column}`` mapping passed to the model.
        prompt (str | None): The scoring criterion (e.g. ``"accident risk 0..1"``).
        context (str | None): Column whose value is serialized into the prompt.
        type ("text" | "image" | "document" | None): Override how a single ``col``
            is encoded (see ``complete``).
        llm (str | None): Per-call model override.
        retries (int): Transient and schema-validation retry budget.
        fallback (str | list[str] | None): Model string(s) tried on failure.
        include_usage (bool): Deprecated; pass ``usage=llm.usage()`` in the
            same ``.map()`` instead. See ``complete`` for ``frames``,
            ``max_edge``, ``on_error``, and ``params``.

    Returns:
        LLMSpec: A spec whose output type is ``float``.
    """
    _warn_include_usage(include_usage)
    return LLMSpec(
        kind="score",
        col=col,
        prompt=prompt,
        context_col=context,
        type=type,
        llm=llm,
        retries=retries,
        fallback=fallback,
        include_usage=include_usage,
        frames=frames,
        max_edge=max_edge,
        on_error=on_error,
        params=params,
    )


def embed(
    col: str,
    *,
    llm: str | None = None,
    retries: int = 1,
    fallback: str | list[str] | None = None,
    include_usage: bool = False,
    on_error: OnError = "raise",
    **params: Any,
) -> LLMSpec:
    """Embed a column into a vector.

    Args:
        col (str): Input column to embed.
        llm (str | None): Per-call embedding-model override.
        retries (int): Transient retry budget.
        fallback (str | list[str] | None): Model string(s) tried on failure.
        include_usage (bool): Deprecated; pass ``usage=llm.usage()`` in the
            same ``.map()`` instead. Embeddings report no output tokens, so
            ``output_tokens`` stays 0. See ``complete`` for ``on_error`` and
            ``params``.

    Returns:
        LLMSpec: A spec whose output type is ``list[float]``.
    """
    _warn_include_usage(include_usage)
    return LLMSpec(
        kind="embed",
        col=col,
        llm=llm,
        retries=retries,
        fallback=fallback,
        include_usage=include_usage,
        on_error=on_error,
        params=params,
    )


def usage(signal: str | None = None) -> UsageSpec:
    """Record token counts, model, and cost for LLM calls in `.map()` / `.fill_map()`.

    Pass `usage=llm.usage()` alongside one or more `dc.llm.*` or
    `dc.evals.judge()` entries to sum their usage per row into a typed
    `Usage` column, or pass a sibling column name (e.g.
    `grade_usage=llm.usage("grade")`) to capture that call's usage on its own.

    Args:
        signal (str | None): Optional sibling column name in the same `.map()` or
            `.fill_map()`. When omitted, sums usage across all LLM and judge
            entries in that call.

    Returns:
        UsageSpec: A spec whose output column type is `Usage`.

    Example:
        ```py
        from datachain import evals, llm

        scored = chain.settings(llm="openai/gpt-4o-mini").map(
            summary=llm.complete("text", "Summarize"),
            grade=evals.judge("summary", "Is the summary accurate?"),
            cost=llm.usage(),
            grade_usage=llm.usage("grade"),
        )
        known_usd = scored.sum("cost.cost_usd")
        ```
    """
    return UsageSpec(signal=signal)


__all__ = [
    "LLMConfigError",
    "LLMError",
    "LLMSpec",
    "Usage",
    "UsageSpec",
    "classify",
    "complete",
    "embed",
    "score",
    "usage",
]
