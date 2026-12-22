# LLM Operations

`datachain.llm` provides named LLM operations over chain columns, parallel to
[`datachain.func`](func.md). Where `func` runs directly in the query engine, `llm` calls a model:
each operation runs one (expensive) model call per row and materializes the result
as a typed, cached, lineage-tracked column.

Use each operation inside the matching verb (`.map()` for 1:1, `.flat_map()` — or `.gen()` to drop parent columns — for 1:N);
the output column is typed automatically, with no `output=` needed. A
`schema=list[Model]` returns many items: fan them out with `.flat_map()` (one row each,
keeping parent columns) or keep them as one `list[Model]` column with `.map()`.

## Quickstart

```python
import datachain as dc
from pydantic import BaseModel


class Scene(BaseModel):
    objects: list[str]
    risk: float


(
    dc.read_storage("s3://frames", type="image")
    .settings(llm="anthropic/claude-haiku-4-5")
    .map(topic=dc.llm.classify("file", into=["accident", "normal"]))  # -> str | None
    .map(risk=dc.llm.score("file", "accident risk 0..1"))  # -> float | None
    .map(scene=dc.llm.complete("file", schema=Scene))  # -> Scene | None
    .save("frames")
)
```

## Inputs

A column value is sent to the model as **text**, an **image**, or a **document**.
Its **type** decides the encoding automatically, so loading a column with the
matching `read_storage(type=...)` is usually all you need:

| Column type | Sent as |
|---|---|
| `str`, Pydantic model | text (a model → JSON) |
| `TextFile` (`type="text"`) | text |
| `ImageFile` (`type="image"`), video frame | image (needs a vision model) |
| `VideoFragment` | `frames` sampled images, each after a `[video t=1.25s]` label |
| `File` (untyped) | text (`read_text`; errors if the bytes are binary) |
| `bytes` | text (errors if not UTF-8) |
| `AudioFile` / `VideoFile` | error; decode first (a fragment, frames, or a transcript) |

```python
# ImageFile is encoded as an image automatically; no type= needed:
(
    dc.read_storage("s3://bucket/imgs/", type="image")
    .settings(llm="anthropic/claude-haiku-4-5")
    .map(cap=dc.llm.complete("file"))
)
```

`type=` is an override for when the type is ambiguous (raw `bytes` or an untyped
`File`) or for a PDF (there is no document file type). Its values line up with
`read_storage`'s `type` (`text`, `image`), plus `document` for PDF input:

```python
.map(cap=dc.llm.complete("frames", type="image"))   # raw bytes / untyped File -> image
.map(ext=dc.llm.complete("file", type="document"))  # File / bytes -> PDF (document-capable model)
```

Rules to keep in mind:

- A `type` mismatch (`type="image"` on non-image bytes, `type="document"` on
  a non-PDF) raises a clear error when the row is processed.
- `type` is the send modality (aligned with `read_storage`'s `type`), distinct
  from an object's `content_type` (its exact MIME type, e.g. `image/png`).
- A `str` is sent **verbatim**, so a column holding a *path* sends the path, not the
  file's contents; read it as a `File` (`read_storage(...)`) to send the content.
- `type="document"` covers "summarize/extract from this PDF"; heavy document work
  (chunk by section or clause, pull embedded figures) is better done by decoding
  first, then `llm.*`.
- A `None` (missing) input skips the model call and yields `None`, so an `llm.*`
  output column is always optional. In `.flat_map()` / `.gen()` a `None` input emits no rows (or `None` with `flat_map(..., keep_empty=True)`).

`embed` takes text only (`str`, `TextFile`, or a model); embedding an image or
document raises. Embed a text column or a caption you generated, then vector-search:

```python
.map(vec=dc.llm.embed("caption"))  # -> list[float] | None
```

### Video

A `VideoFragment` is sampled at `frames` evenly spaced timestamps across
`[start, end)` (default `8`), resized to `max_edge` px on the longest side
(default `768`), and sent as timestamp-labeled JPEGs:

```python
.map(verdict=dc.llm.classify("clip", into=["ok", "unsafe"], frames=16))
```

### Multiple columns

If the model needs more than one column at once (for example, two cameras and a
text note), pass a list of column names—or a `{label: column}` dict to give each
input a short label:

```python
.map(verdict=dc.llm.classify(
    {"top": "videos.top", "wrist": "videos.wrist", "notes": "notes"},
    into=["ok", "unsafe"],
    frames=16,
))
```

This works in `complete`, `classify`, and `score`. Any `None` column is skipped;
if all of them are `None`, the model call is skipped.

## Model selection

The model is chosen once with `.settings(llm="provider/model")` and inherited by
every operation below it. A per-call `llm=` argument overrides it for that call.

Routing is handled by [LiteLLM](https://docs.litellm.ai), so any provider-prefixed
string works: `anthropic/claude-haiku-4-5`, `openai/gpt-5-mini`,
`bedrock/anthropic.claude-haiku-4-5`, `vertex_ai/gemini-2.0-flash`, etc.
Credentials are read from the environment / cloud IAM by default; pass them
explicitly with `.settings(llm_params=...)`. A dict of params is part of the cache
key; a callable (resolved per worker, e.g. for secrets) is not, so put
output-affecting params in the dict form or in per-call keyword arguments.

## Token usage

Add `usage=dc.llm.usage()` in the same `.map()` to capture token counts, model, and
cost alongside any `dc.llm.*` or `dc.evals.judge()` call—without changing the
value column's type or leaving keyword `.map()` syntax:

```python
import datachain as dc

chain = chain.map(
    scene=dc.llm.complete("file", schema=Scene),
    grade=dc.evals.judge("scene", "Is the scene valid?"),
    cost=dc.llm.usage(),  # sum of all LLM calls in this .map()
    grade_usage=dc.llm.usage("grade"),  # or a single call's Usage (keeps .model)
)
```

`Usage` records `input_tokens`, `output_tokens`, `model` (the provider's
reported model, showing when a `fallback` answered), `cache_read_tokens`,
`reasoning_tokens`, and `cost_usd`. Aggregate on it afterwards:

```python
chain.sum("cost.input_tokens")
chain.sum("cost.cost_usd")  # sums known costs (rows with cost_usd=None are skipped)
# or per group:
chain.group_by(in_tok=dc.func.sum("cost.input_tokens"), partition_by="group")
```

Notes:

- Embeddings report no output tokens, so `output_tokens` stays 0.
- In `.flat_map()` / `.gen()` (1:N) a call's usage is attributed to one emitted row and zero on
  the rest, so summing it counts each call once (a naive `sum` is correct).
- `cost_usd` is `None` when no call ran on the row, pricing is unavailable, or a
  call failed without returning usage. `chain.sum("cost.cost_usd")` ignores `None`
  rows; check `chain.filter(dc.C("cost.cost_usd").is_(None)).count()` if you need a
  strict total.
- `include_usage=True` on `llm.*` is deprecated; use `dc.llm.usage()` instead. For
  1:N list schemas with usage, materialize the list and usage first with `.map()`,
  sum `usage` at call grain, then fan out items natively with `.unnest()`:

```python
mapped = chain.map(
    items=dc.llm.complete("file", schema=list[Chunk], prompt="split"),
    usage=dc.llm.usage(),
).save("chunks_raw")
total_in = mapped.sum("usage.input_tokens")
chunks = mapped.unnest("items", output="chunk")
```

- Transient provider errors are retried by LiteLLM (with backoff); structured
  output relies on the provider's response_format and is not re-asked on a bad
  parse (that raises a clear error).

## Scaling and caching

A model call is the most expensive step, and each worker processes rows
sequentially, so throughput comes from more workers: `.settings(parallel=N)` for N
processes on one machine, `.settings(workers=N)` to distribute.

Reliability is layered:

- **File data**: DataChain prefetches inputs (overlapping downloads with in-flight
  calls), caches them, and retries transient fetch errors; tune with
  `.settings(prefetch=N)`.
- **Model calls**: guarded per call with `retries=` and `fallback=`.
- **Rows**: pass `on_error="null"` (default `"raise"`) to log a warning and store
  `None` (emit no rows in `.gen()`) on unreadable inputs or failed calls.

Materialized `llm.*` columns are cached and versioned, so re-running a chain reads
the stored result instead of re-calling the model; the cache invalidates when any
output-affecting input changes (model, prompt, schema, the input column, `type`,
`frames`, `max_edge`, `on_error`, params, ...).

## No fused predicate

There is intentionally no `llm.if` / fused filter. Materialize a column with an
`llm.*` operation (cached and versioned), then filter on it with a plain
`.filter()`, a cheap recall, not a model rerun. Prefer a continuous score over a
hard boolean so re-thresholding stays free:

```python
.map(spoiler_score=dc.llm.score("file", "likelihood this is a spoiler, 0..1"))
.filter(dc.C("spoiler_score") > 0.7)
```

## Functions

::: datachain.llm.complete

::: datachain.llm.classify

::: datachain.llm.score

::: datachain.llm.embed

::: datachain.llm.usage

::: datachain.llm.Usage
