---
title: Python Operations
---

# Python Operations

These operations run functions on records in a chain. Use them when you need file content, ML models, or LLM calls. For everything else, use [data operations](operations.md).

## Operation types

### Mapper: map()

Runs a function once per record. Returns data added to the same record.

```python
import datachain as dc
from pydantic import BaseModel

class Analysis(BaseModel):
    sentiment: str
    confidence: float
    topics: list[str]

def analyze(file: dc.File, client) -> Analysis:
    resp = client.messages.create(model="claude-sonnet-4-6", ...)
    return Analysis.model_validate_json(resp.content[0].text)
```

### Batch mapper: batch_map()

Runs a function on a batch of records per call, such as a model that encodes many images at once, and adds one result to each record. See [Batched Inference](batch-inference.md).

### Conditional mapper: fill_map()

Python counterpart to [`fillna()`](operations.md#fill-missing-values-fillna). Runs functions only on rows where the target column is missing (`None`, or `NaN` for `float`) or where `where=<expr>` is `True`, keeping existing values untouched to avoid redundant compute or LLM calls. For multiple existing columns without `where`, chain `.fill_map(...)` calls.

```python
chain = dc.read_values(
    query=["hi", "hello", "hey"],
    label=["cached", None, "old"],
    score=[0.9, None, 0.2],
)

chain = chain.fill_map(label=lambda query: f"new:{query}")
# label: ["cached", "new:hello", "old"]

chain = chain.fill_map(where=dc.C("score") < 0.5, label=lambda query: f"retry:{query}")
# label: ["cached", "new:hello", "retry:hey"]
```

### Flat mapper: flat_map()

Expands each record into multiple records while keeping all existing columns — one PDF yields many chunks, one image yields many detections. Functions passed to `flat_map()` can either yield items (`-> Iterator[T]`) or return a list (`-> list[T]`); in contrast, `map()` is strictly 1:1 (returning `list[T]` keeps a single list column, and generators/iterators are rejected). Use `keep_empty=True` to keep parent rows that yield zero items, and `index=` to add a 0-based per-parent item index.

```python
from collections.abc import Iterator

import datachain as dc
from pydantic import BaseModel


class Chunk(BaseModel):
    text: str
    embeddings: list[float]


def split_pdf(file: dc.File) -> Iterator[Chunk]:
    for page in extract_pages(file):
        yield Chunk(text=page.text, embeddings=embed(page.text))


chain = (
    dc.read_storage("s3://docs/*.pdf")
    .flat_map(chunk=split_pdf, index="page_idx")
    .save("chunks")
)
```

### Generator: gen() (Advanced)

Like `flat_map()`, expands one record into multiple records, but **replaces** the schema with only the newly produced columns (dropping parent columns). Use `gen()` when you deliberately want a fresh schema — for example, self-contained sub-file models that already carry the parent file (`VideoFrame`, `VideoFragment`, `AudioFragment`), or exploding a manifest/archive file into clean records before `merge()`.

```python
chain = (
    dc.read_storage("s3://bucket/videos/", type="video")
    .gen(frame=lambda file: file.get_frames(step=30), output=dc.VideoFrame)
    .save("video_frames")
)
```

### Aggregator: agg()

Groups records by a key, then produces output records per group.

```python
import datachain as dc


def group_messages(text, sender) -> Iterator[Dialog]:
    yield Dialog(text="\n".join(text))


chain = dc.read_csv("s3://logs.csv").agg(
    dialog=group_messages, partition_by="session_id"
)
```

## Column Naming

The new column name is the keyword assigned in the call:

```python
chain = chain.map(embedding=clip_image_embedding)
```

Here, `embedding` becomes the new column name.

## Auto-Inference

DataChain infers parameters from the function signature and output types from return type hints. The input column is always `file` regardless of modality.

**Always annotate function return types.** Missing return type annotations default to `str` and crash at runtime. This is the single most common source of production failures.

```python
# GOOD: explicit return type
def classify(file: dc.File) -> str:
    return "positive"


# BAD: no return type -- defaults to str, crashes with non-string returns
def classify(file):
    return 0.95  # runtime error
```

Use `params=` only for nested column binding:

```python
chain.map(ext=lambda path: path.rsplit(".", 1)[-1], params=["file.path"])
```

## Setup for Expensive Resources

When a Python function needs an expensive resource (model, tokenizer, API client), pass a factory to `.setup()` to initialize it once per process (in Studio, once per task in each process):

```python
from transformers import Pipeline, pipeline
import datachain as dc


def caption_image(file: dc.File, pipeline: Pipeline) -> str:
    image = file.read().convert("RGB")
    return pipeline(image)[0]["generated_text"]


chain = (
    dc.read_storage("gs://bucket/images/", type="image", anon=True)
    .limit(5)
    .settings(cache=True)
    .setup(
        pipeline=lambda: pipeline(
            "image-to-text", model="Salesforce/blip-image-captioning-large"
        )
    )
    .map(caption=caption_image)
)
```

The keyword argument name in `.setup()` must match the parameter name in the function. The lambda runs on first use in each process, and in Studio again for every task.

For local execution, you can pass an existing client directly with `.setup(client=client)` or mix values and factories with `.setup(client=client, model=load_model)`. DataChain treats any callable as a zero-argument factory. To pass a callable object itself, use `.setup(model=lambda: model)`.

Parallel execution sends a copy of each direct value to each worker. For large models or clients that cannot be serialized, create them on the worker with a factory:

```python
import httpx
import datachain as dc


def fetch_enrichment(file: dc.File, client: httpx.Client) -> str:
    resp = client.post("https://api.example.com/classify", content=file.read_bytes())
    resp.raise_for_status()
    return resp.json()["category"]


chain = (
    dc.read_storage("s3://docs/")
    .setup(client=lambda: httpx.Client(timeout=30.0))
    .settings(parallel=4)
    .map(category=fetch_enrichment)
)
```

!!! tip "Built-in LLM operations"
    For LLM inference, classification, scoring, structured extraction, and judging, you don't need `.setup()` client boilerplate — use [`dc.llm.*` and `dc.evals.*`](llm-and-evals.md) directly with `.settings(llm="provider/model")`.

## Class-Based Lifecycle

When `.setup()` is not enough (you need `teardown()`, shared mutable state across records, or multi-resource initialization), use the `dc.Mapper`, `dc.BatchMapper`, `dc.Generator` (for `gen()` and `flat_map()`), and `dc.Aggregator` base classes:

```python
import datachain as dc


class ImageEncoder(dc.Mapper):
    def setup(self):
        self.model = load_model("ViT-B-32")

    def process(self, file):
        return self.model.encode(file.read())

    def teardown(self):
        del self.model
```

Use class-based operations sparingly; `.setup()` covers most cases.

## Execution and Scale

By default, Python operations run in one process. Add `.settings(parallel=True)` for expensive Python functions:

```python
import datachain as dc

chain = (
    dc.read_storage("s3://mybucket/dir1")
    .settings(parallel=8, workers=60)  # ask for 60 workers, up to 8 processes each
    .map(emb=image_to_embedding)
    .save("img_emb")
)
```

## Multiple Signals Per `map()`

`map()` accepts multiple keyword-function pairs, each producing one output signal. All functions run in one pass over the rows, so this is faster than chaining separate `.map()` calls:

```python
chain.map(
    stem=lambda name: name.rsplit(".", 1)[0],
    ext=lambda name: name.rsplit(".", 1)[1],
)
```

Each function's return type annotation defines the signal's type (defaults to `str` if unannotated).

If one function's parameter name matches another's output name, it receives that function's result instead of a row column. Kwarg order doesn't matter; cycles raise `ValueError`:

```python
chain.map(
    stem=lambda name: name.rsplit(".", 1)[0],
    upper=lambda stem: stem.upper(),  # receives stem's output
)
```

For related fields produced together (e.g. by one LLM call), return a Pydantic model instead:

```python
from pydantic import BaseModel


class Result(BaseModel):
    label: str
    confidence: float


chain.map(result=classify)
```

A function that returns a tuple is the exception. In the keyword form its parts are split into suffixed signals (`res_0`, `res_1`, ...) with no error, so name them explicitly with `output`:

```python
def split(text) -> tuple[str, float]: ...


chain.map(res=split)  # res_0: str, res_1: float
chain.map(split, output={"label": str, "score": float})  # label, score
```

## Complete Examples

### Image Captioning

Read images from storage, load a HuggingFace model once per process, caption each image, save as a versioned dataset:

```python
from transformers import pipeline
import datachain as dc

chain = (
    dc.read_storage("s3://bucket/images/", type="image")
    .settings(parallel=8, cache=True)
    .setup(
        pipe=lambda: pipeline(
            "image-to-text", model="Salesforce/blip-image-captioning-large"
        )
    )
    .map(
        caption=lambda file, pipe: pipe(file.read().convert("RGB"))[0]["generated_text"]
    )
    .save("image_captions")
)
```

### Combining Python UDFs with Built-in LLM Operations

Built-in [`dc.llm.*`](llm-and-evals.md#llm-operations-dcllm), [`dc.checks.*`](llm-and-evals.md#deterministic-checks-dcchecks), and [`dc.evals.judge()`](llm-and-evals.md#llm-as-a-judge-dcevalsjudge) operations compose with ordinary Python UDFs in the same `.map()` pass, with automatic typing, caching, and token/cost tracking:

```python
from pydantic import BaseModel
import datachain as dc


class Analysis(BaseModel):
    sentiment: str
    confidence: float
    topics: list[str]


def word_count(file: dc.TextFile) -> int:
    return len(file.read().split())


chain = (
    dc.read_storage("s3://docs/", type="text")
    .settings(llm="anthropic/claude-haiku-4-5", parallel=4)
    .map(
        word_count=word_count,
        analysis=dc.llm.complete(
            "file",
            "Extract sentiment, confidence (0..1), and key topics.",
            schema=Analysis,
            on_error="null",
        ),
        usage=dc.llm.usage(),
    )
    .save("document_analyses")
)
```

See [LLM, Checks, and Evals](llm-and-evals.md) for classification, multimodal inputs, zero-token checks, cost tracking, and arm comparisons.
