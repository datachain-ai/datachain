---
title: Getting Started with Python
---

# Getting Started with Python

## Installation

=== "pip"

    ```bash
    pip install datachain
    ```

=== "uv"

    ```bash
    uv add datachain
    ```

## Selecting files using JSON metadata

A storage consists of images of cats and dogs
(`dog.1048.jpg`, `cat.1009.jpg`), annotated with
ground truth and model inferences in the _`json-pairs`_ format, where
each image has a matching JSON file like `cat.1009.json`:

``` json
{
    "class": "cat", "id": "1009", "num_annotators": 8,
    "inference": {"class": "dog", "confidence": 0.68}
}
```

Example of downloading only _`high-confidence cat`_ inferred images
using JSON metadata:

``` py
import datachain as dc

meta = dc.read_json("gs://datachain-demo/dogs-and-cats/*json", column="meta", anon=True)
images = dc.read_storage("gs://datachain-demo/dogs-and-cats/*jpg", anon=True)

# Derive join key in SQL ("cat.1009.jpg" -> "1009") without downloading image files
images_id = images.mutate(id=dc.func.path.file_ext(dc.func.path.file_stem("file.path")))
annotated = images_id.merge(meta, on="id", right_on="meta.id")

likely_cats = annotated.filter(
    (dc.C("meta.inference.confidence") > 0.93)
    & (dc.C("meta.inference.class_") == "cat")
)
likely_cats.to_storage("high-confidence-cats/", signal="file")
```

## Data curation with a local AI model

Batch inference with a simple sentiment model using the
`transformers` library:

``` shell
pip install transformers
```

Note, `transformers` works only if `torch`, `tensorflow` >= 2.0, or `flax` are installed.

The code below downloads files from the cloud, initializes the model once per worker process with `.setup()`, and runs batched inference with `.batch_map()`. All files with a positive sentiment detected are then copied to the local directory.

``` py
from transformers import pipeline
import datachain as dc


def load_classifier():
    return pipeline(
        "sentiment-analysis",
        device="cpu",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    )


def is_positive_dialogue_ending(file: list[dc.TextFile], classifier) -> list[bool]:
    endings = [f.read()[-512:] for f in file]
    return [res["label"] == "POSITIVE" for res in classifier(endings)]


chain = (
    dc.read_storage("gs://datachain-demo/chatbot-KiT/", type="text", anon=True)
    .settings(parallel=4, cache=True)
    .setup(classifier=load_classifier)
    .batch_map(is_positive=is_positive_dialogue_ending, batch=16)
    .save("file_response")
)

positive_chain = chain.filter(dc.C("is_positive") == True)
positive_chain.to_storage("./output")

print(f"{positive_chain.count()} files were exported")
```

13 files were exported

``` shell
$ ls output/datachain-demo/chatbot-KiT/
15.txt 20.txt 24.txt 27.txt 28.txt 29.txt 33.txt 37.txt 38.txt 43.txt ...
$ ls output/datachain-demo/chatbot-KiT/ | wc -l
13
```

## LLM judging and structured extraction

DataChain ships built-in [`dc.llm`](../guide/llm-and-evals.md#llm-operations-dcllm) and [`dc.evals`](../guide/llm-and-evals.md#evaluations-dcevals) operations routed via LiteLLM, so you can judge dialogs, extract typed Pydantic models, and track token usage without writing raw provider boilerplate.

Set credentials for any LiteLLM-supported provider (for example `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`):

``` shell
export OPENAI_API_KEY=your_key
```

In the example below, we evaluate the [publicly available](https://radar.kit.edu/radar/en/dataset/FdJmclKpjHzLfExE.ExpBot%2B-%2BA%2Bdataset%2Bof%2B79%2Bdialogs%2Bwith%2Ban%2Bexperimental%2Bcustomer%2Bservice%2Bchatbot) chatbot dialogs with `dc.evals.judge()` and extract a structured Pydantic summary with `dc.llm.complete()`, capturing token counts and USD spend automatically via `dc.llm.usage()`:

``` py
from pydantic import BaseModel
import datachain as dc


class DialogSummary(BaseModel):
    topic: str
    resolved: bool
    summary: str


chain = (
    dc.read_storage("gs://datachain-demo/chatbot-KiT/", type="text", anon=True)
    .settings(llm="openai/gpt-4o-mini", parallel=4, cache=True)
    .map(
        grade=dc.evals.judge("file", "Was this customer support dialog successful?"),
        summary=dc.llm.complete("file", "Summarize this dialog.", schema=DialogSummary),
        usage=dc.llm.usage(),
    )
    .save("dialog_evals")
)

chain.select("file.path", "grade.value", "summary.topic", "usage.cost_usd").show(5)

successful = chain.filter((dc.C("grade.status") == "ok") & (dc.C("grade.value") == 1.0))
successful.to_storage("./output_successful", signal="file")
print(f"{successful.count()} / {chain.count()} dialogs were successful")
```

## Iterating over saved Python objects

In the previous examples, datasets were saved in the project's `.datachain` folder — metadata in SQLite (`.datachain/db`) and dataset rows as Parquet files in `.datachain/datasets/` (see [how DataChain finds it](../guide/env.md#project-files)), queried locally by in-memory DuckDB or centrally in Studio via ClickHouse. These datasets were automatically versioned and can be accessed using `dc.read_dataset("dataset_name")`.

When you want to keep a versioned dataset directly in your own open Parquet, Lance, or CSV files instead (with zero vendor lock-in), pass `to=`:

``` py
# Writes runs/dialog_evals/1.0.0.parquet (or use an s3://bucket/... URI)
chain.save("dialog_evals_export", to="runs/dialog_evals")
```

See [Datasets in your files](../guide/datasets.md#datasets-in-your-files) for target rules and `dc.register_dataset()`.

Here is how to retrieve a saved dataset and iterate over the typed Pydantic objects out of memory:

``` py
import datachain as dc

chain = dc.read_dataset("dialog_evals")

for file, grade, summary, usage in chain.limit(5).to_iter(
    "file", "grade", "summary", "usage"
):
    print(
        f"{file.get_fs_path()}: score={grade.value} ({grade.status}), "
        f"topic={summary.topic}, tokens={usage.input_tokens + usage.output_tokens}"
    )
```

## Vectorized analytics over saved objects

Queries on nested fields of saved Pydantic models (`Score`, `DialogSummary`, `Usage`) run inside the Query Engine without deserializing Python objects. For example, sum total token usage and API spend recorded by `dc.llm.usage()`:

``` py
import datachain as dc

chain = dc.read_dataset("dialog_evals")

((rows, known_usd, total_in, total_out),) = chain.group_by(
    rows=dc.func.count(),
    known_usd=dc.func.sum("usage.cost_usd"),
    total_in=dc.func.sum("usage.input_tokens"),
    total_out=dc.func.sum("usage.output_tokens"),
).to_list("rows", "known_usd", "total_in", "total_out")
print(
    f"Known spend: ${known_usd or 0.0:.4f} "
    f"({total_in or 0:,} in / {total_out or 0:,} out tokens) "
    f"across {rows} dialogs"
)
```

## PyTorch data loader

Chain results can be exported or passed directly to PyTorch dataloader.
For example, if we are interested in passing image and a label based on
file name suffix, the following code will do it:

``` py
from torch.utils.data import DataLoader
from transformers import CLIPProcessor

import datachain as dc

processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

chain = (
    dc.read_storage("gs://datachain-demo/dogs-and-cats/", type="image", anon=True)
    .map(label=lambda name: name.split(".")[0], params=["file.path"])
    .select("file", "label")
    .to_pytorch(
        transform=processor.image_processor,
        tokenizer=processor.tokenizer,
    )
)

loader = DataLoader(chain, batch_size=1)
```

## Next Steps

- [LLM, Checks, and Evals](../guide/llm-and-evals.md): structured LLM extraction, zero-token checks, judges, and arm comparisons
- [Concepts](../concepts/index.md): understand the Dataset DB, Datasets, and the dual engine
- [Examples](../examples.md): more code examples and notebooks
- [Guides](../guide/index.md): in-depth coverage of every capability
