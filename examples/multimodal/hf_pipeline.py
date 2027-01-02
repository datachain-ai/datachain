"""
To install the required dependencies:

  uv pip install "datachain[examples]"

HuggingFace pipeline model zoo demo.
Runs various HuggingFace pipelines on images, audio, and text data using
`.batch_map()` and a typed Pydantic `BaseModel` output.
"""

# NOTE: also need to install ffmpeg binary
import json
import os
import subprocess

import torch
from pydantic import BaseModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Pipeline, pipeline

import datachain as dc

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"


class PipelineResult(BaseModel):
    raw_json: str
    num_items: int


def process_batch(
    file: list[dc.File],
    pipeline: Pipeline,
    args: dict,
) -> list[PipelineResult]:
    inputs = [f.read() for f in file]
    outputs = pipeline(inputs, **args)
    # Given N inputs, HF pipelines return a list of N per-item outputs.
    # Only wrap if a pipeline returns a non-list or flat multi-item list for N == 1.
    if len(inputs) == 1 and (not isinstance(outputs, list) or len(outputs) != 1):
        outputs = [outputs]
    return [
        PipelineResult(
            raw_json=json.dumps(item),
            num_items=len(item) if isinstance(item, list) else 1,
        )
        for item in outputs
    ]


image_source = "gs://datachain-demo/dogs-and-cats/"
audio_source = "gs://datachain-demo/speech-emotion-recognition-dataset/"
text_source = "gs://datachain-demo/nlp-cnn-stories"

device = "cuda" if torch.cuda.is_available() else "cpu"


if __name__ == "__main__":
    print("** HuggingFace pipeline model zoo demo **")
    print("\nZero-shot object detection and classification:")
    (
        dc.read_storage(image_source, anon=True, type="image")
        .filter(dc.C("file.path").glob("*.jpg"))
        .limit(1)
        .setup(
            pipeline=lambda: pipeline(model="google/owlv2-base-patch16", device=device),
            args=lambda: {"candidate_labels": ["cat", "dog", "squirrel", "unknown"]},
        )
        .batch_map(result=process_batch, batch=4)
        .show()
    )

    print("\nNot-safe-for-work image detection:")
    (
        dc.read_storage(image_source, anon=True, type="image")
        .filter(dc.C("file.path").glob("*.jpg"))
        .limit(1)
        .setup(
            pipeline=lambda: pipeline(
                model="Falconsai/nsfw_image_detection", device=device
            ),
            args=dict,
        )
        .batch_map(result=process_batch, batch=4)
        .show()
    )

    print("\nAudio emotion classification:")
    try:
        subprocess.run(["ffmpeg", "-L"], check=True)  # noqa: S607
        (
            dc.read_storage(audio_source, anon=True, type="audio")
            .filter(dc.C("file.path").glob("*.wav"))
            .limit(1)
            .setup(
                pipeline=lambda: pipeline(
                    model="Krithika-p/my_awesome_emotions_model", device=device
                ),
                args=dict,
            )
            .batch_map(result=process_batch, batch=4)
            .show()
        )
    except FileNotFoundError:
        print("ffmpeg binary not found, skipping audio example")

    print("\nLong text summarization:")
    summarizer = "pszemraj/led-large-book-summary"
    (
        dc.read_storage(text_source, anon=True, type="text")
        .filter(dc.C("file.path").glob("*.story"))
        .limit(1)
        .setup(
            pipeline=lambda: pipeline(
                task="text-generation",
                model=AutoModelForSeq2SeqLM.from_pretrained(summarizer),
                tokenizer=AutoTokenizer.from_pretrained(summarizer),
                device=device,
            ),
            args=lambda: {"max_length": 150},
        )
        .batch_map(result=process_batch, batch=2)
        .show()
    )
