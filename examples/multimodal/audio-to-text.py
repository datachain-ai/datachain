"""
To run this example, install:

`datachain[examples]`

It demonstrates how to use DataChain models like Audio, AudioFile,
and AudioFragment to efficiently access audio files, extract fragments,
and pass them to a model to transcribe text.
"""

import torch
from transformers import Pipeline, pipeline

import datachain as dc


def info(file: dc.AudioFile) -> dc.Audio:
    return file.get_info()


def extract_fragment(file: dc.AudioFile, meta: dc.Audio) -> dc.AudioFragment:
    start = meta.duration / 3
    return file.get_fragment(start, start + 10)


def process(fragment: dc.AudioFragment, pipeline: Pipeline) -> str:
    audio_array, sampling_rate = fragment.get_np()

    # Convert to mono if stereo (average the channels)
    if len(audio_array.shape) > 1 and audio_array.shape[1] > 1:
        audio_array = audio_array.mean(axis=1)

    # Ensure audio_array is 1D and float32
    if len(audio_array.shape) > 1:
        audio_array = audio_array.squeeze()
    audio_array = audio_array.astype("float32")

    # Pass {"raw", "sampling_rate"} so the ASR pipeline resamples if needed, and
    # use chunk_length_s to avoid the stride=None code path in transformers 5.0.
    result = pipeline(
        {"raw": audio_array, "sampling_rate": sampling_rate},
        chunk_length_s=30,  # Process in 30-second chunks
        generate_kwargs={"language": "en"},
    )
    return str(result["text"])


# We disable caching and prefetching (prefetch=0) to ensure that we read only the
# bytes needed for processing. Methods like `get_info` and `get_fragment`
# don't require downloading the entire file.
(
    dc.read_storage("gs://datachain-demo/musdb18", type="audio", anon=True)
    .filter(dc.C("file.path").glob("*.wav"))
    .limit(3)
    .settings(cache=False, prefetch=0, parallel=True)
    .map(meta=info)
    .map(fragment=extract_fragment)
    .setup(
        pipeline=lambda: pipeline(
            "automatic-speech-recognition",
            "openai/whisper-small",
            torch_dtype=torch.float32,
            device="cpu",
        )
    )
    .map(text=process)
    .select("file.path", "meta.duration", "text")
    .show()
)
