---
title: Examples
---

# Examples

Runnable scripts and notebooks covering end-to-end DataChain workflows.

## Repository Examples

Browse runnable Python scripts in the [`examples/`](https://github.com/datachain-ai/datachain/tree/main/examples) directory of the DataChain repository:

- **[Get Started](https://github.com/datachain-ai/datachain/tree/main/examples/get_started)**: JSON/CSV readers, nested Pydantic models, SQL functions, PyTorch `DataLoader`, and `setup()` / batched / parallel UDFs ([`udfs/stateful.py`](https://github.com/datachain-ai/datachain/blob/main/examples/get_started/udfs/stateful.py), [`udfs/parallel.py`](https://github.com/datachain-ai/datachain/blob/main/examples/get_started/udfs/parallel.py))
- **[LLM & NLP](https://github.com/datachain-ai/datachain/tree/main/examples/llm_and_nlp)**: native [`dc.llm.*`](references/llm.md) functions ([`dc-llm-functions.py`](https://github.com/datachain-ai/datachain/blob/main/examples/llm_and_nlp/dc-llm-functions.py)), Hugging Face dataset LLM evaluation ([`hf-dataset-llm-eval.py`](https://github.com/datachain-ai/datachain/blob/main/examples/llm_and_nlp/hf-dataset-llm-eval.py)), and structured extraction queries
- **[Multimodal & Robotics](https://github.com/datachain-ai/datachain/tree/main/examples/multimodal)**: CLIP inference ([`clip_inference.py`](https://github.com/datachain-ai/datachain/blob/main/examples/multimodal/clip_inference.py)), Zarr robot camera frames ([`zarr-robot-frames.py`](https://github.com/datachain-ai/datachain/blob/main/examples/multimodal/zarr-robot-frames.py)), audio transcription ([`audio-to-text.py`](https://github.com/datachain-ai/datachain/blob/main/examples/multimodal/audio-to-text.py)), WebDataset, and Hugging Face pipelines
- **[Computer Vision](https://github.com/datachain-ai/datachain/tree/main/examples/computer_vision)**: Ultralytics YOLO bounding boxes, pose, and segmentation (`BBox`, `Pose`, `Segment`), plus EXIF/IPTC/XMP metadata extraction
- **[Incremental Processing](https://github.com/datachain-ai/datachain/tree/main/examples/incremental_processing)**: [`delta.py`](https://github.com/datachain-ai/datachain/blob/main/examples/incremental_processing/delta.py) and [`retry.py`](https://github.com/datachain-ai/datachain/blob/main/examples/incremental_processing/retry.py) for incremental updates and selective retries

See also the guides for [Batched Inference](guide/batch-inference.md), [Vector Search](guide/vector-search.md), [LLM Operations](references/llm.md), [Evals](references/evals.md), and [Checks](references/checks.md).

## Notebooks

- **Multimodal (CLIP fine-tuning)**: [GitHub](https://github.com/datachain-ai/datachain-examples/blob/main/multimodal/clip_fine_tuning.ipynb) or [Google Colab](https://colab.research.google.com/github/datachain-ai/datachain-examples/blob/main/multimodal/clip_fine_tuning.ipynb)
- **LLM evaluations**: [GitHub](https://github.com/datachain-ai/datachain-examples/blob/main/llm/llm_chatbot_evaluation.ipynb) or [Google Colab](https://colab.research.google.com/github/datachain-ai/datachain-examples/blob/main/llm/llm_chatbot_evaluation.ipynb)
- **Reading JSON metadata**: [GitHub](https://github.com/datachain-ai/datachain-examples/blob/main/formats/json-metadata-tutorial.ipynb) or [Google Colab](https://colab.research.google.com/github/datachain-ai/datachain-examples/blob/main/formats/json-metadata-tutorial.ipynb)
- **Processing video data**: [GitHub](https://github.com/datachain-ai/datachain-examples/blob/main/computer_vision/video_pose_detection_yolo/video-pose-detection-yolov11.ipynb) or [Google Colab](https://colab.research.google.com/github/datachain-ai/datachain-examples/blob/main/computer_vision/video_pose_detection_yolo/video-pose-detection-yolov11.ipynb)

## Image Captioning with BLIP

!!! example "Image Captioning with BLIP"

    Caption images from cloud storage using the BLIP Large model, with `setup()` for one-time model initialization:

    ```python
    import datachain as dc  # (1)!
    from transformers import Pipeline, pipeline


    def process(file: dc.ImageFile, pipeline: Pipeline) -> str:
        image = file.read().convert("RGB")
        return pipeline(image)[0]["generated_text"]


    chain = (
        dc.read_storage(
            "gs://datachain-demo/newyorker_caption_contest/images", type="image", anon=True
        )
        .limit(5)
        .settings(cache=True)
        .setup(
            pipeline=lambda: pipeline(
                "image-to-text", model="Salesforce/blip-image-captioning-large"
            )
        )
        .map(scene=process)
        .persist()
    )
    ```

    1. `pip install datachain[hf]`

    ```python
    import matplotlib.pyplot as plt
    from textwrap import wrap

    count = chain.count()
    _, axes = plt.subplots(1, count, figsize=(15, 5))

    for ax, (img_file, caption) in zip(axes, chain.to_iter("file", "scene")):
        ax.imshow(img_file.read(), cmap="gray")
        ax.axis("off")
        wrapped_caption = "\n".join(wrap(caption.strip(), 40))
        ax.set_title(wrapped_caption, fontsize=10, pad=20)

    plt.tight_layout()
    plt.show()
    ```

    ![Untitled](assets/captioned_cartoons.png)
