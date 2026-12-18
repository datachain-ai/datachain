---
title: Agent Compounding Across Sessions
---

# Agent Compounding Across Sessions

## Without the harness

A coding agent over a folder of files starts every session from the same place: it lists the bucket, downloads the files, and re-runs the same enrichment the last session ran. Ten sessions over the same data run ten embedding jobs, ten classification passes, ten quality filters, all producing equivalent outputs that vanish when each session ends. The model gets faster and cheaper every quarter; the work the agent does on your data does not compound.

## With DataChain

Every chain you run deposits its result as a versioned typed dataset into the Dataset DB. The next session reads that dataset by name with full schema and lineage, and starts from the conclusion the last session reached. Capability over your data rises with usage rather than staying flat.

Below, three sessions build on each other. Each session saves a named dataset; the next session reads it as a premise.

```python
import datachain as dc
from PIL import Image
from sentence_transformers import SentenceTransformer

# Session 1: index the bucket, derive a breed from the filename, save typed records
(
    dc.read_storage("s3://dc-readme/oxford-pets-micro/", anon=True, type="image")
    .filter(dc.C("file.path").glob("*/images/*.jpg"))
    .map(
        breed=lambda path: path.split("/")[-1].rsplit("_", 1)[0],
        params=["file.path"],
    )
    .save("pets")
)


# Session 2: read the saved dataset and add CLIP embeddings as a new column
def embed(file: list[dc.ImageFile], encoder) -> list[list[float]]:
    images = [f.read().convert("RGB") for f in file]
    return encoder.encode(images).tolist()


(
    dc.read_dataset("pets")
    .settings(prefetch=2, cache=True)
    .setup(encoder=lambda: SentenceTransformer("clip-ViT-B-32"))
    .batch_map(emb=embed, batch=32)
    .save("pet_embeddings")
)

# Session 3: read the embeddings, find nearest neighbours to a target image
encoder = SentenceTransformer("clip-ViT-B-32")
target_emb = encoder.encode(Image.open("fiona.jpg").convert("RGB")).tolist()

(
    dc.read_dataset("pet_embeddings")
    .filter(dc.C("breed") != "cocker_spaniel")
    .similarity_search("emb", target_emb, k=10, score_column="distance")
    .save("shiba_candidates")
)
```

Session 1 lists the bucket and extracts breeds from paths without downloading any images. Session 2 reads the saved `pets` dataset without re-listing the bucket, decodes each JPEG once in `.batch_map()` (with the encoder loaded once per worker via `.setup()`), and saves `pet_embeddings`. Session 3 uses `.similarity_search()` to query those saved embeddings directly in SQL without re-listing the bucket, downloading files, or decoding any stored JPEGs again.

## What this enables

- **Reusable conclusions.** A breed label or an embedding computed once survives every later session. The hundredth query runs in an environment qualitatively richer than the tenth.
- **Cheap iteration.** A new filter, a new threshold, or a new target image runs in seconds against `pet_embeddings`, not minutes against the bucket.
- **Discoverable work.** The Knowledge Base compiles `pets`, `pet_embeddings`, and `shiba_candidates` into pages your next agent reads as context before it generates code, so the next session does not duplicate work it could find.

## See also

- [Dataset DB](../concepts/dataset-db.md): why persistent typed datasets are the layer agents reason over
- [Knowledge Base](../concepts/knowledge-base.md): how saved datasets become agent-readable context
- [Datasets](../concepts/datasets.md): the unit of persistence
