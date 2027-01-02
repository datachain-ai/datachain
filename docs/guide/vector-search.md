---
title: Vector Search
---

# Vector Search

Vector search is a built-in capability in DataChain using `similarity_search()` (with `metric="cosine"`, `"euclidean"`, or `"l2"`) as well as the distance functions `cosine_distance()` and `euclidean_distance()`. Create a vector (list of floats) and run searches against it.

## Full Example: CLIP Embedding + Similarity Search

```python
import numpy as np
import datachain as dc
from PIL import Image
from sentence_transformers import SentenceTransformer

SRC = "gs://datachain-demo/dogs-and-cats/*jpg"
QUERY_LOCAL_IMG = "mycat.jpg"


def load_model():
    return SentenceTransformer("clip-ViT-B-32")


def clip_embedding(file: list[dc.ImageFile], model) -> list[list[float]]:
    imgs = [f.read().convert("RGB") for f in file]
    embs = model.encode(imgs).astype(np.float32)
    embs = embs / (np.linalg.norm(embs, axis=-1, keepdims=True) + 1e-12)
    return embs.tolist()


# 1) Build embeddings for all images in storage (load model once per worker)
ds = (
    dc.read_storage(SRC, type="image", anon=True)
    .settings(prefetch=2)
    .setup(model=load_model)
    .batch_map(emb=clip_embedding, batch=32)
    .persist()
)

# 2) Compute embedding for a local query image
model = load_model()
query_img = Image.open(QUERY_LOCAL_IMG).convert("RGB")
query_emb = model.encode(query_img).astype(np.float32)
query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-12)
query_emb = query_emb.tolist()

# 3) Similarity search (Top-10 closest images)
top10 = ds.similarity_search("emb", query_emb, k=10, score_column="dist").select(
    "file.path", "dist"
)
top10.show()
```

The pattern: load the model once per worker via `.setup()`, compute embeddings in batches via `.batch_map()`, then search with `similarity_search()` (a shortcut for `.mutate(dist=dc.func.cosine_distance(...)).order_by("dist").limit(k)`). The similarity search runs at warehouse speed in the Query Engine.

## Model Drift Detection

Vector distances work as analytical tools. Compare embeddings per record to reveal drift or disagreement:

```python
import datachain as dc

chain.mutate(drift=dc.func.cosine_distance(dc.C("emb_a"), dc.C("emb_b"))).filter(
    dc.C("drift") > 0.3
).order_by("drift", descending=True)
```

This runs entirely in the Query Engine, with no Python and no deserialization.
