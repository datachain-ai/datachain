---
title: Multi-Stage Pipelines
---

# Multi-Stage Pipelines

Real production workflows are sequences of stages where each stage is an independent `save()` that produces a versioned dataset. The next stage reads from the previous one with `read_dataset()`. Each stage is independently checkpointed, versionable, and resumable.

## Stage Boundaries

A `save()` followed by `read_dataset()` creates a stage boundary:

```python
import datachain as dc

# Stage 1: Extract chunks from PDFs
dc.read_storage("s3://docs/*.pdf").flat_map(chunk=split_pdf).save("chunks")

# Stage 2: Generate embeddings (kept in Dataset DB for fast joins/filtering)
dc.read_dataset("chunks").setup(model=lambda: load_embedding_model()).settings(
    parallel=8
).map(emb=embed_chunk).save("chunk_embeddings")

# Stage 3: Classify with built-in LLM ops; pass to= to publish as open Parquet
(
    dc.read_dataset("chunk_embeddings")
    .settings(llm="openai/gpt-4o-mini", parallel=4)
    .map(
        category=dc.llm.classify(
            "chunk.text", into=["billing", "technical", "general"]
        ),
        usage=dc.llm.usage(),
    )
    .save("classified_chunks", to="s3://bucket/classified_chunks")
)
```

Keeping intermediate stages (`chunks`, `chunk_embeddings`) in the Dataset DB gives fast SQL queries, joins, and centralized collaboration across runs; saving the final deliverable with `to=` writes versioned Parquet directly to your bucket so downstream tools can read it without lock-in.

If Stage 2 fails at 80% completion, checkpoints preserve completed rows. Fix the bug, re-run, and DataChain resumes from where it left off. Stage 1 is skipped entirely because its chain hash matches.

## Comparative Evaluation

Run candidate models as separate versioned datasets, then union and grade them with a single judge. See [LLM, Checks, and Evals](llm-and-evals.md#pairing-comparing-diffing-and-validating) for full `compare()`, `diff()`, and `validate()` options:

```python
import datachain as dc

# Stage A: run two candidate models and save each arm as a versioned dataset
for arm, model in [
    ("gpt4o_mini", "openai/gpt-4o-mini"),
    ("haiku", "anthropic/claude-haiku-4-5"),
]:
    (
        dc.read_dataset("chunks")
        .settings(llm=model, parallel=4)
        .mutate(arm=dc.func.literal(arm))
        .map(
            answer=dc.llm.complete("chunk.text", "Summarize this chunk accurately."),
            usage=dc.llm.usage(),
        )
        .save(f"answers_{arm}")
    )

# Stage B: grade combined arms with a single judge and compare
combined = dc.read_dataset("answers_gpt4o_mini").union(dc.read_dataset("answers_haiku"))
scored = (
    combined.settings(llm="openai/gpt-4o-mini", parallel=4)
    .map(
        grade=dc.evals.judge(
            "answer",
            "Is the summary faithful to the source chunk?",
            context="chunk.text",
        ),
        judge_usage=dc.llm.usage(),
    )
    .save("model_comparison")
)

dc.evals.compare(
    scored, by="arm", metric="grade", baseline="gpt4o_mini", on="chunk.id"
).show()
```

Each model run is a versioned dataset with full provenance.

## Cost Tracking

Each stage's LLM spend and token counts are captured via [`dc.llm.usage()`](llm-and-evals.md#token-and-cost-tracking) and aggregated in SQL with no deserialization:

```python
import datachain as dc

chain = dc.read_dataset("answers_gpt4o_mini")
print(
    f"Known spend: ${chain.sum('usage.cost_usd') or 0.0:.4f} "
    f"({chain.sum('usage.input_tokens') or 0:,} input tokens)"
)
```

## Why Stages Matter

Single queries work for simple workflows. Multi-stage pipelines build production systems where each step can be independently monitored, rerun, and compared across versions. The pattern: `save()` to checkpoint, `read_dataset()` to continue. Each stage deposits a versioned conclusion that the next stage builds on.
