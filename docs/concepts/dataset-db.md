---
title: Dataset DB
---

# Dataset DB

The Dataset DB is DataChain's dataset registry and typed-record warehouse: a high-performance database (SQLite metastore + in-memory DuckDB over Parquet files locally, ClickHouse in Studio) with a Python-native API on top. Datasets replace tables, Pydantic schemas replace SQL DDL, Python operations replace SQL queries. Without a persistent registry and store, every session re-derives from raw bytes; with it, agents and people build new conclusions on top of prior conclusions.

The **registry** (names, versions, schemas, provenance) tracks *every* dataset — whether its rows live in the Dataset DB (`save("name")`) or in your own Parquet, Lance, or CSV files (`save("name", to=...)` / `register_dataset()`). Storing rows directly in the Dataset DB is an optimization for repeated querying and centralized team collaboration; storing rows in your own files gives you open-format ownership and zero lock-in.

## Why It Matters

Every query, exploration, and labeling session produces knowledge. Without a persistent store, that knowledge evaporates when the script finishes. The next person, the next project, the next agent starts from raw data and a blank script. People become the memory, and people do not scale.

The Dataset DB changes this. Every query records its results, schemas, lineage, and context as a structural consequence of running, not a separate maintenance step. The hundredth query runs in an environment qualitatively richer than the tenth: more features extracted, more connections traced, more context for the next person or agent.

## Composed of Datasets

The Dataset DB stores discrete, named, versioned [datasets](datasets.md), not raw events, not intermediate frames, not anonymous tables. Each dataset is a unit of reasoning, not just storage: a materialized conclusion that the next query treats as a premise. The atomic structure is what makes the store queryable, shareable, and compoundable.

```python
import datachain as dc

# Each save() deposits into the Dataset DB
(
    dc.read_storage("s3://bucket/images/", type="image")
    .map(emb=compute_embedding)
    .save("image_embeddings")
)

# The next query builds on it
ds = dc.read_dataset("image_embeddings")
```

## Populated By Execution, Not Curation

The Dataset DB is not a catalog that someone maintains. It is what happens when every operation records its results as a side effect of running. Systems that depend on voluntary human entry collapse within months: representations drift, adoption falls, teams revert to social workarounds. The Dataset DB stays current because it *is* what ran, not what someone described.

## Queryable at Warehouse Speed

For DB-backed datasets (`save("name")`), filter, join, `group_by`, `order_by`, and similarity search run directly inside the columnar SQL backend (in-memory DuckDB over Parquet files locally, ClickHouse in Studio) at sub-second latency over millions of per-file records, two orders of magnitude below the cost of re-running the producing pipeline:

```python
import datachain as dc

(
    dc.read_storage("gs://datachain-demo/")
    .filter(dc.C("file.size") > 0)
    .group_by(
        count=dc.func.count(),
        total=dc.func.sum(dc.C("file.size")),
        partition_by=dc.func.path.file_ext(dc.C("file.path")),
    )
    .order_by("total", descending=True)
    .show()
)
```

For DB-backed datasets, no Python runtime spins up and no rows are deserialized — the query runs directly in SQL. File-backed datasets (`save("name", to=...)`) trade some of that repeated-query speed for open-format ownership: `read_dataset()` reads Parquet, Lance, or CSV files lazily (with column projection and filter pushdown for Parquet and Lance) and materializes matched rows for downstream SQL operations. That is why keeping working/intermediate datasets in the Dataset DB — and writing deliverables or large archives to your own files — gives the best of both worlds.

The boundary with the [Compute Engine](compute-engine.md) is total. Every operation is either heavy Python compute over raw files (LLM calls, model inference, multimodal extraction), or a query over typed records already saved. The user writes one chain; the system decides which side handles what.

## Compounding Requires Fast Recall

Compounding only works when recall is cheaper than recreation. If recall is slower than recreation, the team silently re-runs the work, and the store degrades into archive. Warehouse-speed recall makes building on prior work always the path of least resistance.

## Dataset Registry

The Dataset DB is the queryable system of record for every dataset and its versions. The registry indexes names, versions, provenance, and links every dataset to the records it holds. Agents reach the registry without filesystem traversal: a single query returns what already exists, with full lineage attached.

```python
import datachain as dc

# Browse all datasets
for name, version in dc.datasets().to_iter("name", "version"):
    print(f"{name} v{version}")

# Inspect a specific dataset
ds = dc.read_dataset("image_embeddings")
print(ds.schema)
print(ds.name, ds.version)
```

## Provenance

A store that cannot explain how its records were produced is a store that gets rebuilt from scratch. Every `.save()` automatically records four things alongside its results:

1. **Dependencies**: parent datasets with versions, storage URIs for every input
2. **Source code**: the full script, stored verbatim
3. **Author**: the person or service account that ran the script
4. **Creation time**

None of this requires manual declaration. It is captured from code and execution as a consequence of the operation. Each deposit is verifiable without asking the person who created it.

DataChain also supports attaching metrics and parameters alongside provenance:

```python
import datachain as dc

results = dc.read_dataset("training_data").map(prediction=run_model).save("predictions")

dc.metrics.set("accuracy", 0.95)
dc.metrics.set("f1_score", 0.91)

learning_rate = dc.param("learning_rate", 0.001)
```

Metrics are recorded in the [dataset registry](#dataset-registry) alongside provenance. Parameters are captured in lineage so the exact configuration that produced a dataset is always recoverable.

## Discoverable by Humans and Agents

A store that exists but cannot be found does not compound. Three people build three versions of the same dataset because nobody can see what already exists. An agent hallucinates a column instead of finding the one already computed. The [Knowledge Base](knowledge-base.md) turns "the dataset exists" into "the next person found it and built on it."

## Operational, Not Declarative

The Dataset DB works by running, not by describing. Every chain creates new datasets; every save records full lineage; every read returns typed records the next chain builds on. Existing context-layer products (Snowflake Cortex, Databricks Metric Views, dbt MetricFlow, Cube, AtScale) come at the same goal from the declarative side. They ship YAML semantic models and governed views over warehouse tables that say what the data means and how to read it. The two modes work together. Declarative models give agents stable definitions and governed access. The operational side lets agents produce, recall, and combine new datasets through Python, ML, and multimodal compute. A full Data Context Layer for agent work needs both, and the Dataset DB is what brings the operational side for files and Python.

## Shared, Not Per-Session

Conversation memory tools (Letta, Mem0, Hindsight, supermemory) keep per-session agent state: chat history, user preferences, summaries of recent actions. That state belongs to the agent and lives only inside its conversations. The Dataset DB sits in a different layer entirely. It belongs to the team. It exists before any conversation starts and persists after every session ends. The agent reads from it rather than rewriting it during a single turn. The two compose; one does not replace the other.

## Out of Scope: Institutional Knowledge

The Dataset DB is derived from data, code, and execution. The organizational context in Slack, Notion, and meeting notes requires different tooling and is deliberately out of scope.
