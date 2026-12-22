---
name: datachain
description: Query cloud or local data files, run Python/ML UDFs, build typed versioned datasets, process LeRobot/MCAP/HDF5/RLDS robotics recordings, and run LLM evals and deterministic checks with DataChain. Use when writing or debugging `datachain` / `dc.` pipelines, cataloging S3/GCS/Azure/local media or parquet files, running batched ML inference UDFs, building typed versioned datasets, slicing LeRobot/MCAP/HDF5/RLDS robotics recordings, or running LLM evals and deterministic checks.
license: Apache-2.0
---

# DataChain

DataChain lists files, runs typed Python processing, and saves versioned datasets for later queries. Runs locally with no service setup (`uv add datachain` or `uv run --with datachain`). Use it for reusable pipelines, media/robotics processing, model inference, or evals; for a trivial one-off shell question, use the shell.

## Reuse saved results

Check existing datasets before recomputing:

```bash
datachain dataset ls                  # saved datasets in this project
datachain dataset describe <name>     # schema, versions, lineage, saved code
datachain show <name> --limit 5       # peek at rows
```

Query saved datasets with `dc.read_dataset(name, version=...)` (inspect metadata in Python via `dc.describe(name)`). `read_storage` reuses listings under 4 hours old; pass `update=True` only when storage changed or refresh is requested. End costly pipelines (decoding, embeddings, LLM/judge calls) with `.save("name")` (Dataset DB — fast repeated SQL queries and team collaboration); pass `to="runs"` (`.save("name", to="runs")`) for open-format Parquet/Lance/CSV deliverables, or `dc.register_dataset("name", uri)` to version existing files without copying.

```python
import datachain as dc

# Query rows saved by an earlier media metadata run:
long_videos = dc.read_dataset("video_meta").filter(dc.C("info.duration") > 60)
print(long_videos.to_list("file.path", "info.duration"))
```

## Choose the right primitive

| Goal | Use |
|---|---|
| One-off streaming file count / search | `dc.list_storage(..., versions=False)` |
| Reusable file inventory or dataset build | `dc.read_storage(...)` |
| Native filter, projection, join, group, window, sample | `filter`, `mutate`, `merge`, `group_by` (`where=` aggs, sibling refs, `having=`), `group_runs`, `sample`, `dc.func.*` (`ifelse`, `ifnone`, `safe_divide`, `coalesce`, ...) |
| 1:1 Python transform per row | `.map(col=fn)` |
| Batched model inference (load model once) | `.setup(model=load_fn).batch_map(col=fn, batch=32)` |
| 1:N expansion keeping parent columns | `.flat_map(col=fn)` (use `.gen()` only to replace schema) |
| Expand existing list column natively | `.unnest("col", output="item")` |
| Selective recompute / scalar defaults | `.fill_map(where=..., col=...)` / `.fillna(...)` |
| Open-file dataset / zero-copy register | `.save("name", to="runs")` / `dc.register_dataset("name", uri)` |
| Incremental file refresh | `dc.read_storage(..., update=True, delta=True)` |

## Core rules

- **Imports & discovery:** always `import datachain as dc` (never `from datachain import DataChain`, never `os.walk`/`glob` for data files). Put globs in the path (`type=` only sets the `File` subclass); no trailing `/` required.
- **Typed UDFs:** every UDF needs a return annotation (scalar or module-level Pydantic `BaseModel`, never `dict`/`tuple`) or a bound spec (`dc.llm.*`, `dc.checks.*`, `dc.evals.judge()`).
- **Settings:** use `prefetch=0` for header/range reads and live files; `parallel=True` when I/O or CPU benefits (not when one model saturates a GPU); `cache=True` only for repeated reads.
- **No double execution:** chains are lazy — reuse the chain returned by `.save("name")` or `.persist()`, never run two terminal ops on the same chain.
- **Verify exact parameters:** check `help(dc.<name>)` rather than guessing signatures.

## Load guides on demand

Read only the guide needed for the current task:

- [SDK.md](SDK.md) — full Python rules, `map`/`batch_map` shapes, query operators (`flat_map`, `unnest`, `group_runs`, `sample`, `fill_map`, `merge(validate=...)`, `union(widen=...)`, `read_lance`/`to_lance`, `TreeFile`, `process_zip`, `dc.func`), and standard recipes (inventory, media metadata, batched inference, reshape/backfill, similarity search, delta/diff).
- [references/evals.md](references/evals.md) — `dc.checks.*`, `dc.llm.*` + `dc.llm.usage()`, `dc.evals.*` (`judge`, `compare`, `diff`, `validate`, `pair_by`, `pass_at_k`, `pass_hat_k`).
- [references/robotics.md](references/robotics.md) — `dc.read_lerobot` (v2.0/v2.1/v3), `DataChain.to_pytorch_lerobot`, `DataChain.to_lerobot` (v3 export + quarantine), `dc.checks.robotics` / `check_episode`, `dc.read_mcap` (ROS 2 decoding), `datachain.lib.asof` (`asof_align`, `asof_drift_summary`, `asof_gap_windows`), `dc.TimeWindow` viewer handoff (`datachain.lib.time_window`), `dc.read_hdf5`, `dc.read_rlds`.

*Optional Studio MCP:* if connected, check shared datasets, jobs, and compute via Studio MCP before recomputing locally.
