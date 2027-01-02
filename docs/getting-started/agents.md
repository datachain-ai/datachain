---
title: Getting Started with Agents
---

# Getting Started with Agents

Install DataChain and its coding-agent skill to process data files and reuse saved
results across sessions.

## Installation

=== "pip"

    ```bash
    pip install datachain
    ```

=== "uv"

    ```bash
    uv add datachain
    ```

Install the skill for the current project, then start a new agent session:

```bash
datachain skill install --target agents --local
# Targets: agents (.agents/skills), claude, codex, cursor, copilot, pi, rovo
```

Omit `--local` to install for your user account. Targets install directly into each tool's skills directory (`.agents/skills` for `agents` and `codex`, `.claude/skills` for `claude`, `.cursor/skills` for `cursor`, `.github/skills` local or `~/.copilot/skills` global for `copilot`, and `.pi/skills` local or `~/.pi/agent/skills` global for `pi`). The default `datachain` skill
includes recipes for inventories, media metadata, batched inference, video and recording readers,
saved-result queries, updates and interrupted runs.

For Rovo CLI, `datachain skill install --target rovo` installs to `~/.rovo/skills/datachain/`.
With `--local`, Rovo shares the project copy in `.agents/skills/datachain/` with
`agents` and `codex`. Uninstalling through any of these targets with `--local` removes that shared copy.

For shared team datasets and compute, the skill can also guide agents using
[Studio MCP](../studio/user-guide/agents/mcp.md). Studio is optional and currently invite-only;
local workflows need no Studio account.

## Your First Agent Task

Describe the task in your own words:

```text
Inventory our deliveries across S3, GCS and Azure.
Report file counts and bytes by source, folder and extension without downloading contents.
```

| Task | DataChain pattern |
|---|---|
| One-off inventory | `list_storage()` and one aggregation pass |
| Media metadata | A typed file's `get_info()` inside `map()`, with `prefetch=0` |
| Batched inference | A function with `setup()` and `batch_map(..., batch=32)` |
| Video and recordings | Use `dc.read_lerobot` / `dc.read_mcap` (or `VideoFile.get_frames` in `map`/`gen`); retain source files and timestamps |
| Saved results | Inspect datasets and recorded code, then query `read_dataset()` |
| Open-file datasets | `.save("name", to="runs")` for versioned Parquet/Lance/CSV deliverables, or `dc.register_dataset()` for existing files |
| File updates | A compatible pipeline with `read_storage(..., update=True, delta=True)` |
| Interrupted runs | Rerun the script to reuse checkpointed work |

For questions about saved results or provenance, start from recorded datasets and
code. Check external sources when current freshness is part of the request.
Read the skill's installed `SDK.md` for API details and the model-change rebuild rule.

A small shell command is sufficient for questions it answers directly. Use DuckDB
or pandas for ready-made tables.

## Knowledge Base

[Studio MCP](../studio/user-guide/agents/mcp.md) provides shared dataset descriptions and knowledge search. Locally, agents inspect saved datasets with `dc.datasets()`, `dc.describe()` and `dc.read_dataset()`.

Installing `datachain` with `datachain skill install` cleans up the retired `core`, `knowledge`, and `jobs` skills and any legacy companion files in the selected target and scope. Existing datasets and `dc-knowledge/` files are preserved.

## Next Steps

- [Concepts](../concepts/index.md): the Dataset DB, datasets and execution
- [Knowledge Base guide](../guide/knowledge-base.md): shared dataset descriptions
- [Guides](../guide/index.md): in-depth coverage of each capability
