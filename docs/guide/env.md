# Environment Variables

List of environment variables used to configure DataChain behavior.

### Project files

DataChain keeps its local state, configuration and downloaded-file cache in a `.datachain` directory:

- `.datachain/db` – SQLite metastore (dataset versions, schemas, jobs).
- `.datachain/datasets/v_<version_id>_<uuid>.parquet` – immutable standard Parquet files (ZSTD-compressed for smaller disk size, readable by DuckDB, Polars, Pandas, and PyArrow) for saved dataset versions, queried lazily by in-memory DuckDB.
- `.datachain/checkpoints/<hash>.duckdb` – local UDF checkpoints (when used).

Inside a Git repository, it uses the nearest `.datachain` with a `db` or `config` file between the current directory and the repository root. If none exists, it creates `.datachain` at the repository root. Outside Git, it uses the current directory. Worktrees and submodules follow the same rule. A Git repository in your home directory follows this rule too: subdirectories share its state unless they have their own `.datachain` with a `db` or `config` file, or their own Git repository.

To choose a different directory, set `DATACHAIN_DIR` or `DATACHAIN_ROOT_DIR` (see below). Local configuration, the database and the default cache and temporary directories follow that choice.

### Core Configuration

- `DATACHAIN_DIR` – Sets the directory directly: `DATACHAIN_DIR=/work/state` uses `/work/state`. Takes priority over `DATACHAIN_ROOT_DIR`.
- `DATACHAIN_ROOT_DIR` – Sets its parent: `DATACHAIN_ROOT_DIR=/work/project` uses `/work/project/.datachain`.
- `DATACHAIN_SYSTEM_CONFIG_DIR` – Overrides the system-wide configuration directory (default depends on the platform).
- `DATACHAIN_GLOBAL_CONFIG_DIR` – Overrides the user's global configuration directory (default depends on the platform).
- `DATACHAIN_NO_ANALYTICS` – Disables telemetry.
- `DATACHAIN_RANGE_LISTING` – Set to `0` or `false` to list each bucket in one sequential pass, without parallel key ranges or listing processes. Use it for an S3-compatible server that skips keys after a start key, such as SeaweedFS ([seaweedfs#11802](https://github.com/seaweedfs/seaweedfs/issues/11802)). Cloudflare R2, which sorts keys differently, is detected and listed in one pass without it.
- `DATACHAIN_LISTING_REPLY_TIMEOUT` – Seconds a listing process may take on one page before the listing kills it and fetches the page itself (default: 300).

### Studio Integration

- `DATACHAIN_STUDIO_URL` – Custom Studio URL.
- `DATACHAIN_STUDIO_TOKEN` – Authentication token for Studio.
- `DATACHAIN_STUDIO_TEAM` – Studio team name.

### Namespaces and projects
- `DATACHAIN_NAMESPACE` – Namespace name to use as default.
- `DATACHAIN_PROJECT` – Project name or combination of namespace name and project name separated by `.` to use as default, example: `DATACHAIN_PROJECT=dev.analytics`

### Parallel and distributed execution

- `DATACHAIN_SETTINGS_PARALLEL` – Number of processes for Python operations that do not set `parallel` (default: 1).
- `DATACHAIN_JOB_WORKERS` – Number of workers a Studio job starts with, from 1 to 10,000 (default: 1).
- `DATACHAIN_UDF_TASKS_PER_WORKER` – Most tasks a Python operation is split into for each worker it asks for in a Studio job (default: 4).

See [Scaling and Performance](scaling.md) for how processes, workers and tasks work together.

### DuckDB and Parquet

- `DATACHAIN_DUCKDB_MEMORY_LIMIT` – Overrides the in-memory DuckDB memory limit (e.g., `4GB`, `512MB`). Defaults to half of the available memory, which is the smaller of host RAM and the container cgroup limit. The limit applies to DuckDB's buffers, not to the whole Python process: large transforms can use more memory than they did when dataset rows were stored in SQLite, and lowering the limit reduces that only partly.
- `DATACHAIN_DUCKDB_THREADS` – Overrides the number of threads used by in-memory DuckDB (positive integer). Defaults to DuckDB auto-detection.
- `DATACHAIN_NATIVE_SCAN` – Controls direct database-native Parquet ingestion: `auto` (default, falls back to Python on unsupported shapes), `off` (always use Python/PyArrow), or `require` (raise `NativeScanDeclined` instead of falling back). Overridden per chain by `.settings(native_scan=...)`.
- `DATACHAIN_DUCKDB_HTTPFS` – Controls DuckDB's `httpfs` extension for remote S3/GCS/HTTPS direct Parquet reads: `auto` (default, loads if already installed without downloading and falls back to Python with a warning if unavailable), `install` (installs and loads), or `off` (disables remote native reads silently).

### Checkpoints

- `DATACHAIN_IGNORE_CHECKPOINTS` – Set to `1` or `true` to ignore saved checkpoints for that run.

Note: Some environment variables are used internally and may not be documented here. For the most up-to-date list, refer to the source code.
