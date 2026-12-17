# dataset register

Register existing Parquet, CSV, TSV, or Lance files (or a Lance table) as a named, versioned dataset without copying data into the warehouse.

```bash
datachain dataset register logs "s3://bucket/logs/*.parquet"
datachain ds register events s3://bucket/events/
datachain ds register cats data/cats.csv --delimiter ";"
datachain ds register emb data/emb.lance --lance-version 2
datachain ds register emb data/emb.lance --lance-tag release-1
```

The dataset schema is auto-detected from the files (to specify a custom schema or register headerless CSV files, use `dc.register_dataset(..., schema=...)` in Python).

## Options

- `--version VERSION`: explicit dataset version (e.g. `1.0.0`).
- `--update-version {major,minor,patch}`: version bump when `--version` is omitted (default: `patch`).
- `--format {parquet,lance,csv,tsv}`: file format (inferred from extensions when omitted).
- `--description TEXT`, `--attrs ATTR ...`: dataset description and attributes.
- `--delimiter CHAR`: field delimiter for CSV/TSV files.
- `--lance-version INT` / `--lance-tag TAG`: pin a specific Lance table version number or tag (mutually exclusive).
- `--recursive` / `--no-recursive`: recurse into subdirectories (default: `--recursive`).
- `--anon`: use anonymous access to public cloud storage.
