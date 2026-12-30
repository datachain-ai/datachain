# migrate

Migrate legacy SQLite dataset tables in `.datachain/db` to Parquet files under `.datachain/datasets/`.

## Synopsis

```usage
usage: datachain migrate [-h] [-v] [-q] [--prune]
```

## Description

When upgrading from an older DataChain CLI version that stored dataset rows inside `.datachain/db`, datasets are migrated automatically on first read. Run `datachain migrate` to convert all remaining legacy datasets in one pass, and add `--prune` to drop migrated legacy SQLite tables and run `VACUUM` on `.datachain/db` to reclaim disk space.

See [Handling Local Database Migrations](../guide/db_migrations.md#upgrading-from-legacy-sqlite-datasets) for details.

## Options

* `-h`, `--help` - Show the help message and exit.
* `-v`, `--verbose` - Be verbose.
* `-q`, `--quiet` - Be quiet.
* `--prune` - After verifying all legacy datasets are migrated, drop migrated SQLite dataset/checkpoint tables (preserving any active or protected tables) and `VACUUM` `.datachain/db` to reclaim disk space.

## Examples

1. Migrate all legacy SQLite datasets to Parquet:
```bash
datachain migrate
```

2. Migrate and reclaim disk space in `.datachain/db`:
```bash
datachain migrate --prune
```
