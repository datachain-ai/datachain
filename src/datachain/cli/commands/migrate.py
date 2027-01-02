from typing import TYPE_CHECKING

from datachain.catalog.loader import get_metastore, get_warehouse
from datachain.error import DataChainError
from datachain.utils import sizeof_fmt

if TYPE_CHECKING:
    from datachain.catalog import Catalog


def _run_migrate(metastore, warehouse, *, prune: bool) -> None:
    def _on_migrated(name: str, version: str) -> None:
        print(f"  Migrated {name}@{version}")

    result = warehouse.migrate_legacy_storage(
        metastore, prune=prune, on_migrated=_on_migrated
    )
    if result is None:
        print("No legacy SQLite database found; nothing to migrate.")
        return

    if result.expired_checkpoints:
        print(f"Expired {result.expired_checkpoints} legacy SQLite checkpoint(s).")
    if result.migrated:
        print(f"Migrated {result.migrated} legacy dataset version(s) to Parquet.")
    elif not result.failed and not result.pruned_tables:
        if result.found_legacy_tables and not prune:
            print(
                "All legacy SQLite datasets are already migrated. "
                "Run 'datachain migrate --prune' to reclaim disk space."
            )
        elif result.found_legacy_tables and prune:
            print(
                "All legacy SQLite datasets are already migrated; "
                "remaining legacy table(s) are active/protected and were kept."
            )
        else:
            print("No legacy SQLite datasets found to migrate.")
    if result.pruned_tables:
        reclaimed = sizeof_fmt(result.reclaimed_bytes, suffix="B").strip()
        print(
            f"Pruned {result.pruned_tables} legacy SQLite table(s) "
            f"(reclaimed {reclaimed})."
        )
    elif prune and result.reclaimed_bytes:
        reclaimed = sizeof_fmt(result.reclaimed_bytes, suffix="B").strip()
        print(f"Vacuumed legacy SQLite DB (reclaimed {reclaimed}).")
    if result.failed:
        raise DataChainError(
            f"{result.failed} legacy dataset version(s) failed to migrate."
        )


def migrate(catalog: "Catalog | None" = None, *, prune: bool = False) -> None:
    """Migrate remaining legacy SQLite datasets in `.datachain/db` to Parquet."""
    if catalog is not None:
        _run_migrate(catalog.metastore, catalog.warehouse, prune=prune)
        return
    with get_metastore() as metastore, get_warehouse() as warehouse:
        try:
            _run_migrate(metastore, warehouse, prune=prune)
        finally:
            warehouse.close_on_exit()
