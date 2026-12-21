"""Showcase file-backed datasets in DataChain.

Demonstrates:
- `save(..., to=...)` writing single-file Parquet, sharded Parquet
  (`max_rows_per_file`), Hive-partitioned Parquet (`partition_cols`), CSV,
  and Lance (when `pylance` is installed)
- `dc.register_dataset()` registering an existing Parquet file without copying
- `dc.read_parquet().filter().select()` querying Parquet directly
"""

import importlib.util
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import datachain as dc


def main() -> None:
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        dc.Session("filebacked", in_memory=True),
    ):
        root = Path(tmpdir)

        base = dc.read_values(
            sample_id=[1, 2, 3, 4, 5, 6],
            split=["train", "train", "train", "train", "val", "val"],
            label=["cat", "dog", "cat", "dog", "cat", "dog"],
            score=[0.91, 0.84, 0.77, 0.95, 0.88, 0.62],
        )

        # 1. Single-file Parquet dataset
        single_path = root / "samples.parquet"
        saved_single = base.save("samples_parquet", to=single_path)
        print("=== Single-file Parquet ===")
        print(f"Saved {saved_single.count()} rows to {single_path.name}")

        # 2. Sharded Parquet directory (max_rows_per_file)
        sharded_dir = root / "sharded_samples"
        base.save("samples_sharded", to=sharded_dir, max_rows_per_file=2)
        shard_files = sorted(p.name for p in sharded_dir.rglob("*.parquet"))
        print("\n=== Sharded Parquet directory ===")
        print(f"Shards created ({len(shard_files)}): {shard_files}")

        # 3. Hive-partitioned Parquet directory (partition_cols)
        hive_dir = root / "hive_samples"
        base.save("samples_hive", to=hive_dir, partition_cols=["split"])
        hive_files = sorted(
            str(p.relative_to(hive_dir)) for p in hive_dir.rglob("*.parquet")
        )
        print("\n=== Hive-partitioned Parquet directory ===")
        print(f"Partitioned files: {hive_files}")
        dc.read_dataset("samples_hive").filter(dc.C("split") == "val").show()

        # 4. CSV file-backed dataset
        csv_path = root / "samples.csv"
        base.save("samples_csv", to=csv_path)
        print("\n=== CSV file-backed dataset ===")
        print(f"Saved CSV rows: {dc.read_dataset('samples_csv').count()}")

        # 5. Lance table dataset (optional dependency: `datachain[lance]`)
        if importlib.util.find_spec("lance") is not None:
            lance_path = root / "samples.lance"
            base.save("samples_lance", to=lance_path)
            print("\n=== Lance file-backed dataset ===")
            dc.read_dataset("samples_lance").filter(dc.C("score") >= 0.85).show()

        # 6. Register an externally produced Parquet file with zero copy
        external_path = root / "external_metrics.parquet"
        pq.write_table(
            pa.table(
                {
                    "sample_id": [1, 2, 3, 4],
                    "latency_ms": [12.4, 9.8, 15.1, 11.0],
                    "passed": [True, True, False, True],
                }
            ),
            external_path,
        )
        registered = dc.register_dataset("external_metrics", external_path)
        print("\n=== Registered external Parquet dataset ===")
        registered.filter(dc.C("passed") == True).select(  # noqa: E712
            "sample_id", "latency_ms"
        ).show()

        # 7. Direct Parquet read with filter + column projection
        print("\n=== dc.read_parquet().filter().select() ===")
        (
            dc.read_parquet(single_path, source=False)
            .filter(dc.C("score") >= 0.85)
            .select("sample_id", "split", "label", "score")
            .order_by("score", descending=True)
            .show()
        )


if __name__ == "__main__":
    main()
