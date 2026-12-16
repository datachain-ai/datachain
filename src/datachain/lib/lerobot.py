import math
from collections.abc import Sequence
from itertools import accumulate
from typing import TYPE_CHECKING, Any

from datachain.lib.data_model import DataModel
from datachain.lib.file import File

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa


def _as_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    return None


def _load_tasks(raw: bytes) -> dict[int, str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    tasks: dict[int, str] = {}
    for r in pq.read_table(pa.BufferReader(raw)).to_pylist():
        t = r.get("task")
        if t is None:
            t = r.get("__index_level_0__")
        if isinstance(t, str) and (idx := _as_int(r.get("task_index"))) is not None:
            tasks[idx] = t
    return tasks


def _matches_frame_ids(table: "pa.Table", ids: dict[str, int]) -> bool:
    if "index" in ids:
        start = ids["index"]
        if table["index"].to_pylist() != list(range(start, start + len(table))):
            return False
    return "episode_index" not in ids or all(
        e == ids["episode_index"] for e in table["episode_index"].to_pylist()
    )


class LeRobotSource(DataModel):
    """Shared LeRobot v3 campaign metadata from `meta/info.json`."""

    uri: str
    name: str
    robot_type: str | None
    fps: float
    codebase_version: str
    features_json: str
    tasks_file: File | None = None
    stats_file: File | None = None
    video_fields_json: str = "{}"


class LeRobotFrames(DataModel):
    """An episode's frame range in one data parquet file.

    `start` and `end` are the file-local bounds inferred from episode metadata.
    Reads verify them against the frame identifiers when supplied.
    """

    file: File
    start: int
    end: int
    dataset_from_index: int | None = None
    episode_index: int | None = None

    def _identifiers(self) -> dict[str, int]:
        ids: dict[str, int] = {}
        if self.dataset_from_index is not None:
            ids["index"] = self.dataset_from_index
        if self.episode_index is not None:
            ids["episode_index"] = self.episode_index
        return ids

    def to_pandas(self, columns: Sequence[str] | None = None) -> "pd.DataFrame":
        """Read this episode's frames into a pandas DataFrame."""
        return self.to_arrow(columns).to_pandas()

    def to_arrow(self, columns: Sequence[str] | None = None) -> "pa.Table":
        """Read this episode's frames, resolving incomplete metadata at read time."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        if self.start < 0 or self.end < self.start:
            raise ValueError(
                f"Invalid frame bounds [{self.start}, {self.end}) for {self.file.path}"
            )
        expected = self.end - self.start
        with self.file.open(block_size=0) as stream:
            pf = pq.ParquetFile(stream)
            names = pf.schema_arrow.names
            cols = None if columns is None else list(columns)
            if cols is not None and (missing := set(cols) - set(names)):
                raise KeyError(
                    f"Columns {sorted(missing)} not found in {self.file.path}"
                )
            identifiers = self._identifiers()
            ids = {k: v for k, v in identifiers.items() if k in names}
            if identifiers and not ids:
                raise ValueError(
                    f"No frame identifiers to verify the range in {self.file.path}"
                )
            if (not ids or expected == 0) and self.end > pf.metadata.num_rows:
                raise ValueError(
                    f"Expected {expected} frames in [{self.start}, {self.end}), "
                    f"file has {pf.metadata.num_rows} rows in {self.file.path}"
                )
            if expected == 0:
                target = (
                    pf.schema_arrow
                    if cols is None
                    else pa.schema([pf.schema_arrow.field(c) for c in cols])
                )
                return target.empty_table()

            sizes = [
                pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)
            ]
            starts = list(accumulate(sizes, initial=0))
            groups = [
                i
                for i, size in enumerate(sizes)
                if starts[i] < self.end and starts[i] + size > self.start
            ]
            read_cols = None if cols is None else list(dict.fromkeys([*cols, *ids]))
            if groups:
                table = pf.read_row_groups(groups, columns=read_cols)
                offset = self.start - starts[groups[0]]
                table = table.slice(offset, expected)
            else:
                target_schema = (
                    pf.schema_arrow
                    if read_cols is None
                    else pa.schema([pf.schema_arrow.field(c) for c in read_cols])
                )
                table = target_schema.empty_table()

            if ids and (len(table) != expected or not _matches_frame_ids(table, ids)):
                # A missing earlier metadata shard can shift the inferred bounds.
                filters = []
                if "index" in ids:
                    start = ids["index"]
                    filters.extend(
                        [("index", ">=", start), ("index", "<", start + expected)]
                    )
                if "episode_index" in ids:
                    filters.append(("episode_index", "=", ids["episode_index"]))
                table = pq.read_table(
                    stream, columns=read_cols, filters=filters, pre_buffer=False
                )
                if not _matches_frame_ids(table, ids):
                    raise ValueError(
                        f"Frame identifiers do not match {ids} in {self.file.path}"
                    )
            if len(table) != expected:
                raise ValueError(
                    f"Expected {expected} frames in [{self.start}, {self.end}), "
                    f"read {len(table)} from {self.file.path}"
                )
            return table if cols is None else table.select(cols)
