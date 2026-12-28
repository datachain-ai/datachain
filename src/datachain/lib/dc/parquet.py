import os
from typing import TYPE_CHECKING, Any

from datachain.lib.data_model import DataType
from datachain.query import Session

if TYPE_CHECKING:
    from typing_extensions import ParamSpec

    from .datachain import DataChain

    P = ParamSpec("P")


def read_parquet(
    path: str | os.PathLike[str] | list[str] | list[os.PathLike[str]],
    partitioning: Any = "hive",
    output: dict[str, DataType] | None = None,
    column: str = "",
    model_name: str = "",
    source: bool = True,
    session: Session | None = None,
    settings: dict | None = None,
    *,
    uniform_schema: bool = False,
    **kwargs: Any,
) -> "DataChain":
    """Generate chain from Parquet files.

    Parameters:
        path: Local path or storage URI, e.g. `s3://`, `gs://`, `az://`, `hf://`.
            Supports `*`, `**`, `?`, `{a,b}`, and `{1..9}` glob patterns.
        partitioning: Any pyarrow partitioning schema.
        output: Result names and Python types as a dictionary, assigned by
            insertion order with exactly one field per column read. Omit to
            infer names and types. For Parquet written by DataChain, each
            field takes one top-level signal.
        column: Created column name.
        model_name: Generated model name.
        source: Whether to include info about the source file. It is named
            "source", or the first free "cN_source" if that name is taken.
        uniform_schema: Assume all Parquet files share the same physical schema
            and Hive partition types, reading only the first file's footer during
            schema discovery (O(1) instead of O(N), for 100k+ files). Each file's
            Parquet footer types are still verified before native ingestion;
            incompatible schemas fall back to the Python reader.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        kwargs: Parameters to pass to `read_storage`. A directory or glob is
            listed once and the listing is reused for 4 hours, so files added or
            changed since are missed or fail to read. Pass `update=True` to list
            it again.

    Example:
        Read a file or files matching a pattern:
        ```py
        import datachain as dc

        chain = dc.read_parquet("s3://mybucket/file.parquet")
        chain = dc.read_parquet("s3://mybucket/dir/**/*.parquet")
        ```

        Read only the columns your chain needs with `.select()`:
        ```py
        chain = dc.read_parquet("s3://mybucket/file.parquet").select("c", "a")
        ```
    """
    from .storage import read_storage

    chain = read_storage(path, session=session, settings=settings, **kwargs)
    return chain.parse_tabular(
        output=output,
        column=column,
        model_name=model_name,
        source=source,
        uniform_schema=uniform_schema,
        format="parquet",
        partitioning=partitioning,
    )
