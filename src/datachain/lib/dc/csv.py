import os
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from datachain.lib.dc.utils import DatasetPrepareError, OutputType
from datachain.lib.model_store import ModelStore
from datachain.query import Session

if TYPE_CHECKING:
    from pyarrow import DataType as ArrowDataType

    from .datachain import DataChain


def read_csv(
    path: str | os.PathLike[str] | list[str] | list[os.PathLike[str]],
    delimiter: str | None = None,
    header: bool = True,
    output: OutputType = None,
    column: str = "",
    model_name: str = "",
    source: bool = True,
    nrows: int | None = None,
    session: Session | None = None,
    settings: dict | None = None,
    column_types: dict[str, "str | ArrowDataType"] | None = None,
    parse_options: dict[str, str | bool | Callable] | None = None,
    columns: Sequence[str] | None = None,
    **kwargs,
) -> "DataChain":
    """Generate chain from CSV files.

    Parameters:
        path: Storage URI with directory. URI must start with storage prefix such
            as `s3://`, `gs://`, `az://` or "file:///".
        delimiter: Character for delimiting columns. Takes precedence if also
            specified in `parse_options`. Defaults to ",".
        header: Whether files include a header row. If False, provide `output`
            for all columns or select generated names ("f0", "f1", etc.) with `columns`.
        output: Result names and Python types as a dictionary or Pydantic model.
            A list of names infers types. Fields map by position, with exactly one
            field per column read. Use `columns` to select inputs by name.
            Omit to infer names and types.
        column: Created column name.
        model_name: Generated model name.
        source: Whether to include info about the source file. It is named
            "source", or the first free "cN_source" if that name is taken.
        nrows: Optional row limit per file.
        session: Session to use for the chain.
        settings: Settings to use for the chain.
        column_types: CSV parsing types keyed by input name, before normalization
            or output renaming. Accepts Arrow type names or data types; e.g.
            `{"ZIP Code": "string"}` preserves leading zeros. Does not select columns.
        parse_options: Tells the parser how to process lines. Blank lines are
            skipped by default; pass ``{"ignore_empty_lines": False}`` to
            preserve null rows in single-column CSVs.
            See https://arrow.apache.org/docs/python/generated/pyarrow.csv.ParseOptions.html
        columns: Input columns to read, in order. Accepts original or normalized
            names, e.g. "ZIP Code" or "zip_code". If omitted, the columns the
            chain uses, or all of them when `output` or `column` is given.

    Example:
        Read a file or directory:
        ```py
        import datachain as dc

        chain = dc.read_csv("s3://mybucket/file.csv")
        chain = dc.read_csv("s3://mybucket/dir/")
        ```

        Select and rename columns with a Pydantic model (CSV header: `a,b,c`):
        ```py
        class Row(dc.DataModel):
            x: float
            y: float

        chain = dc.read_csv(
            "s3://mybucket/file.csv", columns=["c", "a"], output=Row
        )  # x receives c; y receives a
        ```
    """
    from pandas._libs.parsers import STR_NA_VALUES
    from pyarrow.csv import ConvertOptions, ParseOptions, ReadOptions
    from pyarrow.dataset import CsvFileFormat
    from pyarrow.lib import type_for_alias

    from .storage import read_storage

    parse_options = dict(parse_options or {})
    parse_options.setdefault("delimiter", ",")
    if delimiter:
        parse_options["delimiter"] = delimiter

    if column_types:
        column_types = {
            name: type_for_alias(typ) if isinstance(typ, str) else typ
            for name, typ in column_types.items()
        }
    else:
        column_types = {}

    chain = read_storage(path, session=session, settings=settings, **kwargs)

    column_names = None
    # With columns=, a file without a header is read with generated names.
    if not header and columns is None:
        if not output:
            msg = "error parsing csv - provide output or columns if no header"
            raise DatasetPrepareError(chain.name, msg)
        if isinstance(output, Sequence):
            column_names = output  # type: ignore[assignment]
        elif isinstance(output, dict):
            column_names = list(output.keys())
        elif (fr := ModelStore.to_pydantic(output)) is not None:
            column_names = list(fr.model_fields.keys())
        else:
            msg = f"error parsing csv - incompatible output type {type(output)}"
            raise DatasetPrepareError(chain.name, msg)

    parse_options = ParseOptions(**parse_options)
    read_options = ReadOptions(
        column_names=column_names,
        autogenerate_column_names=not header and columns is not None,
    )
    convert_options = ConvertOptions(
        strings_can_be_null=True,
        null_values=STR_NA_VALUES,
        column_types=column_types,
    )
    format = CsvFileFormat(
        parse_options=parse_options,
        read_options=read_options,
        convert_options=convert_options,
    )
    return chain.parse_tabular(
        output=output,
        column=column,
        model_name=model_name,
        source=source,
        nrows=nrows,
        columns=columns,
        format=format,
        parse_options=parse_options,
    )
