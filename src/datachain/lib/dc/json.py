import copy
import os
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import cloudpickle
from pydantic import create_model

from datachain.lib import meta_formats
from datachain.lib.data_model import DataType
from datachain.lib.file import File, FileType
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import Generator

if TYPE_CHECKING:
    from typing_extensions import ParamSpec

    from .datachain import DataChain

    P = ParamSpec("P")


class _ReadJson(Generator):
    def __init__(
        self,
        parse: Callable,
        prefetch_max_size: int | None,
        read_args: dict[str, Any] | None = None,
    ):
        super().__init__()
        # The function's signature gives the step its params and output.
        self.process = parse  # type: ignore[method-assign]
        self.prefetch_max_size = prefetch_max_size
        # read_meta() arguments, given for an inferred model the planner may narrow
        self.read_args = read_args
        self.projectable = read_args is not None

    def project(
        self, names: set[str] | None, filters: Sequence[Any] = ()
    ) -> "_ReadJson | None":
        """Return a copy building only the model fields that ``names`` use,
        or None when nothing would be dropped; JSON rows aren't filtered.
        """
        if names is None or self.read_args is None or self.output is None:
            return None
        [(column, model)] = self.output.values.items()
        # SQLite resolves column names case-insensitively.
        used = {n.lower() for n in names}

        def is_used(field: str) -> bool:
            name = f"{column}__{field}".lower()
            return any(u == name or u.startswith(f"{name}__") for u in used)

        fields = model.model_fields
        kept = [f for f in fields if is_used(f)] or [next(iter(fields))]
        if len(kept) == len(fields):
            return None
        narrow = create_model(  # type: ignore[call-overload]
            model.__name__,
            __base__=model.__base__,
            **{f: (fields[f].annotation, fields[f]) for f in kept},
        )
        projected = copy.copy(self)
        projected.process = meta_formats.read_meta(spec=narrow, **self.read_args)  # type: ignore[method-assign]
        projected.output = SignalSchema({column: narrow})
        return projected


def read_json(
    path: str | os.PathLike[str],
    type: FileType = "text",
    spec: DataType | None = None,
    schema_from: str | None = "auto",
    jmespath: str | None = None,
    column: str | None = "",
    model_name: str | None = None,
    format: str | None = "json",
    nrows: int | None = None,
    **kwargs,
) -> "DataChain":
    """Get data from JSON. It returns the chain itself.

    Parameters:
        path: storage URI with directory. URI must start with storage prefix such
            as `s3://`, `gs://`, `az://` or "file:///"
        type: read file as "binary", "text", or "image" data. Default is "text".
        spec: optional Data Model
        schema_from: path to sample to infer spec (if schema not provided)
        column: generated column name
        model_name: optional generated model name
        format: "json", "jsonl"
        jmespath: optional JMESPATH expression to reduce JSON
        nrows: optional row limit per file, for jsonl and JSON arrays

    Example:
        infer JSON schema from data, reduce using JMESPATH
        ```py
        import datachain as dc
        chain = dc.read_json("gs://json", jmespath="key1.key2")
        ```

        infer JSON schema from a particular path
        ```py
        import datachain as dc
        chain = dc.read_json("gs://json_ds", schema_from="gs://json/my.json")
        ```
    """
    from datachain.lib.arrow import PARTIAL_READ_PREFETCH_MAX_SIZE

    from .storage import read_storage

    if schema_from == "auto":
        schema_from = os.fspath(path)

    def jmespath_to_name(s: str):
        name_end = re.search(r"\W", s).start() if re.search(r"\W", s) else len(s)  # type: ignore[union-attr]
        return s[:name_end]

    if (not column) and jmespath:
        column = jmespath_to_name(jmespath)
    if not column:
        column = format
    chain = read_storage(uri=path, type=type, **kwargs)
    parse = meta_formats.read_meta(
        schema_from=schema_from,
        format=format,
        spec=spec,
        model_name=model_name,
        jmespath=jmespath,
        nrows=nrows,
        session=chain.session,
    )
    cloudpickle.register_pickle_by_value(meta_formats)
    # an inferred model can be narrowed to the fields the chain uses
    read_args = (
        None if spec else {"format": format, "jmespath": jmespath, "nrows": nrows}
    )

    # JSON is parsed whole, so only JSONL with nrows reads part of a file.
    partial = nrows and format == "jsonl"
    max_size = PARTIAL_READ_PREFETCH_MAX_SIZE if partial else None
    read = _ReadJson(parse, max_size, read_args)
    return chain.gen(params={"file": File}, **{column: read})  # type: ignore[arg-type]
