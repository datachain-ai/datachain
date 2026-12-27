import copy
import hashlib
import os
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

import cloudpickle
from pydantic import BaseModel

from datachain.hash_utils import hash_callable
from datachain.lib import meta_formats
from datachain.lib.data_model import DataType
from datachain.lib.file import File, FileType
from datachain.lib.udf import Generator
from datachain.query.pushdown import Narrowed, ReadRequest

if TYPE_CHECKING:
    from typing_extensions import ParamSpec

    from .datachain import DataChain

    P = ParamSpec("P")


class _ReadJson(Generator):
    def __init__(
        self,
        parse: Callable,
        prefetch_max_size: int | None,
        *,
        format: str | None = "json",
        jmespath: str | None = None,
        nrows: int | None = None,
    ):
        super().__init__()
        # The function's signature gives the step its params and output.
        self.process = parse  # type: ignore[method-assign]
        self.parse = parse  # a narrowed read wraps it
        self.prefetch_max_size = prefetch_max_size
        self._schema_hash: str | None = None
        self._full_model: type[BaseModel] | None = None
        self._format = format
        self._jmespath = jmespath
        self._nrows = nrows

    def try_native_apply(
        self,
        step,
        result,
        later_steps,
        *,
        query,
        temp_tables,
        sys_observable=False,
    ):
        if (
            self._format != "jsonl"
            or self.output is None
            or len(self.output.values) != 1
        ):
            return None
        from datachain.lib.arrow_native import plan_native_jsonl
        from datachain.query.parquet import (
            execute_native_file_scan,
            resolve_native_scan_mode,
        )

        if resolve_native_scan_mode(query.ext_settings) == "off":
            return None

        [(col_name, model)] = self.output.values.items()
        plan, reasons = plan_native_jsonl(
            col_name,
            self._full_model or model,
            jmespath=self._jmespath,
            nrows=self._nrows,
        )
        return execute_native_file_scan(
            plan,
            reasons,
            step,
            result,
            later_steps,
            query=query,
            temp_tables=temp_tables,
            sys_observable=sys_observable,
            delta_key=self.delta_key,
            delta_key_presence=self.delta_key_presence,
        )

    def hash(self, include_body: bool = True) -> str:
        # A narrowed read wraps self.parse and narrows self.output, so keep the
        # full validation schema and wrapped parse (spec, format, jmespath, nrows).
        assert self.output is not None
        parse = hash_callable(self.parse, include_body=include_body)
        schema = self._schema_hash or self.output.hash()
        return hashlib.sha256(
            (super().hash(include_body) + parse + schema).encode()
        ).hexdigest()

    def narrow(self, request: ReadRequest) -> "Narrowed[_ReadJson] | None":
        """Return a copy storing only the model fields that ``request.columns``
        use, or None when nothing would be dropped. Rows are still validated by
        the whole model, so a narrowed read keeps the same rows; JSON rows aren't
        filtered.
        """
        if request.columns is None or self.output is None or self.delta_key:
            return None
        [(column, model)] = self.output.values.items()
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            return None
        # SQLite resolves column names case-insensitively.
        used = {n.lower() for n in request.columns}

        def is_used(field: str) -> bool:
            name = f"{column}__{field}".lower()
            return any(u == name or u.startswith(f"{name}__") for u in used)

        fields = model.model_fields
        kept = [f for f in fields if is_used(f)] or list(fields)[:1]
        if len(kept) == len(fields):
            return None
        projected = copy.copy(self)
        projected._schema_hash = self._schema_hash or self.output.hash()
        projected._full_model = self._full_model or model
        # a partial model keeps the full one registered under its own name
        projected.output = self.output.to_partial(*(f"{column}.{f}" for f in kept))
        narrow = projected.output.values[column]
        parse = self.parse

        def process(file):
            for row in parse(file):
                yield narrow.model_construct(**{f: getattr(row, f) for f in kept})

        projected.process = process  # type: ignore[method-assign]
        return Narrowed(projected)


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

    # JSON is parsed whole, so only JSONL with nrows reads part of a file.
    partial = nrows and format == "jsonl"
    max_size = PARTIAL_READ_PREFETCH_MAX_SIZE if partial else None
    gen = _ReadJson(parse, max_size, format=format, jmespath=jmespath, nrows=nrows)
    return chain.gen(params={"file": File}, **{column: gen})  # type: ignore[arg-type]
