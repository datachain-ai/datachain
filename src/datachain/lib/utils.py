import inspect
import re
import types
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Container, Sequence
from pathlib import PurePosixPath
from typing import Annotated, Any, Final, Literal, Union, get_args, get_origin
from typing import Literal as LiteralEx

from datachain.lib.model_store import ModelStore


class AbstractUDF(ABC):
    @abstractmethod
    def process(self, *args, **kwargs):
        pass

    @abstractmethod
    def setup(self):
        pass

    @abstractmethod
    def teardown(self):
        pass


class DataChainError(Exception):
    pass


class DataChainParamsError(DataChainError):
    pass


class DataChainColumnError(DataChainParamsError):
    def __init__(self, col_name: str, msg: str):
        super().__init__(f"Error for column {col_name}: {msg}")


def assert_unique_export_columns(paths: "Sequence[Sequence[str]]", delimiter: str):
    seen: dict[str, str] = {}
    for path in paths:
        parts = [p for p in path if p]
        dotted = ".".join(parts)
        flat = delimiter.join(parts)
        if flat in seen:
            raise DataChainColumnError(
                dotted,
                f"maps to the same export column as '{seen[flat]}'; "
                "rename one of the columns",
            )
        seen[flat] = dotted


def callable_name(obj: object) -> str:
    """Return a friendly name for a callable or UDF-like instance."""
    # UDF classes in DataChain inherit from AbstractUDF; prefer class name
    if isinstance(obj, AbstractUDF):
        return obj.__class__.__name__

    # Plain functions and bound/unbound methods
    if inspect.ismethod(obj) or inspect.isfunction(obj):
        # __name__ exists for functions/methods; includes "<lambda>" for lambdas
        return obj.__name__  # type: ignore[attr-defined]

    # Generic callable object
    if callable(obj):
        return obj.__class__.__name__

    # Fallback for non-callables
    return str(obj)


def normalize_col_names(col_names: Sequence[str]) -> dict[str, str]:
    """Returns normalized_name -> original_name dict."""
    gen_col_counter = 0
    new_col_names = {}
    org_col_names = set(col_names)

    for org_column in col_names:
        new_column = org_column.lower()
        new_column = re.sub("[^0-9a-z]+", "_", new_column)
        new_column = new_column.strip("_")

        generated_column = new_column

        while (
            not generated_column.isidentifier()
            or generated_column in new_col_names
            or (generated_column != org_column and generated_column in org_col_names)
        ):
            if new_column:
                generated_column = f"c{gen_col_counter}_{new_column}"
            else:
                generated_column = f"c{gen_col_counter}"
            gen_col_counter += 1

        new_col_names[generated_column] = org_column

    return new_col_names


def unique_name(name: str, taken: Container[str]) -> str:
    """Return `name`, or the first `cN_name` that is not taken."""
    new_name, i = name, 0
    while new_name in taken:
        new_name, i = f"c{i}_{name}", i + 1
    return new_name


def rebase_path(
    src_path: str,
    old_base: str,
    new_base: str,
    suffix: str = "",
    extension: str = "",
) -> str:
    """
    Rebase a file path from one base directory to another.

    Args:
        src_path: Source file path (can include URI scheme like s3://)
        old_base: Base directory to remove from src_path
        new_base: New base directory to prepend
        suffix: Optional suffix to add before file extension
        extension: Optional new file extension (without dot)

    Returns:
        str: Rebased path with new base directory

    Raises:
        ValueError: If old_base is not found in src_path
    """

    def _split_scheme(url: str) -> tuple[str, str]:
        scheme, sep, rest = url.partition("://")
        return (scheme, rest) if sep else ("", url)

    def _norm(scheme: str, path: str) -> str:
        # a cloud key as is: d//e.txt and d/e.txt are different objects
        if scheme and scheme != "file":
            return path
        return PurePosixPath(path.replace("\\", "/")).as_posix()

    src_scheme, src_rest = _split_scheme(src_path)
    _, old_rest = _split_scheme(old_base)
    new_scheme, new_rest = _split_scheme(new_base)

    src_path_norm = _norm(src_scheme, src_rest)
    old_base_norm = _norm(src_scheme, old_rest).removesuffix("/") + "/"
    idx = (src_path_norm + "/").find(old_base_norm)
    if idx == -1 or (idx > 0 and src_path_norm[idx - 1] != "/"):
        raise ValueError(
            f"old_base '{old_base}' not found at a path boundary in '{src_path}'"
        )
    relative_start = idx + len(old_base_norm)
    relative_path = src_path_norm[relative_start:]

    # Parse the filename
    parent, separator, name = relative_path.rpartition("/")
    path_obj = PurePosixPath(name)
    stem = path_obj.stem
    current_ext = path_obj.suffix

    # Apply suffix and extension changes
    new_stem = stem + suffix if suffix else stem
    if extension:
        new_ext = f".{extension}"
    elif current_ext:
        new_ext = current_ext
    else:
        new_ext = ""

    # Build new filename
    new_name = new_stem + new_ext

    # Reconstruct path with new base
    new_relative_path = f"{parent}{separator}{new_name}"
    if (not new_scheme or new_scheme == "file") and "//" in f"/{new_relative_path}/":
        raise ValueError(
            f"unsafe local path for {src_path!r}: must not contain empty segments"
        )

    base = _norm(new_scheme, new_rest)
    joined = (
        new_relative_path
        if base == "."
        else f"{base.removesuffix('/')}/{new_relative_path}"
    )
    return f"{new_scheme}://{joined}" if new_scheme else joined


def type_to_str(  # noqa: C901, PLR0911, PLR0912
    type_: Any,
    subtypes: list | None = None,
    *,
    warn_with: Callable[[str], None] | None = None,
    register_pydantic: bool = False,
) -> str:
    """Convert a type to a string representation shared across schema code."""

    if type_ is None:
        return "NoneType"
    if type_ is Ellipsis:
        return "..."

    origin = get_origin(type_)

    if origin in (Union, types.UnionType):
        args = get_args(type_)
        if len(args) == 2 and type(None) in args:
            non_none_type = args[0] if args[1] is type(None) else args[1]
            type_str = type_to_str(
                non_none_type,
                subtypes,
                warn_with=warn_with,
                register_pydantic=register_pydantic,
            )
            return (
                type_str
                if type_str.startswith("Optional[")
                else f"Optional[{type_str}]"
            )
        arm_names = [
            type_to_str(
                arg,
                subtypes,
                warn_with=warn_with,
                register_pydantic=register_pydantic,
            )
            for arg in args
        ]
        # order-independent arms: one type, one serialization, one schema hash
        arm_names.sort(key=lambda name: (name == "NoneType", name))
        return f"Union[{', '.join(arm_names)}]"
    if origin is list:
        args = get_args(type_)
        if len(args) == 0:
            return "list"
        type_str = type_to_str(
            args[0],
            subtypes,
            warn_with=warn_with,
            register_pydantic=register_pydantic,
        )
        return f"list[{type_str}]"
    if origin is dict:
        args = get_args(type_)
        if len(args) == 0:
            return "dict"
        key_type = type_to_str(
            args[0],
            subtypes,
            warn_with=warn_with,
            register_pydantic=register_pydantic,
        )
        if len(args) == 1:
            return f"dict[{key_type}, Any]"
        val_type = type_to_str(
            args[1],
            subtypes,
            warn_with=warn_with,
            register_pydantic=register_pydantic,
        )
        return f"dict[{key_type}, {val_type}]"
    if origin is tuple:
        args = get_args(type_)
        if len(args) == 0:
            return "tuple"
        if len(args) == 2 and args[1] is Ellipsis:
            inner = type_to_str(
                args[0],
                subtypes,
                warn_with=warn_with,
                register_pydantic=register_pydantic,
            )
            return f"tuple[{inner}, ...]"
        formatted_types = ", ".join(
            type_to_str(
                arg,
                subtypes,
                warn_with=warn_with,
                register_pydantic=register_pydantic,
            )
            for arg in args
        )
        return f"tuple[{formatted_types}]"
    if origin is Annotated:
        args = get_args(type_)
        return type_to_str(
            args[0],
            subtypes,
            warn_with=warn_with,
            register_pydantic=register_pydantic,
        )
    if origin in (Literal, LiteralEx) or type_ in (Literal, LiteralEx):
        from enum import Enum

        args = get_args(type_)
        has_none = None in args
        non_none = [arg for arg in args if arg is not None]
        lit_types = {type(arg) for arg in non_none}
        base = "Literal"
        if len(lit_types) == 1:
            lit_type = next(iter(lit_types))
            if lit_type in (bool, int, bytes):
                base = lit_type.__name__
            elif issubclass(lit_type, Enum):
                enum_val_types = {type(arg.value) for arg in non_none}
                if len(enum_val_types) == 1:
                    enum_val_type = next(iter(enum_val_types))
                    if enum_val_type in (bool, int, bytes):
                        base = enum_val_type.__name__
        return f"Optional[{base}]" if has_none else base
    if Any in (origin, type_):
        return "Any"
    if Final in (origin, type_):
        return "Final"
    if subtypes is not None:
        subtypes.append(type_)
    if not hasattr(type_, "__name__"):
        msg = f"Unable to determine name of type '{type_}'."
        if warn_with is not None:
            warn_with(msg)
        else:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return "Any"
    if ModelStore.is_pydantic(type_):
        if register_pydantic:
            ModelStore.register(type_)
        return ModelStore.get_name(type_)
    return type_.__name__
