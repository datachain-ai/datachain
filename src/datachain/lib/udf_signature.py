import inspect
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any, ForwardRef, get_args, get_origin, get_type_hints

from datachain.lib.data_model import (
    DataType,
    DataTypeNames,
    is_chain_type,
    unwrap_optional,
    validate_chain_type,
)
from datachain.lib.schema.codec import resolve_compat_annotation
from datachain.lib.schema.graph import validate_signal_names
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import UDFBase, reject_var_params
from datachain.lib.utils import (
    AbstractUDF,
    DataChainParamsError,
    callable_name,
    type_to_str,
)


def _resolve_annotation(anno: Any, func: Callable) -> Any:
    """Resolve one annotation using the callable's module namespace."""
    target = inspect.unwrap(func)
    while isinstance(target, partial):
        target = inspect.unwrap(target.func)
    if not hasattr(target, "__globals__"):
        target = inspect.unwrap(target.__call__)
    namespace = getattr(target, "__globals__", {})
    try:
        resolved = get_type_hints(
            SimpleNamespace(__annotations__={"value": anno}), globalns=namespace
        )["value"]
        return anno if isinstance(resolved, ForwardRef) else resolved
    except Exception:  # noqa: BLE001
        return anno


def _param_column_types(
    params: str | Sequence[str], annotations: dict[str, Any], batched: bool
) -> dict[str, Any]:
    # Match positional columns to annotations for batched UDF validation.
    columns = [params] if isinstance(params, str) else params
    resolved = dict.fromkeys(columns, Any)
    if batched:
        for column, anno in zip(columns, annotations.values(), strict=False):
            if anno is not inspect.Parameter.empty:
                resolved[column] = anno
    return resolved


class UdfSignatureError(DataChainParamsError):
    def __init__(self, chain: str, msg):
        suffix = f"(dataset '{chain}')" if chain else ""
        super().__init__(f"processor signature error{suffix}: {msg}")


@dataclass
class UdfSignature:  # noqa: PLW1641
    func: Callable | UDFBase
    params: dict[str, DataType | Any]
    output_schema: SignalSchema

    DEFAULT_RETURN_TYPE = str

    @classmethod
    def parse(
        cls,
        chain: str,
        signal_map: dict[str, Callable],
        func: UDFBase | Callable | None = None,
        params: str | Sequence[str] | None = None,
        output: DataType | Sequence[str] | dict[str, DataType] | None = None,
        is_generator: bool = True,
        is_batch_map: bool = False,
        allow_list_return: bool = False,
    ) -> "UdfSignature":
        keys = ", ".join(signal_map.keys())
        if len(signal_map) > 1:
            raise UdfSignatureError(
                chain,
                f"multiple signals '{keys}' are not supported in processors."
                " Chain multiple processors instead.",
            )
        udf_func: UDFBase | Callable
        if len(signal_map) == 1:
            if func is not None:
                raise UdfSignatureError(
                    chain,
                    (
                        "processor can't have signal "
                        f"'{keys}' with function '{callable_name(func)}'"
                    ),
                )
            signal_name, udf_func = next(iter(signal_map.items()))
        else:
            if func is None:
                raise UdfSignatureError(chain, "user function is not defined")

            udf_func = func
            signal_name = None

        if not isinstance(udf_func, UDFBase) and not callable(udf_func):
            raise UdfSignatureError(
                chain,
                f"UDF '{callable_name(udf_func)}' is not callable",
            )

        func_params_map_sign, func_outs_sign, is_iterator, has_return_annotation = (
            cls._func_signature(
                chain,
                udf_func,
                is_batch_map=is_batch_map,
                ignore_return_annotation=is_batch_map
                and bool(output)
                and not isinstance(output, (str, Sequence)),
                allow_list_return=allow_list_return,
            )
        )

        reject_var_params(
            udf_func,
            f"function '{callable_name(udf_func)}'",
            columns_explicit=params is not None,
        )

        # For generators/aggregators, users must return an Iterator/Generator
        # (or list[T] for flat_map).
        if is_generator and has_return_annotation and not is_iterator:
            expected = (
                "Iterator/Generator or list[T]"
                if allow_list_return
                else "Iterator/Generator"
            )
            raise UdfSignatureError(
                chain,
                (
                    f"function '{callable_name(udf_func)}' cannot be used in "
                    f"{'flat_map()' if allow_list_return else 'generator/aggregator'} "
                    f"because it returns a type that is not {expected}. "
                    f"Instead, it returns '{func_outs_sign}'"
                ),
            )

        udf_params: dict[str, DataType | Any] = {}
        if params is not None:
            udf_params = _param_column_types(params, func_params_map_sign, is_batch_map)
        elif func_params_map_sign:
            udf_params = {
                param: (
                    param_type if param_type is not inspect.Parameter.empty else Any
                )
                for param, param_type in func_params_map_sign.items()
            }

        if output:
            # Use the actual resolved function (udf_func) for clearer error messages
            udf_output_map = UdfSignature._validate_output(
                chain, signal_name, udf_func, func_outs_sign, output
            )
        else:
            if not func_outs_sign:
                raise UdfSignatureError(
                    chain,
                    f"outputs are not defined in function '{callable_name(udf_func)}'"
                    " hints or 'output'",
                )

            if not signal_name:
                raise UdfSignatureError(
                    chain,
                    "signal name is not specified."
                    " Define it as signal name 's1=func() or in 'output'",
                )

            if isinstance(func_outs_sign, tuple):
                udf_output_map = {
                    signal_name + f"_{num}": typ
                    for num, typ in enumerate(func_outs_sign)
                }
            else:
                udf_output_map = {signal_name: func_outs_sign[0]}

        validate_signal_names(udf_output_map, allow_sys=True)
        for signal, anno in udf_output_map.items():
            UdfSignature._validate_type(chain, signal, anno)
        output_schema = SignalSchema(
            {k: resolve_compat_annotation(v) for k, v in udf_output_map.items()}
        )
        output_schema.graph.validate_collisions()

        return cls(
            func=udf_func,
            params=udf_params,
            output_schema=output_schema,
        )

    @staticmethod
    def _validate_type(chain, signal: str, anno) -> None:
        validate_chain_type(anno)
        if not is_chain_type(anno):
            raise UdfSignatureError(
                chain,
                f"output type '{type_to_str(anno)}' of signal"
                f" '{signal}' is not supported."
                f" Please use DataModel types: {DataTypeNames}",
            )

    @staticmethod
    def _validate_output(chain, signal_name, func, func_outs_sign, output):
        if isinstance(output, str):
            output = [output]
        if isinstance(output, Sequence):
            if len(func_outs_sign) != len(output):
                raise UdfSignatureError(
                    chain,
                    (
                        f"length of outputs names ({len(output)}) and function "
                        f"'{callable_name(func)}' return type length "
                        f"({len(func_outs_sign)}) does not match"
                    ),
                )

            udf_output_map = dict(zip(output, func_outs_sign, strict=False))
        elif isinstance(output, dict):
            for key in output:
                if not isinstance(key, str):
                    raise UdfSignatureError(
                        chain,
                        f"output signal '{key}' has type '{type(key)}'"
                        " while 'str' is expected",
                    )
            udf_output_map = output
        else:
            # the reason first: otherwise a rejected type reads as a bad output shape
            validate_chain_type(output)
            if not is_chain_type(output):
                raise UdfSignatureError(
                    chain,
                    f"unknown output type: {output}. List of signals or dict of"
                    " signals to function are expected.",
                )
            udf_output_map = {signal_name: output}
        return udf_output_map

    def __eq__(self, other) -> bool:
        return (
            self.func == other.func
            and self.params == other.params
            and self.output_schema.values == other.output_schema.values
        )

    @staticmethod
    def _func_signature(
        chain: str,
        udf_func: Callable | UDFBase,
        is_batch_map: bool = False,
        ignore_return_annotation: bool = False,
        allow_list_return: bool = False,
    ) -> tuple[dict[str, type], Sequence[type], bool, bool]:
        if isinstance(udf_func, AbstractUDF):
            func = udf_func.process  # type: ignore[unreachable]
        else:
            func = udf_func

        sign = inspect.signature(func)
        input_map = {
            prm.name: _resolve_annotation(prm.annotation, func)
            for prm in sign.parameters.values()
        }
        is_iterator = False

        anno = (
            inspect.Signature.empty
            if ignore_return_annotation
            else _resolve_annotation(sign.return_annotation, func)
        )
        has_return_annotation = anno != inspect.Signature.empty
        if anno == inspect.Signature.empty:
            output_types: list[type] = []
        else:
            if allow_list_return:
                anno, _ = unwrap_optional(anno)
            orig = get_origin(anno)
            is_batch_list = is_batch_map and orig is list and bool(get_args(anno))
            is_flat_list = allow_list_return and (anno is list or orig is list)
            if is_batch_list:
                anno = get_args(anno)[0]
                orig = get_origin(anno)
            elif is_flat_list:
                is_iterator = True
                args = get_args(anno)
                if len(args) > 1:
                    raise UdfSignatureError(
                        chain,
                        f"function '{callable_name(func)}' should return list with "
                        f"a single element type while '{args}' are specified",
                    )
                anno = args[0] if args else UdfSignature.DEFAULT_RETURN_TYPE
                orig = get_origin(anno)
            elif is_batch_map and not (
                inspect.isclass(orig) and issubclass(orig, Iterator)
            ):
                raise UdfSignatureError(
                    chain,
                    f"batch_map() function {callable_name(func)!r} must return "
                    f"list[T] or Iterator[T], where T describes one row; got {anno}. "
                    "For embeddings, return list[list[float]]; "
                    "use map() for scalar functions or output= "
                    "to specify the output row type",
                )
            if (
                not is_batch_list
                and not is_flat_list
                and inspect.isclass(orig)
                and issubclass(orig, Iterator)
            ):
                args = get_args(anno)
                # For typing.Iterator without type args, default to DEFAULT_RETURN_TYPE
                if len(args) == 0:
                    is_iterator = True
                    anno = UdfSignature.DEFAULT_RETURN_TYPE
                    orig = get_origin(anno)
                else:
                    # typing.Generator[T, S, R] has 3 args; allow that shape
                    if len(args) > 1 and not (
                        issubclass(orig, Generator) and len(args) == 3
                    ):
                        raise UdfSignatureError(
                            chain,
                            (
                                f"function '{callable_name(func)}' should return "
                                "iterator with a single value while "
                                f"'{args}' are specified"
                            ),
                        )
                    is_iterator = True
                    anno = args[0]
                    orig = get_origin(anno)

            if orig and orig is tuple:
                output_types = tuple(get_args(anno))  # type: ignore[assignment]
            else:
                output_types = [anno]

        if not output_types:
            output_types = [UdfSignature.DEFAULT_RETURN_TYPE]

        return input_map, output_types, is_iterator, has_return_annotation
