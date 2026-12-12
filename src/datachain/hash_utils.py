import hashlib
import inspect
import logging
import textwrap
from collections.abc import Iterator, Sequence
from typing import TypeAlias, TypeVar
from uuid import uuid4

from sqlalchemy import ClauseElement, ColumnElement

from datachain import json

logger = logging.getLogger("datachain")

T = TypeVar("T", bound=ColumnElement)
ColumnLike: TypeAlias = str | T


def _serialize_value(val, memo: dict[int, str]):
    """Helper to serialize arbitrary values inside an already-hashed node."""
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, ClauseElement):
        return {"$clause": memo[id(val)]}
    if isinstance(val, dict):
        return {k: _serialize_value(v, memo) for k, v in sorted(val.items())}
    if isinstance(val, (list, tuple)):
        return [_serialize_value(v, memo) for v in val]
    if callable(val):
        return val.__name__ if hasattr(val, "__name__") else str(val)
    return str(val)


def _iter_val_clauses(val) -> Iterator[ClauseElement]:
    if isinstance(val, ClauseElement):
        yield val
    elif isinstance(val, dict):
        for v in val.values():
            yield from _iter_val_clauses(v)
    elif isinstance(val, (list, tuple)):
        for v in val:
            yield from _iter_val_clauses(v)


def _iter_child_clauses(expr: ClauseElement) -> Iterator[ClauseElement]:
    from sqlalchemy.sql.elements import BindParameter

    if isinstance(expr, BindParameter):
        yield from _iter_val_clauses(expr.value)
    elif hasattr(expr, "_traverse_internals"):
        for attr_name, _ in expr._traverse_internals:
            if attr_name != "table" and hasattr(expr, attr_name):
                yield from _iter_val_clauses(getattr(expr, attr_name))


def _serialize_node(expr: ClauseElement, memo: dict[int, str]) -> dict:
    from sqlalchemy.sql.elements import BindParameter

    # Special case: BindParameter has non-deterministic 'key' attribute, only use value
    if isinstance(expr, BindParameter):
        return {"type": "bind", "value": _serialize_value(expr.value, memo)}
    if hasattr(expr, "_traverse_internals"):
        result = {"type": expr.__class__.__name__}
        for attr_name, _ in expr._traverse_internals:
            if attr_name == "table":
                continue
            if hasattr(expr, attr_name):
                result[attr_name] = _serialize_value(getattr(expr, attr_name), memo)
        return result
    return {"type": expr.__class__.__name__, "repr": str(expr)}


def _hash_clause_element(root: ClauseElement, memo: dict[int, str]) -> str:
    if (digest := memo.get(id(root))) is not None:
        return digest
    # Iterative post-order so linear chains of arbitrary depth never hit RecursionError.
    stack: list[tuple[ClauseElement, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        node_id = id(node)
        if node_id in memo:
            continue
        if ready:
            serialized = _serialize_node(node, memo)
            json_str = json.dumps(serialized, sort_keys=True, separators=(", ", ": "))
            memo[node_id] = hashlib.sha256(json_str.encode("utf-8")).hexdigest()
        else:
            stack.append((node, True))
            for child in _iter_child_clauses(node):
                if id(child) not in memo:
                    stack.append((child, False))
    return memo[id(root)]


def serialize_column_element(
    expr: str | ClauseElement, _memo: dict[int, str] | None = None
) -> dict:
    """Serialize a SQLAlchemy ColumnElement deterministically in O(|DAG|)."""
    if not isinstance(expr, ClauseElement):
        return {"type": "other", "repr": str(expr)}
    memo = _memo if _memo is not None else {}
    for child in _iter_child_clauses(expr):
        _hash_clause_element(child, memo)
    return _serialize_node(expr, memo)


def hash_column_elements(columns: ColumnLike | Sequence[ColumnLike]) -> str:
    """
    Hash a list of ColumnElements deterministically, dialect agnostic.
    Only accepts ordered iterables (like list or tuple).
    """
    # Handle case where a single ColumnElement is passed instead of a sequence
    if isinstance(columns, (ColumnElement, str)):
        columns = (columns,)

    memo: dict[int, str] = {}
    serialized = [serialize_column_element(c, _memo=memo) for c in columns]
    json_str = json.dumps(
        serialized, sort_keys=True, separators=(", ", ": ")
    )  # stable JSON
    return hashlib.sha256(json_str.encode("utf-8")).hexdigest()


def hash_callable(func, include_body: bool = True):
    """
    Calculate a deterministic hash from a callable.

    Hashing Strategy:
    - **include_body=True** (default):
        - **Named functions** (def): Uses source code via inspect.getsourcelines()
          → Produces stable hashes across Python versions and sessions
        - **Lambdas**: Uses bytecode (func.__code__.co_code)
          → Stable within same Python runtime, may differ across Python versions
        - **Callable objects** (with __call__): Extracts and hashes the __call__ method
    - **include_body=False**:
        - **Named functions**: Uses __module__ + __qualname__ (identity, body
          ignored). Module is included to distinguish functions with the same
          qualname defined in different modules.
        - **Lambdas**: Still hashed by bytecode — they share the name "<lambda>"
          and have no meaningful identity without their body.

    __name__ and __defaults__ are always included.

    Supported Callables:
    - Regular Python functions defined with 'def'
    - Lambda functions
    - Classes/instances with __call__ method (uses __call__ method's code)
    - Methods (both bound and unbound)

    Limitations and Edge Cases:
    - **Mock objects**: Cannot reliably hash Mock(side_effect=...) because the
      side_effect is not discoverable via inspection. Use regular functions instead.
    - **Built-in functions** (len, str, etc.): Cannot access __code__ attribute.
      Returns a random hash that changes on each call.
    - **C extensions**: Cannot access source or bytecode. Returns a random hash
      that changes on each call.
    - **Dynamically generated callables**: If __call__ is created via exec/eval
      or the behavior depends on runtime state, the hash won't reflect changes
      in behavior. Only the method's code is hashed, not captured state.
    - **Closure cell contents**: NOT hashed. If a callable's behavior depends on
      closed-over variables (e.g., a generator yielding from a captured list),
      two instances with different closures will produce identical hashes.
      Callers that need closure-aware identity must hash the closure data
      themselves. See ``lib.dc.values.read_values`` for a workaround.

    Args:
        func: A callable object (function, lambda, method, or object with __call__)
        include_body: If False, hash the function identity (__module__ +
            __qualname__) instead of its body. Lambdas always hash their
            bytecode regardless.

    Returns:
        str: SHA256 hexdigest of the callable's code and metadata. For unhashable
        callables (C extensions, built-ins), returns a hash of a random UUID that
        changes on each invocation.

    Raises:
        TypeError: If func is not callable

    Examples:
        >>> def my_func(x): return x * 2
        >>> hash_callable(my_func)  # Uses source code
        'abc123...'

        >>> hash_callable(my_func, include_body=False)  # Uses __module__ + __qualname__
        'xyz789...'

        >>> hash_callable(lambda x: x * 2)  # Uses bytecode
        'def456...'

        >>> class MyCallable:
        ...     def __call__(self, x): return x * 2
        >>> hash_callable(MyCallable())  # Hashes __call__ method
        'ghi789...'
    """
    if not callable(func):
        raise TypeError("Expected a callable")

    # Handle callable objects (instances with __call__)
    # If it's not a function or method, it must be a callable object
    if not inspect.isfunction(func) and not inspect.ismethod(func):
        # For callable objects, hash the __call__ method instead
        func = func.__call__

    # Determine if it is a lambda
    try:
        is_lambda = func.__name__ == "<lambda>"
    except AttributeError:
        # Some callables (like Mock objects) may not have __name__
        is_lambda = False

    if is_lambda:
        # Lambdas: always use bytecode — no meaningful name-based identity.
        try:
            payload = func.__code__.co_code
        except AttributeError:
            # Unlikely for lambdas, but handle it just in case
            logger.warning("Cannot hash lambda %r. Returning random hash.", func)
            payload = f"unhashable-{uuid4()}"
    elif include_body:
        # Named function with body: try source, fall back to bytecode.
        try:
            lines, _ = inspect.getsourcelines(func)
            payload = textwrap.dedent("".join(lines)).strip()
        except (OSError, TypeError):
            # Fallback: bytecode if source not available
            try:
                payload = func.__code__.co_code
            except AttributeError:
                # C extensions, built-ins - use random UUID
                # Returns different hash on each call to avoid caching unhashable
                # functions
                logger.warning(
                    "Cannot hash callable %r (likely C extension or built-in). "
                    "Returning random hash.",
                    func,
                )
                payload = f"unhashable-{uuid4()}"
    else:
        # Named function, identity only: use __module__ + __qualname__ to
        # distinguish functions with the same qualname defined in different
        # modules.
        module = getattr(func, "__module__", "") or ""
        qualname = getattr(func, "__qualname__", "") or ""
        payload = f"{module}.{qualname}"

    # Extras to distinguish functions with same code but different metadata
    extras = {
        "name": getattr(func, "__name__", ""),
        "defaults": getattr(func, "__defaults__", None),
    }

    # Compute SHA256
    h = hashlib.sha256()
    h.update(str(payload).encode() if isinstance(payload, str) else payload)
    h.update(str(extras).encode())
    return h.hexdigest()
