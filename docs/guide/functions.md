---
title: Function Library
---

# Function Library

DataChain ships built-in functions in `dc.func` that run inside the Query Engine as SQL. They never touch Python at runtime and execute at warehouse speed.

All functions are accessed through `dc.func` after `import datachain as dc`.

## Column Names and Values

A string passed to a function is a dotted column path: `dc.func.sum("price")`, `dc.func.path.file_ext("file.path")`, or `dc.func.isnone("sighting.pet.Cat.name")`. To pass a literal string where a function expects column paths (such as `coalesce`), wrap it with `dc.func.literal("...")`. In a comparison, strings and numbers are values; to compare with a column, use `dc.C("name")`:

```python
ext = dc.func.path.file_ext("file.path")
chain.filter(ext == "jpg")
chain.filter(ext == dc.C("expected_ext"))
```

## Distance Functions

Array distance functions for vector search and analytics:

```python
import datachain as dc

chain.mutate(
    cos_dist=dc.func.cosine_distance("embedding", target_embedding),
    euc_dist=dc.func.euclidean_distance("embedding", target_embedding),
)
```

- `cosine_distance(column, reference)`: cosine distance between two vectors
- `euclidean_distance(column, reference)`: Euclidean distance (for top-k L2 search, use `chain.similarity_search(..., metric="l2")`)

## Aggregate Functions

Standard SQL aggregates, usable in `group_by`:

```python
import datachain as dc

chain.group_by(
    avg_size=dc.func.avg("file.size"),
    total_size=dc.func.sum("file.size"),
    count=dc.func.count(),
    unique_labels=dc.func.count_distinct("label"),
    score_std=dc.func.stddev("score"),
    best_path=dc.func.arg_max("file.path", "score", tie_break="file.path"),
    fastest_path=dc.func.arg_min("file.path", "latency_ms", tie_break="file.path"),
    partition_by="category",
)
```

- `count(col=None)`: number of rows (or non-`None` values in `col`)
- `count_distinct(col)`: number of distinct non-`None` values (always returns non-nullable `int`, `0` when empty)
- `sum(col)`: total of a numeric column
- `avg(col)`: arithmetic mean
- `min(col)`, `max(col)`: minimum/maximum value
- `arg_max(val, order, *, tie_break=None)`: `val` from the row with the maximum non-`None` `order` (breaks ties by maximizing `tie_break`)
- `arg_min(val, order, *, tie_break=None)`: `val` from the row with the minimum non-`None` `order` (breaks ties by minimizing `tie_break`)
- `stddev(col, *, pop=False)`: sample (`pop=False`, default) or population (`pop=True`) standard deviation (`float | None`)
- `any_value(col)`: arbitrary value from the group
- `collect(col)`: gather values into a list
- `concat(col, separator="")`: concatenate string values

### Conditional Aggregates (`where=`)

Ten aggregates — `count`, `sum`, `avg`, `min`, `max`, `any_value`, `count_distinct`, `stddev`, `arg_max`, and `arg_min` — accept a boolean `where=` expression to aggregate a slice of rows within each group in a single SQL pass (`collect`, `concat`, and `xor_agg` do not accept `where=`):

```python
import datachain as dc

chain.group_by(
    total=dc.func.count(),
    passed=dc.func.count(where=dc.C("score") >= 0.8),
    pass_rate=dc.func.safe_divide("passed", "total"),
    pass_avg=dc.func.avg("latency_ms", where=dc.C("score") >= 0.8),
    unique_err_tasks=dc.func.count_distinct("task_id", where=dc.C("status") == "error"),
    sample_err=dc.func.any_value("error", where=dc.C("status") == "error"),
    partition_by="arm",
    having=dc.C("total") >= 10,
)
```

When no rows match `where=` in a group, `count(where=...)` and `count_distinct(..., where=...)` return `0`, while the other aggregates return `None` (or `[]`/`{}` for array/dict columns in `any_value`, `arg_max`, and `arg_min`). Rows where the predicate evaluates to SQL `NULL` are excluded.

### Aggregation Rules and Gotchas

- **Derived sibling expressions** in `group_by()` and `group_runs()` can reference `partition_by` keys, built-in run columns (`count`, and `start`/`end`/`duration` when `time=` is set), or other output columns in any keyword order — circular dependencies and references to ungrouped input columns are rejected.
- **Aggregate expressions** cannot consume sibling aggregate outputs directly (compute derived expressions from siblings instead).
- **`having=`** is supported on `group_by()` only (use `.filter(...)` after `group_runs()`). `having=` predicates must evaluate to `bool` over output or partition columns and cannot contain direct aggregate calls.
- **Scalar chain counts** use `chain.filter(pred).count()`; `where=` is on `dc.func.*` aggregates inside `group_by()` / `group_runs()`.

## Window Functions

Partitioned and rolling analytics without leaving the engine:

```python
import datachain as dc

w = dc.func.window(partition_by="episode_id", order_by="ts")
w_roll = dc.func.window(partition_by="episode_id", order_by="ts", rows=(-2, 0))

chain.mutate(
    row_num=dc.func.row_number().over(w),
    running_rank=dc.func.rank().over(w),
    first_state=dc.func.first("state").over(w),
    prev_value=dc.func.lag("value", 1, 0.0).over(w),
    next_state=dc.func.lead("state", 1, "end").over(w),
    rolling_avg=dc.func.avg("value").over(w_roll),
)
```

- `window(partition_by=None, order_by=None, desc=False, *, rows=None, range_=None)`: creates a window spec (all arguments are optional):
  - `partition_by`: column name(s), `dc.C(...)` expression(s), or scalar `dc.func.*` expression(s) (e.g. `partition_by=dc.func.path.file_ext("file.path")`; `None` treats all rows as a single partition)
  - `order_by`: column name(s), `dc.C(...)` expression(s), or scalar `dc.func.*` expression(s) (e.g. `order_by=dc.func.string.length("name")`); individual `dc.C(...)` expressions can carry explicit modifiers like `dc.C("ts").desc()`
  - `desc`: set `True` to order expressions without an explicit direction modifier descending
  - `rows=(start, end)`: row-offset frame bounds relative to the current row (`None` = unbounded, `0` = current row, negative = preceding, positive = following); mutually exclusive with `range_`
  - `range_=(start, end)`: value-range frame bounds relative to a single numeric `order_by` column; mutually exclusive with `rows`
- `rank()`: rank with gaps for ties
- `dense_rank()`: rank without gaps
- `row_number()`: sequential row number within partition
- `first(col)`: first value in the window frame (can return `None` when the first row's value is `None`; does not skip `None` values)
- `lag(col, offset=1, default=None)`: value from `offset` rows before the current row in the partition
- `lead(col, offset=1, default=None)`: value from `offset` rows after the current row in the partition
- Standard aggregates (`count`, `sum`, `avg`, `min`, `max`) also support `.over(w)` for running and rolling totals

## JSON Functions

Extract typed scalars from JSON string or `dict` columns directly in SQL with `dc.func.json_extract()`:

```python
import datachain as dc

chain.mutate(
    name=dc.func.json_extract("meta", "$.user.name"),
    score=dc.func.json_extract("meta", "$.score", result_type=float),
    ok=dc.func.json_extract("meta", "$.ok", result_type=bool),
    first_tag=dc.func.json_extract("meta", "$.tags[0]"),
)
```

- `json_extract(col, path, *, result_type=str)`: extracts a scalar value as `str`, `int`, `float`, or `bool`.
  - Paths use `$` for the root (`$.items[0].name` or `items[0].name`), `$[0]` for a root array, and double-quoted keys for special characters (`$."my-key"`).
  - Returns `None` on invalid JSON, missing paths, JSON `null`, or type mismatches (`str` and `bool` are strict; `int` matches signed 64-bit JSON integers; `float` matches JSON integers and floats).

## Path Functions

Work natively with storage paths via `dc.func.path.*`:

```python
import datachain as dc

chain.mutate(
    ext=dc.func.path.file_ext("file.path"),
    stem=dc.func.path.file_stem("file.path"),
    filename=dc.func.path.name("file.path"),
    parent=dc.func.path.parent("file.path"),
)
```

## Conditional Functions

SQL-style branching and `None` handling:

```python
import datachain as dc

chain.mutate(
    # Two-branch conditional (supports expressions in both branches)
    effective_score=dc.func.ifelse(
        dc.C("status") == "ok", dc.C("score"), dc.C("fallback_score")
    ),
    status=dc.func.ifelse(dc.func.isnone("result"), "pending", "done"),
    # Default when a column or expression is None (bare string default is a literal)
    display_name=dc.func.ifnone("nickname", "anonymous"),
    safe_cost=dc.func.ifnone("cost_usd", 0.0),
    # Multi-column fallback chain (strings are column names; use literal() for strings)
    filled_cost=dc.func.coalesce("cost_usd", "fallback_usd", 0.0),
    # Multi-branch conditional (3+ branches)
    tier=dc.func.case(
        (dc.C("score") > 0.9, "high"),
        (dc.C("score") > 0.5, "medium"),
        else_="low",
    ),
)
```

- `ifelse(cond, true_val, false_val)`: primary two-branch conditional; both branches accept literals as well as `dc.C(...)` and `dc.func.*` expressions
- `ifnone(col, default)`: primary single-fallback default when `col` is `None` (bare string `default` is a literal; pass `dc.C("other")` for a fallback column; for float `NaN` replacement use `chain.fillna()`)
- `isnone(col)`: null check
- `case((cond, val), ..., else_=)`: multi-branch alternative to `ifelse` for 3+ branches
- `coalesce(*args)`: multi-column alternative to `ifnone` (first non-`NULL` value left-to-right; strings are column names, wrap string literals with `dc.func.literal(...)`)

## String Functions

String operations via `dc.func.string.*`:

- `length(col)`: string length
- `split(col, sep)`: split on separator
- `replace(col, old, new)`: substring replacement
- `regexp_replace(col, pattern, replacement)`: regex-based replacement. Matching
  is case-sensitive by default. Prepend the `(?i)` inline flag to the pattern
  for case-insensitive matching (e.g. `r"(?i)foo"`).

```python
import datachain as dc

chain.mutate(
    # Replace any digit run with "X"
    masked=dc.func.string.regexp_replace("text", r"\d+", "X"),
    # Case-insensitive replacement: matches "foo", "FOO", "Foo", ...
    normalized=dc.func.string.regexp_replace("text", r"(?i)foo", "bar"),
)
```

## Numeric / Bit Functions

- `greatest(*args)`, `least(*args)`: row-wise maximum / minimum across columns or literals (mixing `int` and `float` widens the result to `float`)
- `safe_divide(num, denom, default=None)`: returns a floating-point ratio, or `default` (default `None`) when `denom == 0` or either operand is missing
- `%` with a column as the divisor returns `int | None`, because modulo by zero yields `None` (wrap with `dc.func.ifnone(..., 0)` if you want a non-nullable `int`)
- `//` with a column as the divisor is also typed `int | None`; division by zero yields `None` locally (DuckDB) but fails on ClickHouse — guard portably with `dc.func.ifelse(dc.C("b") != 0, dc.C("a") // dc.C("b"), 0)`, and wrap that in `dc.func.ifnone(..., 0)` if you need a non-nullable `int`
- Unlike in Python, `//` and `%` round toward zero: `-7 // 2` is `-3` and `-7 % 2` is `-1`
- `bit_and(col_a, col_b)`, `bit_or`, `bit_xor`: bitwise operations
- `bit_hamming_distance(col_a, col_b)`: Hamming distance between bit vectors

## Hash Functions

- `int_hash_64(col)`: integer hash producing a 64-bit integer
- `sip_hash_64(col)`: SipHash-2-4 producing a 64-bit integer (ClickHouse only)
