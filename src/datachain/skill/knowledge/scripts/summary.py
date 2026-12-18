import argparse
import inspect
import json
import math
from collections import Counter
from datetime import datetime
from typing import TYPE_CHECKING, get_origin

from schema import extract_schema
from utils import dc_import, human_size, write_json

from datachain.lib.data_model import unwrap_optional

if TYPE_CHECKING:
    from datachain import DataChain
    from datachain.skill.knowledge.types import ColumnSummary, SummarySnapshot


def _hs(nbytes):
    """Human-readable size without space: 3.3KB, 1.1MB."""
    return human_size(nbytes).replace(" ", "")


SAMPLE_THRESHOLD = 50_000
SAMPLE_SIZE = 20_000

SEP = ", "


def _is_file_subclass(typ):
    try:
        from datachain.lib.file import File

        return inspect.isclass(typ) and issubclass(typ, File)
    except ImportError:
        return False


def _file_parent_paths(schema):
    """Return dot paths whose type is a DataChain File model."""
    file_paths = set()

    def visit(path, typ):
        typ, _ = unwrap_optional(typ)
        if _is_file_subclass(typ):
            file_paths.add(".".join(path))
            return

        fields = getattr(typ, "model_fields", None)
        if not fields:
            return

        for name, field in fields.items():
            visit([*path, name], field.annotation)

    for name, typ in schema.items():
        visit([name], typ)

    return file_paths


def _classify_columns(flat_schema, schema):
    """Classify flattened schema columns into categories.

    Returns dict of {dot_path: {"type": py_type, "category": str}}.
    """
    columns = {}
    file_parents = _file_parent_paths(schema)

    for dot_path, typ in flat_schema.items():
        path = dot_path.split(".")
        parent = ".".join(path[:-1]) if len(path) > 1 else None
        field_name = path[-1]
        is_file_field = parent in file_parents if parent else False

        category = _classify_type(typ, field_name, is_file_field)
        columns[dot_path] = {
            "type": typ,
            "category": category,
        }

    return columns


def _classify_type(typ, field_name, is_file_field):  # noqa: PLR0911
    typ, _ = unwrap_optional(typ)
    if field_name == "size" and is_file_field and typ in (int, float):
        return "file_size"
    if typ in (int, float):
        return "numeric"
    if typ is bool:
        return "bool"
    if typ is str:
        return "string"
    if typ is datetime:
        return "datetime"
    origin = get_origin(typ)
    if origin is list:
        return "list"
    return "unknown"


def _safe_alias(base, taken):
    alias = base
    n = 0
    while alias in taken:
        n += 1
        alias = f"{base}_{n}"
    taken.add(alias)
    return alias


def _is_finite_num(val):
    return val is not None and not (isinstance(val, float) and not math.isfinite(val))


def _column_aggs(col_path, cat, prefix, taken):
    """Return list of (alias, expr, stat_name) SQL aggregates for one column."""
    from datachain import C, func

    col = C(col_path)
    raw = []
    if cat != "datetime":
        raw.append(("null_count", func.count(where=col.is_(None))))
    if cat in ("numeric", "file_size", "datetime"):
        raw.extend([("min", func.min(col)), ("max", func.max(col))])
    if cat == "file_size":
        raw.append(("sum", func.sum(col)))
    elif cat == "bool":
        raw.append(("true_count", func.count(where=col == True)))  # noqa: E712
    elif cat == "string":
        raw.extend(
            [
                ("unique_count", func.count_distinct(col)),
                ("avg_len", func.avg(func.string.length(col))),
            ]
        )
    elif cat == "list":
        raw.extend(
            [
                ("len_min", func.min(func.array.length(col))),
                ("len_max", func.max(func.array.length(col))),
            ]
        )
    return [(_safe_alias(f"{prefix}_{stat}", taken), expr, stat) for stat, expr in raw]


def _run_agg_batch(working, col_specs):
    """Execute one group_by batch of (col_path, [(alias, expr, stat), ...])."""
    from datachain import func

    taken = (
        {c.split(".")[0] for c, _ in col_specs}
        | {c for c, _ in col_specs}
        | {alias for _, specs in col_specs for alias, _, _ in specs}
    )
    count_key = _safe_alias("_dc_nrows", taken)
    aggs = {count_key: func.count()}
    key_map = {}
    for col_path, specs in col_specs:
        for alias, expr, stat in specs:
            aggs[alias] = expr
            key_map[alias] = (col_path, stat)

    keys = list(aggs)
    rows = working.group_by(**aggs).to_list(*keys)
    if not rows or not rows[0][0]:
        return {}
    row = rows[0]
    total_count = row[0]
    result = {}
    for key, val in zip(keys, row, strict=True):
        if key in key_map:
            col_path, stat = key_map[key]
            result.setdefault(col_path, {"total": total_count})[stat] = val
    return result


def _compute_aggregates(working, columns, warnings_list=None):
    """Compute SQL-pushable column stats in one group_by, falling back per column."""
    taken = {c.split(".")[0] for c in columns} | set(columns)
    col_specs = [
        (col_path, _column_aggs(col_path, info["category"], f"_dc_s{idx}", taken))
        for idx, (col_path, info) in enumerate(columns.items())
        if info["category"] != "unknown"
    ]
    if not col_specs:
        return {}

    try:
        return _run_agg_batch(working, col_specs)
    except Exception as e:  # noqa: BLE001
        if len(col_specs) == 1:
            if warnings_list is not None:
                warnings_list.append(f"aggregates ({col_specs[0][0]}): {e}")
            return {}

    result = {}
    for col_path, specs in col_specs:
        try:
            result.update(_run_agg_batch(working, [(col_path, specs)]))
        except Exception as e:  # noqa: BLE001
            if warnings_list is not None:
                warnings_list.append(f"aggregates ({col_path}): {e}")
    return result


def _fetch_column_values(working, col_paths):
    """Fetch all values for given columns in a single to_list call.

    Returns dict of {col_path: list_of_values}.
    """
    if not col_paths:
        return {}
    try:
        rows = working.to_list(*col_paths)
    except Exception:  # noqa: BLE001
        return {}

    result = {col: [] for col in col_paths}
    for row in rows:
        for i, col in enumerate(col_paths):
            result[col].append(row[i])
    return result


def _percentiles(values, *quantiles):
    """Compute percentiles from a sorted list of non-None values."""
    n = len(values)
    if n == 0:
        return [None] * len(quantiles)
    result = []
    for q in quantiles:
        idx = min(int(n * q), n - 1)
        result.append(values[idx])
    return result


def _null_pct(values):
    if not values:
        return 0.0
    n_null = sum(1 for v in values if v is None)
    return round(n_null / len(values) * 100, 1)


def _agg_null_pct(col_agg, values):
    total = col_agg.get("total")
    if "null_count" in col_agg and total:
        return round(col_agg["null_count"] / total * 100, 1)
    return _null_pct(values)


def _summarize_numeric(col_path, agg_data, values):
    """Summarize a numeric column: min-max, p50, p95."""
    col_agg = agg_data.get(col_path, {})
    mn = col_agg.get("min")
    mx = col_agg.get("max")
    if not _is_finite_num(mn):
        mn = None
    if not _is_finite_num(mx):
        mx = None

    non_null = sorted(v for v in values if _is_finite_num(v))
    null_rate = _agg_null_pct(col_agg, values)

    if not non_null:
        if mn is not None and mx is not None:
            parts = [f"{_sig(mn)} - {_sig(mx)}"]
            if null_rate > 0:
                parts.append(f"{null_rate}% null")
            return {
                "line": SEP.join(parts),
                "stats": {"min": mn, "max": mx, "null_pct": null_rate},
            }
        return {"line": "", "stats": {"null_pct": null_rate}}

    p50, p95 = _percentiles(non_null, 0.5, 0.95)
    if mn is None:
        mn = non_null[0]
    if mx is None:
        mx = non_null[-1]

    parts = [
        f"{_sig(mn)} - {_sig(mx)}",
        f"p50={_sig(p50)}",
        f"p95={_sig(p95)}",
    ]
    if null_rate > 0:
        parts.append(f"{null_rate}% null")

    return {
        "line": SEP.join(parts),
        "stats": {
            "min": mn,
            "max": mx,
            "p50": p50,
            "p95": p95,
            "null_pct": null_rate,
        },
    }


def _summarize_file_size(col_path, agg_data, values):
    """Summarize a file size column: min-max, optional p50 in human units."""
    col_agg = agg_data.get(col_path, {})
    mn = col_agg.get("min")
    mx = col_agg.get("max")
    total = col_agg.get("sum")

    non_null = sorted(v for v in values if v is not None)
    null_rate = _agg_null_pct(col_agg, values)

    if not non_null and mn is None:
        return {"line": "", "stats": {"null_pct": null_rate}}

    if non_null:
        (p50,) = _percentiles(non_null, 0.5)
    else:
        p50 = None

    if mn is None and non_null:
        mn = non_null[0]
    if mx is None and non_null:
        mx = non_null[-1]

    parts = []
    if mn is not None and mx is not None:
        parts.append(f"{_hs(mn)} - {_hs(mx)}")
    if p50 is not None:
        parts.append(f"p50={_hs(p50)}")
    if null_rate > 0:
        parts.append(f"{null_rate}% null")

    stats = {"null_pct": null_rate}
    if mn is not None:
        stats["min"] = mn
    if mx is not None:
        stats["max"] = mx
    if p50 is not None:
        stats["p50"] = p50
    if total is not None:
        stats["sum"] = total

    return {"line": SEP.join(parts), "stats": stats}


def _is_low_card_string(total, unique_count):
    if total == 0:
        return False
    return unique_count <= 20 or (unique_count / total) < 0.05


def _agg_non_null(col_agg):
    if col_agg and "total" in col_agg and "null_count" in col_agg:
        return col_agg["total"] - col_agg["null_count"]
    return None


def _summarize_string(col_path, agg_data, values):
    """Summarize a string column: low-card top values or high-card uniqueness."""
    col_agg = agg_data.get(col_path, {})
    null_rate = _agg_null_pct(col_agg, values)
    non_null_vals = [v for v in values if v is not None]

    agg_nn = _agg_non_null(col_agg)
    if agg_nn is not None and "unique_count" in col_agg:
        total = agg_nn
        unique_count = col_agg["unique_count"]
        avg_len = col_agg.get("avg_len") or 0
    else:
        total = len(non_null_vals)
        unique_count = len(set(non_null_vals))
        avg_len = sum(len(str(v)) for v in non_null_vals) / total if total > 0 else 0

    if total == 0:
        return {
            "line": "100% null" if null_rate == 100 else "",
            "stats": {"null_pct": null_rate},
            "sub_category": "string_high_card",
        }
    if _is_low_card_string(total, unique_count):
        return _summarize_string_low_card(
            non_null_vals,
            len(non_null_vals) or total,
            unique_count,
            null_rate,
        )
    return _format_string_high_card(
        unique_count, unique_count / total, avg_len, null_rate
    )


def _summarize_string_low_card(non_null, total, unique_count, null_rate):
    """Format low-cardinality string: top values with percentages."""
    counts = Counter(non_null).most_common(3)
    parts = []
    for val, cnt in counts:
        pct = round(cnt / total * 100, 0)
        display = str(val) if len(str(val)) <= 20 else str(val)[:17] + "..."
        parts.append(f"{display} {int(pct)}%")
    if null_rate > 0:
        parts.append(f"{null_rate}% null")
    return {
        "line": SEP.join(parts),
        "stats": {
            "top_values": [
                {"value": v, "pct": round(c / total * 100, 1)} for v, c in counts
            ],
            "unique_count": unique_count,
            "null_pct": null_rate,
        },
        "sub_category": "string_low_card",
    }


def _format_string_high_card(unique_count, ratio, avg_len, null_rate):
    """Format high-cardinality string: uniqueness + avg length."""
    uniq_pct = round(ratio * 100, 0)

    parts = []
    if uniq_pct >= 95:
        parts.append(f"{int(uniq_pct)}% unique")
    else:
        parts.append(f"{unique_count} unique")
    if avg_len > 0:
        parts.append(f"avg len {int(avg_len)}")
    if null_rate > 0:
        parts.append(f"{null_rate}% null")

    return {
        "line": SEP.join(parts),
        "stats": {
            "unique_count": unique_count,
            "unique_pct": round(ratio * 100, 1),
            "avg_len": round(avg_len, 1),
            "null_pct": null_rate,
        },
        "sub_category": "string_high_card",
    }


def _summarize_bool(col_path, agg_data, values):
    """Summarize a bool column: true X%, false Y%."""
    col_agg = agg_data.get(col_path, {})
    null_rate = _agg_null_pct(col_agg, values)

    agg_nn = _agg_non_null(col_agg)
    if agg_nn is not None and "true_count" in col_agg:
        total = agg_nn
        true_count = col_agg["true_count"]
    else:
        non_null = [v for v in values if v is not None]
        total = len(non_null)
        true_count = sum(1 for v in non_null if v)

    if total == 0:
        return {"line": "", "stats": {"null_pct": null_rate}}

    true_pct = round(true_count / total * 100, 0)
    false_pct = 100 - true_pct

    parts = [f"true {int(true_pct)}%", f"false {int(false_pct)}%"]
    if null_rate > 0:
        parts.append(f"{null_rate}% null")

    true_pct_exact = round(true_count / total * 100, 1)
    return {
        "line": SEP.join(parts),
        "stats": {"true_pct": true_pct_exact, "null_pct": null_rate},
    }


def _summarize_datetime(col_path, agg_data):
    """Summarize a datetime column: min to max."""
    col_agg = agg_data.get(col_path, {})
    mn = col_agg.get("min")
    mx = col_agg.get("max")

    if mn is None and mx is None:
        return {"line": "", "stats": {}}

    def fmt(dt):
        if hasattr(dt, "strftime"):
            return dt.strftime("%Y-%m-%d")
        return str(dt)

    parts = []
    if mn is not None and mx is not None:
        parts.append(f"{fmt(mn)} - {fmt(mx)}")
    elif mn is not None:
        parts.append(f"from {fmt(mn)}")
    else:
        parts.append(f"until {fmt(mx)}")

    stats = {}
    if mn is not None:
        stats["min"] = str(mn)
    if mx is not None:
        stats["max"] = str(mx)

    return {"line": SEP.join(parts), "stats": stats}


def _summarize_list(col_path, agg_data, values):
    """Summarize a list column: len min-max, p50."""
    col_agg = agg_data.get(col_path, {})
    null_rate = _agg_null_pct(col_agg, values)
    mn = col_agg.get("len_min")
    mx = col_agg.get("len_max")

    non_null = [v for v in values if v is not None]
    if not non_null and mn is None:
        return {"line": "", "stats": {"null_pct": null_rate}}

    if non_null:
        lengths = sorted(
            len(v) if isinstance(v, (list, tuple)) else 0 for v in non_null
        )
        if mn is None:
            mn = lengths[0]
        if mx is None:
            mx = lengths[-1]
        (p50,) = _percentiles(lengths, 0.5)
    else:
        p50 = None

    parts = [f"len {mn} - {mx}"]
    if p50 is not None:
        parts.append(f"p50={p50}")
    if null_rate > 0:
        parts.append(f"{null_rate}% null")

    stats = {
        "len_min": mn,
        "len_max": mx,
        "null_pct": null_rate,
    }
    if p50 is not None:
        stats["len_p50"] = p50

    return {
        "line": SEP.join(parts),
        "stats": stats,
    }


def _sig(val, n=3):  # noqa: PLR0911
    """Round to n significant digits for display."""
    if val is None:
        return "?"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return str(val)
        if val == 0:
            return "0"
        magnitude = math.floor(math.log10(abs(val))) if val != 0 else 0
        if magnitude >= n:
            return str(round(val))
        decimals = max(0, n - 1 - magnitude)
        return f"{val:.{decimals}f}"
    return str(val)


def _format_count(count):
    """Format row count with K/M suffix."""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def _build_overview(total_rows, columns_info, col_results, schema):
    """Build the one-line dataset overview."""
    parts = [f"{_format_count(total_rows)} items", f"{len(schema)} cols"]

    total_size = 0
    for col_path, info in columns_info.items():
        if info["category"] == "file_size":
            s = col_results.get(col_path, {}).get("stats", {}).get("sum")
            if s:
                total_size += s
    if total_size > 0:
        parts.append(_hs(total_size))

    for col_path, res in col_results.items():
        field_name = col_path.split(".")[-1]
        is_format = field_name in ("format", "ext", "extension")
        is_low_card = res.get("category") == "string_low_card"
        if is_format and is_low_card:
            top = res.get("stats", {}).get("top_values", [])
            if top:
                parts.append(top[0]["value"])
            break

    for w_col, h_col in [
        ("width", "height"),
        ("info.width", "info.height"),
    ]:
        w_res = col_results.get(w_col)
        h_res = col_results.get(h_col)
        if w_res and h_res:
            w_p50 = w_res.get("stats", {}).get("p50")
            h_p50 = h_res.get("stats", {}).get("p50")
            if w_p50 is not None and h_p50 is not None:
                parts.append(f"~{int(w_p50)}x{int(h_p50)}")
            break

    return SEP.join(parts)


def dataset_summary_from_chain(chain: "DataChain") -> "SummarySnapshot":
    """Compute per-field stats and overview from an open DataChain.

    Calls chain.persist() internally for efficient multi-query execution.
    """
    warnings_list: list[str] = []

    schema = extract_schema(chain)
    flat_schema = {
        ".".join(path): typ
        for path, typ, has_subtree, _ in chain.signals_schema.get_flat_tree(
            include_hidden=False, include_sys=False, include_sentinels=False
        )
        if not has_subtree
    }
    columns_info = _classify_columns(flat_schema, chain.schema)

    try:
        total_rows = chain.count()
    except Exception as e:  # noqa: BLE001
        warnings_list.append(f"count: {e}")
        total_rows = 0

    if total_rows == 0:
        return {
            "overview": f"0 items {SEP} {len(schema)} cols",
            "total_rows": 0,
            "sampled": False,
            "columns": {},
            "warnings": warnings_list,
        }

    sampled = False
    sample_size = total_rows
    try:
        if total_rows > SAMPLE_THRESHOLD:
            working = chain.sample(SAMPLE_SIZE).persist()
            sampled = True
            sample_size = SAMPLE_SIZE
        else:
            working = chain.persist()
    except Exception as e:  # noqa: BLE001
        warnings_list.append(f"persist: {e}")
        overview = f"{_format_count(total_rows)} items"
        overview += f"{SEP}{len(schema)} cols"
        return {
            "overview": overview,
            "total_rows": total_rows,
            "sampled": False,
            "columns": {},
            "warnings": warnings_list,
        }

    if sampled:
        file_size_cols = {
            k: v for k, v in columns_info.items() if v["category"] == "file_size"
        }
        other_cols = {
            k: v for k, v in columns_info.items() if v["category"] != "file_size"
        }
        agg_data = _compute_aggregates(working, other_cols, warnings_list)
        if file_size_cols:
            agg_data.update(_compute_aggregates(chain, file_size_cols, warnings_list))
    else:
        agg_data = _compute_aggregates(working, columns_info, warnings_list)

    all_fetch_cols = _columns_needing_fetch(columns_info, agg_data)
    all_values = _fetch_column_values(working, all_fetch_cols) if all_fetch_cols else {}

    col_results = _build_column_results(
        columns_info,
        agg_data,
        all_values,
        warnings_list,
    )

    overview = _build_overview(
        total_rows,
        columns_info,
        col_results,
        schema,
    )

    result: SummarySnapshot = {
        "overview": overview,
        "total_rows": total_rows,
        "sampled": sampled,
        "columns": col_results,
        "warnings": warnings_list,
    }
    if sampled:
        result["sample_size"] = sample_size

    return result


def _build_column_results(
    columns_info, agg_data, all_values, warnings_list
) -> dict[str, "ColumnSummary"]:
    col_results: dict[str, ColumnSummary] = {}

    for col_path, info in columns_info.items():
        cat = info["category"]
        values = all_values.get(col_path, [])

        try:
            res = _summarize_column(cat, col_path, agg_data, values)
        except Exception as e:  # noqa: BLE001
            warnings_list.append(f"stats for {col_path}: {e}")
            res = {"line": "", "stats": {}}

        sub_cat = res.pop("sub_category", None)
        col_results[col_path] = {
            "category": sub_cat or cat,
            "line": res["line"],
            "stats": res.get("stats", {}),
        }

    return col_results


def _columns_needing_fetch(columns_info, agg_data):
    """Return columns that still require Python row values beyond SQL aggregates."""
    fetch_cols = []
    for col_path, info in columns_info.items():
        cat = info["category"]
        col_agg = agg_data.get(col_path)
        if cat in ("numeric", "file_size", "list"):
            fetch_cols.append(col_path)
        elif cat == "bool":
            if col_agg is None:
                fetch_cols.append(col_path)
        elif cat == "string":
            non_null = _agg_non_null(col_agg)
            if non_null is None or _is_low_card_string(
                non_null, col_agg.get("unique_count", 0)
            ):
                fetch_cols.append(col_path)
    return fetch_cols


_SUMMARIZERS = {
    "numeric": _summarize_numeric,
    "file_size": _summarize_file_size,
    "string": _summarize_string,
    "bool": _summarize_bool,
    "datetime": lambda cp, agg, _vals: _summarize_datetime(cp, agg),
    "list": _summarize_list,
}


def _summarize_column(cat, col_path, agg_data, values):
    """Dispatch to the right summarizer by category."""
    fn = _SUMMARIZERS.get(cat)
    if fn:
        return fn(col_path, agg_data, values)
    return {"line": "", "stats": {}}


def dataset_summary(name_version: str) -> "SummarySnapshot":
    """Open dataset by name@version, compute summary.

    Args:
        name_version: Dataset name with optional @version,
            e.g. 'my_ds@1.0.3'.
    """
    dc = dc_import()
    chain = dc.read_dataset(name_version)
    return dataset_summary_from_chain(chain)


def main():
    parser = argparse.ArgumentParser(
        description="Compute statistical summary for a dataset."
    )
    parser.add_argument(
        "name",
        help="Dataset name with optional @version (e.g. my_dataset@1.0.3)",
    )
    parser.add_argument(
        "--output",
        help="Output JSON file path (default: stdout)",
    )
    args = parser.parse_args()

    result = dataset_summary(args.name)

    if args.output:
        write_json(args.output, result)
    else:
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
