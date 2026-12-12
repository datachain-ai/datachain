from datetime import MAXYEAR, MINYEAR, UTC, datetime

from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.functions import GenericFunction

from datachain.sql.types import Float
from datachain.sql.utils import compiler_not_implemented


def normalize_datetime_utc(value: datetime) -> datetime:
    """Normalize an aware ``datetime`` to naive UTC, leaving naive values unchanged."""
    if value.tzinfo is None:
        return value
    try:
        return value.astimezone(UTC).replace(tzinfo=None)
    except (OverflowError, ValueError, OSError):
        if value.year == MAXYEAR:
            return datetime.max.replace(tzinfo=UTC).replace(tzinfo=None)
        if value.year == MINYEAR:
            return datetime.min.replace(tzinfo=UTC).replace(tzinfo=None)
        raise


class timestamp_diff(GenericFunction):  # noqa: N801
    """Returns ``(end - start)`` in seconds as a floating-point number."""

    type = Float()
    package = "datetime"
    name = "timestamp_diff"
    inherit_cache = True


compiler_not_implemented(timestamp_diff)


@compiles(timestamp_diff, "clickhouse")
def compile_timestamp_diff_clickhouse(element, compiler, **kwargs):
    end, start = element.clauses.clauses
    kw = {**kwargs, "within_columns_clause": False}
    end_sql = compiler.process(end, **kw)
    start_sql = compiler.process(start, **kw)
    return f"(dateDiff('microsecond', {start_sql}, {end_sql}) / 1000000.0)"
