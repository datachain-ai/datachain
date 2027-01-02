"""Showcase reshaping, backfilling, stratified sampling, and safe joins/unions.

Demonstrates:
- `flat_map()` with parent-column preservation and row indexing
- `unnest()` expanding list columns directly in SQL
- `group_runs()` grouping consecutive state runs with `time` and `max_gap`
- `fillna()` filling NULL values in SQL
- `fill_map(where=...)` selectively backfilling only rows matching a condition
- Stratified `sample(strata=..., seed=...)`
- `merge(..., validate="1:1")` enforcing join cardinality
- `union(..., widen=True)` aligning schemas across heterogeneous chains
"""

from collections.abc import Iterator

from pydantic import BaseModel

import datachain as dc


class MetaV1(BaseModel):
    source: str


class MetaV2(BaseModel):
    source: str
    reviewer: str | None = None


def split_tokens(text: str) -> Iterator[str]:
    yield from text.lower().split()


def score_text(text: str) -> float:
    return round(min(1.0, len(text) / 20.0), 2)


def main() -> None:
    with dc.Session("reshapebackfill", in_memory=True):
        # 1. flat_map(): 1:N expansion while keeping parent columns + item index
        print("=== flat_map() ===")
        docs = dc.read_values(
            doc_id=["d1", "d2"],
            text=["Fast local queries", "Typed AI datasets"],
        )
        tokens = docs.flat_map(token=split_tokens, index="token_idx")
        tokens.select("doc_id", "token_idx", "token").show()

        # 2. unnest(): expand an existing list column in SQL
        print("\n=== unnest() ===")
        tagged = dc.read_values(
            doc_id=["d1", "d2"],
            tags=[["vision", "robotics"], ["nlp"]],
        )
        tagged.unnest("tags", output="tag", index="tag_idx").show()

        # 3. group_runs(): collapse consecutive matching events into runs with
        # derived sibling expressions (and filter runs with .filter(), not having=).
        # Note the 4s gap between ts=1.0 and ts=5.0 (both moving=True), which
        # exceeds max_gap=2.0 and splits them into separate runs.
        print("\n=== group_runs() ===")
        telemetry = dc.read_values(
            robot=["r1", "r1", "r1", "r1", "r1"],
            ts=[0.0, 1.0, 5.0, 6.0, 7.0],
            moving=[True, True, True, True, False],
            speed=[1.2, 1.5, 0.9, 1.1, 0.0],
        )
        runs = telemetry.group_runs(
            "moving",
            time="ts",
            partition_by="robot",
            max_gap=2.0,
            peak_speed=dc.func.max("speed"),
            avg_speed=dc.func.avg("speed"),
            speed_gap=dc.C("peak_speed") - dc.C("avg_speed"),
        ).filter(dc.C("count") >= 2)
        runs.order_by("start").show()

        # 4. fillna() and fill_map(where=...): default NULLs and selective backfill
        print("\n=== fillna() and fill_map(where=...) ===")
        partially_scored = dc.read_values(
            doc_id=["d1", "d2", "d3", "d4"],
            text=["short", "medium text here", "another sample", "cached"],
            tag=["a", None, "b", None],
            score=[0.95, None, None, 0.80],
            output={
                "doc_id": str,
                "text": str,
                "tag": str | None,
                "score": float | None,
            },
        )
        backfilled = partially_scored.fillna(tag="untagged").fill_map(
            where=dc.C("score").is_(None),
            score=score_text,
        )
        backfilled.order_by("doc_id").show()

        # 5. Stratified sample(strata=..., seed=...)
        print("\n=== Stratified sample(strata=..., seed=...) ===")
        pool = dc.read_values(
            item_id=list(range(12)),
            category=["cat"] * 6 + ["dog"] * 6,
        )
        sampled = pool.sample(2, strata="category", seed=42)
        sampled.order_by("category", "item_id").show()

        # 6. merge(..., validate="1:1") and union(..., widen=True)
        print('\n=== merge(..., validate="1:1") ===')
        left = dc.read_values(doc_id=["d1", "d2"], split=["train", "val"])
        right = dc.read_values(doc_id=["d1", "d2"], reviewer=["alice", "bob"])
        joined = left.merge(right, on="doc_id", validate="1:1")
        joined.select("doc_id", "split", "reviewer").order_by("doc_id").show()

        print("\n=== union(..., widen=True) ===")
        batch_a = dc.read_values(
            doc_id=["d1", "d2"],
            score=[0.9, 0.8],
            meta=[MetaV1(source="web"), MetaV1(source="web")],
        )
        batch_b = dc.read_values(
            doc_id=["d3"],
            score=[None],
            meta=[MetaV2(source="audit", reviewer="carol")],
            output={"doc_id": str, "score": float | None, "meta": MetaV2},
        )
        combined = batch_a.union(batch_b, widen=True)
        combined.order_by("doc_id").show()


if __name__ == "__main__":
    main()
