"""Demonstrate vectorized SQL functions in DataChain.

All expressions below compile directly to SQL — no Python UDF overhead or object
downloads required. Covers:
- String, path, array, and comparison (`greatest` / `least`) helpers
- JSON field extraction (`dc.func.json_extract`)
- Window functions (`window()` with scalar `Func` keys, `row_number`, rolling `avg`)
- Conditional aggregates (`where=`), sibling derived columns, `safe_divide`,
  `ifnone`, `ifelse`, and `having=`
"""

import datachain as dc

if __name__ == "__main__":
    with dc.Session("sqlfunctions", in_memory=True):
        chain = dc.read_values(
            filepath=[
                "dogs-and-cats/train/cat.001.jpg",
                "dogs-and-cats/train/cat.002.jpg",
                "dogs-and-cats/train/cat.010.jpg",
                "dogs-and-cats/val/dog.001.jpg",
                "dogs-and-cats/val/dog.005.jpg",
                "dogs-and-cats/val/dog.020.jpg",
            ],
            split=["train", "train", "train", "val", "val", "val"],
            step=[1, 2, 3, 1, 2, 3],
            score=[0.72, 0.85, 0.91, 0.64, 0.78, 0.88],
            meta_json=[
                '{"camera": "front", "width": 640, "blur": 0.12}',
                '{"camera": "front", "width": 1280, "blur": 0.05}',
                '{"camera": "rear", "width": 1280, "blur": 0.08}',
                '{"camera": "front", "width": 640, "blur": 0.21}',
                '{"camera": "rear", "width": 1280, "blur": 0.09}',
                '{"camera": "rear", "width": 1920, "blur": 0.03}',
            ],
        )

        # 1. String, path, array, and greatest/least functions
        print("=== String, path, array, and greatest/least ===")
        parts = dc.func.string.split(dc.func.path.name(dc.C("filepath")), ".")
        enriched = chain.mutate(
            name_len=dc.func.string.length(dc.func.path.name(dc.C("filepath"))),
            stem=dc.func.path.file_stem(dc.C("filepath")),
            ext=dc.func.path.file_ext(dc.C("filepath")),
            is_dog=dc.func.array.contains(parts, "dog"),
            is_cat=dc.func.array.contains(parts, "cat"),
            depth=dc.func.array.length(dc.func.string.split("filepath", "/")),
            zero_parts=dc.func.array.length(
                dc.func.string.split(dc.func.path.name("filepath"), "0")
            ),
        ).mutate(
            max_metric=dc.func.greatest(dc.C("depth"), dc.C("zero_parts")),
            min_metric=dc.func.least(dc.C("depth"), dc.C("zero_parts")),
        )
        enriched.select(
            "stem", "ext", "is_dog", "is_cat", "depth", "max_metric", "min_metric"
        ).show()

        # 2. JSON extraction in SQL (typed scalar extraction from JSON text)
        print("\n=== JSON extraction (dc.func.json_extract) ===")
        with_meta = chain.mutate(
            camera=dc.func.json_extract("meta_json", "$.camera"),
            width=dc.func.json_extract("meta_json", "$.width", result_type=int),
            blur=dc.func.json_extract("meta_json", "$.blur", result_type=float),
        )
        with_meta.select("filepath", "camera", "width", "blur").show()

        # 3. Window functions (with scalar Func keys) and expression-valued ifelse()
        print("\n=== Window functions (Func keys) & ifelse() ===")
        order_win = dc.func.window(partition_by="split", order_by="step")
        rolling_win = dc.func.window(
            partition_by="split", order_by="step", rows=(-1, 0)
        )
        cam_win = dc.func.window(
            partition_by=dc.func.json_extract("meta_json", "$.camera"),
            order_by=dc.func.string.length("filepath"),
        )
        (
            chain.mutate(
                rank_in_split=dc.func.row_number().over(order_win),
                cam_rank=dc.func.row_number().over(cam_win),
                prev_score=dc.func.lag("score", 1).over(order_win),
                next_score=dc.func.lead("score", 1).over(order_win),
                rolling_avg=dc.func.avg("score").over(rolling_win),
                adjusted_score=dc.func.ifelse(
                    dc.C("score") >= 0.8, dc.C("score") * 1.05, dc.C("score")
                ),
            )
            .select(
                "split",
                "step",
                "score",
                "rank_in_split",
                "cam_rank",
                "rolling_avg",
                "adjusted_score",
            )
            .order_by("split", "step")
            .show()
        )

        # 4. Conditional aggregates (`where=`), derived columns, and `having=`
        print("\n=== Conditional aggregates, derived columns, and having= ===")
        (
            with_meta.group_by(
                n=dc.func.count(),
                passed=dc.func.count(where=dc.C("score") >= 0.8),
                pass_rate=dc.func.safe_divide("passed", "n"),
                passing_avg=dc.func.avg("score", where=dc.C("score") >= 0.8),
                display_avg=dc.func.ifnone("passing_avg", 0.0),
                cameras=dc.func.count_distinct("camera"),
                best_file=dc.func.arg_max("filepath", "score"),
                score_stddev=dc.func.stddev("score"),
                partition_by="split",
                having=dc.C("n") >= 2,
            )
            .order_by("split")
            .show()
        )
