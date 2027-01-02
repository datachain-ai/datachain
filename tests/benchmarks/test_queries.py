import itertools
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from pydantic import create_model

import datachain as dc
from datachain import C, File
from datachain.func import array, path, string

NUM_FILES = 1000
NUM_IMAGES = 100
NUM_JSON_OBJECTS = 2000
NUM_ROWS = 10_000

pytestmark = pytest.mark.usefixtures("ignore_checkpoints")


@pytest.fixture
def files_uri(tmp_path, test_session):
    root = tmp_path / "files"
    root.mkdir()
    for i in range(NUM_FILES):
        kind = "dog" if i % 2 else "cat"
        ext = "jpg" if i % 4 else "txt"
        (root / f"{kind}.{i}.{ext}").write_text(str(i))

    uri = root.as_uri()
    dc.read_storage(uri, session=test_session).exec()
    return uri


@pytest.fixture
def images_uri(tmp_path, test_session):
    root = tmp_path / "images"
    root.mkdir()
    for i in range(NUM_IMAGES):
        Image.new("RGB", (16 + i % 8, 16), color=(i, i, i)).save(root / f"{i}.jpg")

    uri = root.as_uri()
    dc.read_storage(uri, session=test_session).exec()
    return uri


@pytest.fixture
def json_uri(tmp_path):
    images = [
        {
            "id": i,
            "file_name": f"{i:012}.jpg",
            "height": 480,
            "width": 640,
            "coco_url": f"http://images.cocodataset.org/val2017/{i:012}.jpg",
        }
        for i in range(NUM_JSON_OBJECTS)
    ]
    json_path = tmp_path / "captions.json"
    json_path.write_text(json.dumps({"images": images}))
    return json_path.as_uri()


def test_storage_listing(benchmark, files_uri, test_session):
    def run():
        return dc.read_storage(files_uri, update=True, session=test_session).count()

    assert benchmark(run) == NUM_FILES


def test_metadata_filter_to_pandas(benchmark, files_uri, test_session):
    def run():
        return (
            dc.read_storage(files_uri, session=test_session)
            .filter(C("file.path").glob("*.jpg"))
            .limit(500)
            .to_pandas()
        )

    assert len(benchmark(run)) == 500


@pytest.fixture
def parquet_uri(tmp_path):
    rows = range(NUM_ROWS)
    table = pa.table(
        {
            "id": pa.array(rows),
            "score": pa.array([i / 3 for i in rows]),
            "name": pa.array([f"n{i}" for i in rows]),
            "tag": pa.array([("a", "b")[i % 2] for i in rows]).dictionary_encode(),
            "emb": pa.array([[float(i), -float(i)] for i in rows]),
        }
    )
    path = tmp_path / "rows.parquet"
    pq.write_table(table, path)
    return path.as_uri()


@pytest.fixture
def csv_uri(tmp_path):
    path = tmp_path / "rows.csv"
    lines = "".join(f"{i},{i / 3},n{i},\n" for i in range(NUM_ROWS))
    path.write_text(f"id,score,name,empty\n{lines}")
    return path.as_uri()


def test_read_parquet(benchmark, parquet_uri, test_session):
    def run():
        return dc.read_parquet(parquet_uri, session=test_session).count()

    assert benchmark(run) == NUM_ROWS


def test_read_parquet_select(benchmark, parquet_uri, test_session):
    def run():
        return (
            dc.read_parquet(parquet_uri, session=test_session)
            .select("id", "score")
            .to_list("id", "score")
        )

    assert len(benchmark(run)) == NUM_ROWS


def test_read_parquet_filter(benchmark, parquet_uri, test_session):
    def run():
        return (
            dc.read_parquet(parquet_uri, session=test_session)
            .filter(C("id") < 100)
            .to_list("id", "score")
        )

    assert len(benchmark(run)) == 100


def test_read_csv(benchmark, csv_uri, test_session):
    def run():
        return dc.read_csv(csv_uri, session=test_session).count()

    assert benchmark(run) == NUM_ROWS


def test_read_json(benchmark, json_uri, test_session):
    def run():
        return dc.read_json(json_uri, jmespath="images", session=test_session).count()

    assert benchmark(run) == NUM_JSON_OBJECTS


def test_sql_mutate(benchmark, files_uri, test_session):
    def run():
        parts = string.split(path.name(C("file.path")), ".")
        return (
            dc.read_storage(files_uri, session=test_session)
            .mutate(
                stem=path.file_stem(C("file.path")),
                ext=path.file_ext(C("file.path")),
                is_dog=array.contains(parts, "dog"),
            )
            .select("file.path", "stem", "ext", "is_dog")
            .to_list("stem", "ext", "is_dog")
        )

    assert len(benchmark(run)) == NUM_FILES


def test_map_save_read(benchmark, files_uri, test_session):
    def run():
        (
            dc.read_storage(files_uri, session=test_session)
            .filter(C("file.path").glob("*.jpg"))
            .map(path_len=len, params=["file.path"], output=int)
            .save("bench_map_save")
        )
        return dc.read_dataset("bench_map_save", session=test_session).count()

    assert benchmark(run) == NUM_FILES * 3 // 4


def test_image_udf(benchmark, images_uri, test_session):
    def pixel_count(file: File) -> int:
        with file.open() as fd, Image.open(fd) as img:
            width, height = img.size
            return width * height

    def run():
        return (
            dc.read_storage(images_uri, session=test_session)
            .map(pixels=pixel_count)
            .sum("pixels")
        )

    assert benchmark(run) > 0


def test_delta_cold(benchmark, files_uri, test_session):
    names = (f"bench_delta_cold_{i}" for i in itertools.count())

    def run():
        return (
            dc.read_storage(
                files_uri, delta=True, delta_on="file.path", session=test_session
            )
            .map(name_len=len, params=["file.path"], output=int)
            .save(next(names))
            .count()
        )

    assert benchmark(run) == NUM_FILES


def test_delta_warm(benchmark, files_uri, test_session):
    def run():
        return (
            dc.read_storage(
                files_uri, delta=True, delta_on="file.path", session=test_session
            )
            .map(name_len=len, params=["file.path"], output=int)
            .save("bench_delta_warm")
            .count()
        )

    run()
    assert benchmark(run) == NUM_FILES


@pytest.mark.parametrize("reuse", [False, True])
def test_delta_reused_source_materializations(benchmark, test_session, reuse):
    def build(delta):
        source = dc.read_dataset(
            "bench_reused_source",
            delta=delta,
            delta_on="id",
            delta_unsafe=True,
            session=test_session,
        )
        chain = source.subtract(source.filter(C.blocked == 1), on="id")
        return (
            chain.filter(C.id < 500).union(chain.filter(C.id >= 500))
            if reuse
            else chain
        )

    def temporary_datasets():
        return len(
            list(
                test_session.catalog.metastore.list_datasets_by_prefix(
                    test_session.get_temp_prefix()
                )
            )
        )

    before = 0

    def setup():
        nonlocal before
        dc.read_values(
            id=list(range(NUM_FILES)), blocked=[0] * NUM_FILES, session=test_session
        ).save("bench_reused_source")
        build(False).save("bench_reused_result")
        dc.read_values(
            id=list(range(NUM_FILES + 10)),
            blocked=[0] * (NUM_FILES + 10),
            session=test_session,
        ).save("bench_reused_source")
        before = temporary_datasets()

    result = benchmark.pedantic(
        lambda: build(True).save("bench_reused_result"), setup=setup
    )
    assert result.count() == NUM_FILES + 10
    # One materialized source diff and one materialized replay, regardless of
    # how many filtered branches refer to that source.
    assert temporary_datasets() - before == 2


@pytest.mark.parametrize("retry", [False, True, "error"])
def test_delta_changed(benchmark, test_session, retry):
    processed = []

    def generate(id, value):
        processed.append(id)
        if retry is True and id == 2:
            return
        yield id, value * 2, "retry" if retry == "error" and id == 2 else ""

    def build(delta):
        return dc.read_dataset(
            "bench_delta_source",
            delta=delta,
            delta_on="id",
            delta_retry=retry,
            session=test_session,
        ).gen(generate, output={"id": int, "score": int, "error": str})

    def setup():
        dc.read_values(
            id=list(range(NUM_FILES)),
            value=list(range(NUM_FILES)),
            session=test_session,
        ).save("bench_delta_source")
        build(False).save("bench_delta_changed")
        dc.read_values(
            id=list(range(1, NUM_FILES + 10)),
            value=[-1, *range(2, NUM_FILES + 10)],
            session=test_session,
        ).save("bench_delta_source")
        processed.clear()

    result = benchmark.pedantic(
        lambda: build(True).save("bench_delta_changed"),
        setup=setup,
    )
    expected_ids = [1, *range(NUM_FILES, NUM_FILES + 10)] + ([2] if retry else [])
    assert sorted(processed) == sorted(expected_ids)
    assert sorted(result.to_list("id", "score", "error")) == [
        (id, -2 if id == 1 else id * 2, "retry" if retry == "error" and id == 2 else "")
        for id in range(1, NUM_FILES + 10)
        if not (retry is True and id == 2)
    ]


def test_agg_partitioned(benchmark, test_session):
    dc.read_values(
        key=[i % 100 for i in range(NUM_ROWS)],
        val=list(range(NUM_ROWS)),
        session=test_session,
    ).save("bench_agg_source")

    def run():
        return (
            dc.read_dataset("bench_agg_source", session=test_session)
            .agg(total=lambda val: [sum(val)], partition_by="key", output=int)
            .count()
        )

    assert benchmark(run) == 100


def test_map_unused_wide_column(benchmark, test_session):
    wide_row = [float(i) for i in range(64)]
    dc.read_values(
        num=list(range(NUM_JSON_OBJECTS)),
        wide=[wide_row for _ in range(NUM_JSON_OBJECTS)],
        session=test_session,
    ).save("bench_wide_source")

    def run():
        return (
            dc.read_dataset("bench_wide_source", session=test_session)
            .map(doubled=lambda num: num * 2, output=int)
            .count()
        )

    assert benchmark(run) == NUM_JSON_OBJECTS


def test_diff_on_one_field_of_a_wide_model(benchmark, test_session):
    fields = {f"f{i}": (str, "x" * 20) for i in range(60)}
    wide_cls = create_model("Wide", __base__=dc.DataModel, id=(int, ...), **fields)

    def save(name, ids):
        rows = [wide_cls(id=i) for i in ids]
        return dc.read_values(w=rows, session=test_session).save(name)

    old = save("bench_wide_old", range(NUM_FILES))
    new = save("bench_wide_new", range(10, NUM_FILES + 10))

    def run():
        return new.diff(old, on="w.id", modified=False).count()

    assert benchmark(run) == 20


def test_flat_multi_operand_mutate_schema_plan(benchmark, test_session):
    chain = dc.read_values(x=[1, 2], session=test_session)
    expr = C("x")
    for _ in range(4095):
        expr = expr + C("x")

    def run():
        return chain.mutate(total=expr).schema["total"]

    assert benchmark(run) is int
