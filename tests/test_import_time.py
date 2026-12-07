import os
import subprocess
import sys

import pytest

from tests.utils import skip_if_not_sqlite

TOP_SLOWEST = 15

lazy_modules = [
    "adlfs",
    "boto3",
    "botocore",
    "datachain.catalog",
    "datachain.lib",
    "datachain.query",
    "fsspec",
    "gcsfs",
    "google",
    "importlib.metadata",
    "numpy",
    "pyarrow",
    "pydantic",
    "requests",
    "s3fs",
    "sqlalchemy",
    "torch",
]

query_lazy_modules = ["pyarrow"]


def _import_datachain():
    proc = subprocess.run(
        [sys.executable, "-X", "importtime", "-c", "import datachain"],
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    imports = []
    for line in proc.stderr.splitlines():
        if not line.startswith("import time:"):
            continue
        _, cumulative_us, package = line[len("import time:") :].split("|")
        if cumulative_us.strip().isdigit():
            indent = len(package) - len(package.lstrip())
            imports.append((int(cumulative_us) // 1000, package.strip(), indent))
    return imports


def _import_chain(imports, index):
    chain = [imports[index][1]]
    depth = imports[index][2]
    for _, name, indent in imports[index + 1 :]:
        if indent < depth:
            chain.append(name)
            depth = indent
    return " <- ".join(chain)


def _is_lazy(name, module):
    return name == module or name.startswith(f"{module}.")


# disable coverage for this test to minimize import time overhead
@pytest.mark.no_cover
def test_lazy_modules_not_imported():
    """
    Outside of the test, you can profile the import time with:
        python -Ximporttime -c 'import datachain'

    To visualize the import profile, consider using `tuna`: https://github.com/nschloe/tuna.
    """
    imports = _import_datachain()

    offenders = [
        f"  {name} ({_import_chain(imports, i)})"
        for i, (_, name, _) in enumerate(imports)
        if any(_is_lazy(name, module) for module in lazy_modules)
    ]
    slowest = "\n".join(
        f"  {ms}ms {name}"
        for ms, name, _ in sorted(imports, reverse=True)[:TOP_SLOWEST]
    )
    assert not offenders, (
        "Modules that must stay lazy were imported by `import datachain`:\n"
        + "\n".join(offenders)
        + f"\n\nSlowest imports (cumulative):\n{slowest}"
    )


def _run_datachain(code, root_dir):
    env = {
        **os.environ,
        "DATACHAIN_ROOT_DIR": str(root_dir),
        "DATACHAIN_NO_ANALYTICS": "1",
    }
    subprocess.run([sys.executable, "-c", code], env=env, check=True)  # noqa: S603


@skip_if_not_sqlite
@pytest.mark.no_cover
def test_lazy_modules_not_imported_by_dataset_query(tmp_path):
    _run_datachain(
        'import datachain as dc; dc.read_values(size=list(range(10))).save("numbers")',
        tmp_path,
    )
    _run_datachain(
        "import sys, datachain as dc\n"
        'rows = dc.read_dataset("numbers").filter(dc.C("size") > 5).to_list()\n'
        "assert len(rows) == 4\n"
        f"loaded = sorted(set({query_lazy_modules}) & set(sys.modules))\n"
        "assert not loaded, loaded",
        tmp_path,
    )


@skip_if_not_sqlite
@pytest.mark.no_cover
def test_gen_yields_arrow_batch_with_pyarrow_imported_inside(tmp_path):
    _run_datachain(
        "import sys, datachain as dc\n"
        "def gen(x: int):\n"
        '    assert "pyarrow" not in sys.modules\n'
        "    import pyarrow as pa\n"
        '    yield pa.record_batch([[x * 2, x * 3]], names=["out"])\n'
        "rows = dc.read_values(x=[1]).gen(out=gen, output=int).to_list()\n"
        "assert sorted(rows) == [(2,), (3,)], rows",
        tmp_path,
    )
