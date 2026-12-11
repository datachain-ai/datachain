import json
import signal
import sys
from pathlib import Path

import pytest
import sqlalchemy as sa

import datachain as dc
from datachain.checkpoint import Checkpoint
from datachain.data_storage.schema import parts_table_name
from tests.utils import (
    e2e_subprocess_env,
    run_test_subprocess,
    wait_for_test_subprocess,
)

WORKER = Path(__file__).parents[2] / "scripts" / "checkpoint_kill_worker.py"
NUMS = list(range(10))
EXPECTED = {
    "map": [num * 10 for num in NUMS],
    "gen": [num * 10 + offset for num in NUMS for offset in (0, 1)],
}


def committed_inputs(catalog, job_id, kind):
    warehouse = catalog.warehouse
    (checkpoint,) = (
        c for c in catalog.metastore.list_checkpoints([job_id]) if c.partial
    )
    if kind == "gen":
        parts = warehouse.get_table(parts_table_name(checkpoint.table_name))
        ids = sa.select(parts.c.part_key)
    else:
        output = warehouse.get_table(checkpoint.table_name)
        ids = sa.select(output.c.sys__id)

    (input_name,) = warehouse.db.list_tables(Checkpoint.input_table_pattern(job_id))
    inputs = warehouse.get_table(input_name)
    query = sa.select(inputs.c.num).where(inputs.c.sys__id.in_(ids))
    return {num for (num,) in warehouse.db.execute(query)}


@pytest.mark.skipif(
    sys.platform == "win32", reason="Requires SIGKILL and process groups"
)
@pytest.mark.parametrize("parallel", [0, 2])
@pytest.mark.parametrize("kind", ["map", "gen"])
def test_checkpoint_resume_after_sigkill(
    tmp_path, test_session_tmpfile, parallel, kind
):
    catalog = test_session_tmpfile.catalog
    dc.read_values(num=NUMS, session=test_session_tmpfile).save("nums")
    env = e2e_subprocess_env(catalog)
    metastore = catalog.metastore
    first_job = metastore.create_job("checkpoint-kill", "")
    env["DATACHAIN_JOB_ID"] = first_job
    interval = str(catalog.warehouse.INSERT_FLUSH_INTERVAL)
    cmd = [sys.executable, str(WORKER), str(tmp_path), kind, str(parallel), interval]

    killed = run_test_subprocess([*cmd, "kill"], env)
    rc, _, stderr = wait_for_test_subprocess(killed, int(float(interval)) + 60)
    assert rc == -signal.SIGKILL, stderr

    committed = committed_inputs(catalog, first_job, kind)
    assert 2 <= len(committed) < len(NUMS)
    env["DATACHAIN_JOB_ID"] = metastore.create_job(
        "checkpoint-kill", "", rerun_from_job_id=first_job, run_group_id=first_job
    )
    rc, _, stderr = wait_for_test_subprocess(run_test_subprocess(cmd, env), 60)
    assert rc == 0, stderr

    recomputed = [
        int(num)
        for path in tmp_path.glob("calls-*")
        for num in path.read_text().split()
    ]
    assert sorted(recomputed) == sorted(set(NUMS) - committed)
    assert json.loads((tmp_path / "result.json").read_text()) == EXPECTED[kind]
