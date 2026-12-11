import json
import os
import signal
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import datachain as dc

root = Path(sys.argv[1])
kind = sys.argv[2]
parallel = int(sys.argv[3])
flush_interval = float(sys.argv[4])
kill = len(sys.argv) > 5
worker_calls = [0]  # per process; itertools.count can't be pickled on 3.14


def on_call(num: int) -> None:
    if kill:
        worker_calls[0] += 1
        call = worker_calls[0]
        if call == 3:
            # The next write flushes this worker's earlier inputs.
            time.sleep(flush_interval)
        elif call == 4:
            os.killpg(0, signal.SIGKILL)
        return
    with (root / f"calls-{os.getpid()}").open("a") as stream:
        stream.write(f"{num}\n")


def mapper(num: int) -> int:
    on_call(num)
    return num * 10


def generator(num: int) -> Iterator[int]:
    yield num * 10
    on_call(num)
    yield num * 10 + 1


source = dc.read_dataset("nums").order_by("num")
source = source.settings(parallel=parallel or None)
chain = source.map(value=mapper) if kind == "map" else source.gen(value=generator)
result = chain.save("result")
(root / "result.json").write_text(json.dumps(sorted(result.to_values("value"))))
