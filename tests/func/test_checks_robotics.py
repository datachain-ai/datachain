import pyarrow as pa
import pyarrow.parquet as pq

import datachain as dc
from datachain.checks.robotics_checks import RoboticsCheck
from datachain.lib.lerobot import LeRobotFrames


def test_persist_episode_evidence(tmp_path, test_session):
    path = tmp_path / "frames.parquet"
    pq.write_table(
        pa.table(
            {
                "timestamp": [0.0, 1.0, 2.0, 3.0],
                "observation.state": [[0.0, 1.5, -2.0, 3.1]] * 4,
            }
        ),
        path,
    )
    frames = LeRobotFrames(file=dc.File.at(path, session=test_session), start=0, end=4)
    chain = dc.read_values(frames=[frames], episode=["trial"], session=test_session)
    spec = dc.checks.robotics(
        videos_col=None,
        uid_col="episode",
        source_col="episode",
        checks=["idle_head", "action_chunk_boundary", "black_camera"],
    )
    chain.map(qa=spec).save("robotics_qa_test")
    ((qa,),) = dc.read_dataset("robotics_qa_test", session=test_session).to_list("qa")
    assert isinstance(qa, RoboticsCheck)
    assert isinstance(qa, dc.checks.Check)
    assert qa.status == "fail"
    assert qa.rules == ["idle_head"]
    assert [s.split(":")[0] for s in qa.abstained] == [
        "action_chunk_boundary",
        "black_camera",
    ]
    assert qa.error == "abstained: " + "; ".join(qa.abstained)
    (window,) = qa.windows
    assert isinstance(window, dc.TimeWindow)
    assert (window.uid, window.source, window.clock, window.severity) == (
        "trial",
        "trial",
        "episode",
        "fail",
    )
    assert (window.start_s, window.end_s, window.streams) == (
        0,
        3,
        ["observation.state"],
    )
    assert window.measurements == {"idle_s": 3, "max_delta": 0}
    html = dc.contact_sheet_html(qa.windows)
    assert "idle_head" in html and "max_delta" in html
