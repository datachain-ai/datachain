import gzip
import sys

import pytest

import datachain as dc
from datachain import C, FileError, RldsEpisode
from tests.rlds_utils import (
    encode_bytes_feature,
    encode_example,
    encode_float_feature,
    encode_int64_feature,
    encode_sequence_example,
    write_tfrecords,
)


def _make_example_episode(
    num_steps: int,
    *,
    instruction: str,
    terminal: bool = True,
    episode_id: int = 0,
    action_dim: int = 3,
) -> bytes:
    is_first = [1 if i == 0 else 0 for i in range(num_steps)]
    is_last = [1 if i == num_steps - 1 else 0 for i in range(num_steps)]
    is_terminal = [
        1 if (terminal and i == num_steps - 1) else 0 for i in range(num_steps)
    ]
    rewards = [
        1.0 if (terminal and i == num_steps - 1) else 0.0 for i in range(num_steps)
    ]
    discounts = [
        0.0 if (terminal and i == num_steps - 1) else 1.0 for i in range(num_steps)
    ]
    actions = [float(i * 10 + d) for i in range(num_steps) for d in range(action_dim)]
    states = [float(i) + 0.5 for i in range(num_steps) for _ in range(2)]
    images = [f"jpeg-{episode_id}-{i}".encode() for i in range(num_steps)]
    langs = [instruction.encode("utf-8") for _ in range(num_steps)]

    return encode_example(
        {
            "episode_metadata/episode_id": encode_int64_feature([episode_id]),
            "episode_metadata/file_path": encode_bytes_feature(
                [f"/droid/ep_{episode_id}.h5".encode()]
            ),
            "steps/is_first": encode_int64_feature(is_first),
            "steps/is_last": encode_int64_feature(is_last),
            "steps/is_terminal": encode_int64_feature(is_terminal),
            "steps/reward": encode_float_feature(rewards),
            "steps/discount": encode_float_feature(discounts),
            "steps/action": encode_float_feature(actions),
            "steps/observation/state": encode_float_feature(states),
            "steps/observation/image": encode_bytes_feature(images),
            "steps/language_instruction": encode_bytes_feature(langs),
        }
    )


def _make_sequence_example_episode(
    num_steps: int,
    *,
    instruction: str,
    terminal: bool = True,
    episode_id: int = 0,
) -> bytes:
    return encode_sequence_example(
        context={
            "episode_metadata/episode_id": encode_int64_feature([episode_id]),
            "episode_metadata/language_instruction": encode_bytes_feature(
                [instruction.encode("utf-8")]
            ),
        },
        feature_lists={
            "is_first": [
                encode_int64_feature([1 if i == 0 else 0]) for i in range(num_steps)
            ],
            "is_last": [
                encode_int64_feature([1 if i == num_steps - 1 else 0])
                for i in range(num_steps)
            ],
            "is_terminal": [
                encode_int64_feature([1 if (terminal and i == num_steps - 1) else 0])
                for i in range(num_steps)
            ],
            "reward": [
                encode_float_feature(
                    [1.0 if (terminal and i == num_steps - 1) else 0.0]
                )
                for i in range(num_steps)
            ],
            "discount": [
                encode_float_feature(
                    [0.0 if (terminal and i == num_steps - 1) else 1.0]
                )
                for i in range(num_steps)
            ],
            "action": [
                encode_float_feature([float(i), float(i) + 0.1, float(i) + 0.2])
                for i in range(num_steps)
            ],
            "observation/image": [
                encode_bytes_feature([f"seq-img-{episode_id}-{i}".encode()])
                for i in range(num_steps)
            ],
        },
    )


def test_read_rlds_example_shards_and_lazy_read_steps(tmp_path, test_session):
    shard_dir = tmp_path / "droid_100"
    shard_dir.mkdir()
    (shard_dir / "dataset_info.json").write_text('{"name": "droid_100"}')
    (shard_dir / "features.json").write_text("{}")
    (shard_dir / "droid_100-train.tfrecord.idx").write_text("0 100\n")
    (shard_dir / "droid_100-train.tfrecord-00000-of-00002.idx").write_text("0 100\n")

    ep0 = _make_example_episode(
        3, instruction="pick up red block", terminal=True, episode_id=0
    )
    ep1 = _make_example_episode(
        5, instruction="open drawer", terminal=False, episode_id=1
    )
    ep2 = _make_example_episode(
        2, instruction="close gripper", terminal=True, episode_id=2
    )
    (shard_dir / "droid_100-train.tfrecord-00000-of-00002").write_bytes(
        write_tfrecords([ep0, ep1])
    )
    (shard_dir / "droid_100-train.tfrecord-00001-of-00002").write_bytes(
        write_tfrecords([ep2])
    )

    chain = dc.read_rlds(shard_dir, session=test_session).order_by("episode.uid")
    episodes = list(chain.to_values("episode"))
    assert len(episodes) == 3
    assert all(isinstance(ep, RldsEpisode) for ep in episodes)
    assert "tensorflow" not in sys.modules

    assert [ep.num_steps for ep in episodes] == [3, 5, 2]
    assert [ep.language_instruction for ep in episodes] == [
        "pick up red block",
        "open drawer",
        "close gripper",
    ]
    assert [ep.has_terminal for ep in episodes] == [True, False, True]
    assert episodes[0].record_offset == 0
    assert episodes[1].record_offset == 12 + len(ep0) + 4
    assert episodes[1].record_length == len(ep1)
    assert episodes[0].metadata["episode_metadata/episode_id"] == 0

    all_steps = episodes[1].read_steps()
    assert len(all_steps) == 5
    assert all_steps[0]["is_first"] is True
    assert all_steps[0]["is_last"] is False
    assert all_steps[0]["is_action_valid"] is True
    assert all_steps[0]["is_reward_valid"] is True
    assert all_steps[4]["is_last"] is True
    assert all_steps[4]["is_action_valid"] is False
    assert all_steps[4]["is_reward_valid"] is False
    assert all_steps[2]["action"] == pytest.approx([20.0, 21.0, 22.0])
    assert all_steps[2]["observation/image"] == b"jpeg-1-2"

    bare = episodes[1].read_steps(columns="action")
    assert len(bare) == 5
    assert set(bare[0].keys()) == {"action"}

    assert episodes[1].read_steps(columns=[]) == [{} for _ in range(5)]

    subset = episodes[1].read_steps(
        columns=["action", "steps/reward", "is_action_valid"]
    )
    assert len(subset) == 5
    assert set(subset[0].keys()) == {"action", "reward", "is_action_valid"}
    assert subset[0]["is_action_valid"] is True
    assert subset[4]["is_action_valid"] is False

    with pytest.raises(KeyError, match="Unknown RLDS step column"):
        episodes[0].read_steps(columns=["nonexistent_feature"])


def test_read_rlds_sequence_example(tmp_path, test_session):
    ep0 = _make_sequence_example_episode(
        4, instruction="wipe table", terminal=True, episode_id=10
    )
    shard = tmp_path / "oxe_seq.tfrecord"
    shard.write_bytes(write_tfrecords([ep0]))

    episodes = list(dc.read_rlds(shard, session=test_session).to_values("episode"))
    assert len(episodes) == 1
    ep = episodes[0]
    assert ep.num_steps == 4
    assert ep.language_instruction == "wipe table"
    assert ep.has_terminal is True
    assert ep.metadata["episode_metadata/episode_id"] == 10

    steps = ep.read_steps()
    assert len(steps) == 4
    assert steps[0]["is_first"] is True
    assert steps[0]["is_action_valid"] is True
    assert steps[3]["is_last"] is True
    assert steps[3]["is_terminal"] is True
    assert steps[3]["is_action_valid"] is False
    assert steps[3]["is_reward_valid"] is False
    assert steps[2]["action"] == pytest.approx([2.0, 2.1, 2.2])
    assert steps[2]["observation/image"] == b"seq-img-10-2"

    subset = ep.read_steps(columns=["action", "observation/image"])
    assert set(subset[0].keys()) == {"action", "observation/image"}
    assert subset[1]["observation/image"] == b"seq-img-10-1"


def test_read_rlds_gzip_auto_and_explicit(tmp_path, test_session):
    ep0 = _make_example_episode(2, instruction="gz ep 0", episode_id=0)
    ep1 = _make_example_episode(3, instruction="gz ep 1", episode_id=1)
    gz_bytes = gzip.compress(write_tfrecords([ep0, ep1]))

    auto_path = tmp_path / "episodes.tfrecord.gz"
    auto_path.write_bytes(gz_bytes)
    eps_auto = list(
        dc.read_rlds(auto_path, session=test_session)
        .order_by("episode.uid")
        .to_values("episode")
    )
    assert [e.num_steps for e in eps_auto] == [2, 3]
    assert eps_auto[1].compression == "gzip"
    steps = eps_auto[1].read_steps(columns=["action", "is_last"])
    assert len(steps) == 3
    assert steps[2]["is_last"] is True

    explicit_path = tmp_path / "episodes_compressed.tfrecord"
    explicit_path.write_bytes(gz_bytes)
    eps_exp = list(
        dc.read_rlds(explicit_path, compression="gzip", session=test_session)
        .order_by("episode.uid")
        .to_values("episode")
    )
    assert [e.num_steps for e in eps_exp] == [2, 3]
    assert eps_exp[1].read_steps(columns=["reward"])[2]["reward"] == pytest.approx(1.0)


def test_read_rlds_empty_and_zero_byte_gzip(tmp_path, test_session):
    zero_gz = tmp_path / "empty_corrupt.tfrecord.gz"
    zero_gz.write_bytes(b"")
    with pytest.raises(FileError, match="Not a gzipped file"):
        dc.read_rlds(zero_gz, missing="raise", session=test_session).to_values(
            "episode"
        )

    valid_empty_gz = tmp_path / "empty_valid.tfrecord.gz"
    valid_empty_gz.write_bytes(gzip.compress(b""))
    assert (
        list(dc.read_rlds(valid_empty_gz, session=test_session).to_values("episode"))
        == []
    )


def test_read_rlds_missing_policies_on_corrupt_and_truncated(tmp_path, test_session):
    ep0 = _make_example_episode(2, instruction="ok 0", episode_id=0)
    ep1 = _make_example_episode(3, instruction="bad 1", episode_id=1)
    ep2 = _make_example_episode(4, instruction="ok 2", episode_id=2)

    raw = bytearray(write_tfrecords([ep0, ep1, ep2]))
    mid_payload_pos = (12 + len(ep0) + 4) + 12
    raw[mid_payload_pos] ^= 0xFF
    corrupt_shard = tmp_path / "corrupt_mid.tfrecord"
    corrupt_shard.write_bytes(bytes(raw))

    with pytest.raises(FileError, match="payload CRC32C mismatch"):
        dc.read_rlds(corrupt_shard, missing="raise", session=test_session).to_values(
            "episode"
        )

    skipped = list(
        dc.read_rlds(corrupt_shard, missing="skip", session=test_session)
        .order_by("episode.uid")
        .to_values("episode")
    )
    assert [e.num_steps for e in skipped] == [2, 4]
    assert [e.language_instruction for e in skipped] == ["ok 0", "ok 2"]
    assert len(skipped[1].read_steps()) == 4

    kept = list(
        dc.read_rlds(corrupt_shard, missing="keep", session=test_session)
        .order_by("episode.uid")
        .to_values("episode")
    )
    assert len(kept) == 3
    assert kept[0].issues == []
    assert len(kept[1].issues) == 1
    assert "payload CRC32C mismatch" in kept[1].issues[0]
    with pytest.raises(FileError, match="payload CRC32C mismatch"):
        kept[1].read_steps()
    with pytest.raises(FileError, match="payload CRC32C mismatch"):
        kept[1].read_steps(columns=["action"])
    assert kept[2].issues == []
    assert kept[2].num_steps == 4

    trunc_shard = tmp_path / "truncated.tfrecord"
    trunc_shard.write_bytes(write_tfrecords([ep0]) + b"\x05\x00\x00")
    with pytest.raises(FileError, match="Truncated TFRecord header"):
        dc.read_rlds(trunc_shard, missing="raise", session=test_session).to_values(
            "episode"
        )

    trunc_skip = list(
        dc.read_rlds(trunc_shard, missing="skip", session=test_session).to_values(
            "episode"
        )
    )
    assert [e.num_steps for e in trunc_skip] == [2]

    trunc_keep = list(
        dc.read_rlds(trunc_shard, missing="keep", session=test_session)
        .order_by("episode.uid")
        .to_values("episode")
    )
    assert len(trunc_keep) == 2
    assert trunc_keep[0].num_steps == 2
    assert "Truncated TFRecord header" in trunc_keep[1].issues[0]


def test_read_rlds_filter_save_and_cold_reload(tmp_path, test_session):
    ep0 = _make_example_episode(2, instruction="short ep", terminal=False, episode_id=0)
    ep1 = _make_example_episode(
        6, instruction="long terminal ep", terminal=True, episode_id=1
    )
    ep2 = _make_example_episode(
        8, instruction="long nonterminal ep", terminal=False, episode_id=2
    )
    shard = tmp_path / "bridge-train.tfrecord-00000-of-00001"
    shard.write_bytes(write_tfrecords([ep0, ep1, ep2]))

    (
        dc.read_rlds(shard, session=test_session)
        .filter((C("episode.num_steps") >= 5) & (C("episode.has_terminal") == True))  # noqa: E712
        .save("rlds_long_terminal")
    )

    reloaded = dc.read_dataset("rlds_long_terminal", session=test_session)
    episodes = list(reloaded.to_values("episode"))
    assert len(episodes) == 1
    ep = episodes[0]
    assert isinstance(ep, RldsEpisode)
    assert ep.num_steps == 6
    assert ep.language_instruction == "long terminal ep"
    assert ep.has_terminal is True
    assert ep.compression == "none"
    assert isinstance(ep.metadata, dict)
    assert ep.metadata == {
        "episode_metadata/episode_id": 1,
        "episode_metadata/file_path": "/droid/ep_1.h5",
    }

    steps = ep.read_steps(columns=["action", "reward", "is_action_valid"])
    assert len(steps) == 6
    assert steps[0]["is_action_valid"] is True
    assert steps[5]["is_action_valid"] is False
    assert steps[5]["reward"] == pytest.approx(1.0)


def test_read_rlds_validation_errors(tmp_path, test_session):
    with pytest.raises(ValueError, match="compression must be"):
        dc.read_rlds(tmp_path, compression="zstd", session=test_session)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="missing must be"):
        dc.read_rlds(tmp_path, missing="ignore", session=test_session)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Invalid column name"):
        dc.read_rlds(tmp_path, column="sys", session=test_session)

    with pytest.raises(ValueError, match="versions='all'"):
        dc.read_rlds(tmp_path, versions="all", session=test_session)

    with pytest.raises(ValueError, match="At least one RLDS"):
        dc.read_rlds([], session=test_session)


def test_read_rlds_delta_incremental(tmp_path, test_session):
    shard_dir = tmp_path / "rlds_delta"
    shard_dir.mkdir()
    ep0 = _make_example_episode(2, instruction="first", episode_id=0)
    (shard_dir / "train.tfrecord-00000-of-00002").write_bytes(write_tfrecords([ep0]))

    dc.read_rlds(shard_dir, delta=True, update=True, session=test_session).save(
        "rlds_delta_ds"
    )
    eps_v1 = list(
        dc.read_dataset("rlds_delta_ds", session=test_session)
        .order_by("episode.uid")
        .to_values("episode")
    )
    assert [e.language_instruction for e in eps_v1] == ["first"]

    ep1 = _make_example_episode(3, instruction="second", episode_id=1)
    (shard_dir / "train.tfrecord-00001-of-00002").write_bytes(write_tfrecords([ep1]))

    dc.read_rlds(shard_dir, delta=True, update=True, session=test_session).save(
        "rlds_delta_ds"
    )
    eps_v2 = list(
        dc.read_dataset("rlds_delta_ds", session=test_session)
        .order_by("episode.uid")
        .to_values("episode")
    )
    assert [e.language_instruction for e in eps_v2] == ["first", "second"]


def test_read_rlds_explicit_file_uri_and_glob(tmp_path, test_session):
    ep = _make_example_episode(3, instruction="custom ext", episode_id=5)
    custom = tmp_path / "episodes.rlds"
    custom.write_bytes(write_tfrecords([ep]))

    assert (
        len(list(dc.read_rlds(custom, session=test_session).to_values("episode"))) == 1
    )
    assert (
        len(
            list(
                dc.read_rlds(custom.as_uri(), session=test_session).to_values("episode")
            )
        )
        == 1
    )
    assert (
        len(
            list(
                dc.read_rlds(str(tmp_path / "*.rlds"), session=test_session).to_values(
                    "episode"
                )
            )
        )
        == 1
    )


def test_read_rlds_ragged_row_lengths_and_mismatch(tmp_path, test_session):
    ragged_shard = tmp_path / "ragged.tfrecord"
    ragged_shard.write_bytes(
        write_tfrecords(
            [
                encode_example(
                    {
                        "steps/is_first": encode_int64_feature([1, 0, 0]),
                        "steps/is_last": encode_int64_feature([0, 0, 1]),
                        "steps/ragged": encode_int64_feature([10, 20, 30, 40, 50]),
                    }
                )
            ]
        )
    )
    ragged_ep = dc.read_rlds(ragged_shard, session=test_session).to_values("episode")[0]
    assert len(ragged_ep.issues) == 1
    assert "not divisible by num_steps=3" in ragged_ep.issues[0]
    assert [s["ragged"] for s in ragged_ep.read_steps(columns=["ragged"])] == [
        None,
        None,
        None,
    ]

    r_shard = tmp_path / "ragged_valid.tfrecord"
    r_shard.write_bytes(
        write_tfrecords(
            [
                encode_example(
                    {
                        "steps/is_first": encode_int64_feature([1, 0]),
                        "steps/is_terminal": encode_int64_feature([0, 0]),
                        "steps/tok": encode_int64_feature([1, 2, 3, 4]),
                        "steps/tok/ragged_row_lengths_0": encode_int64_feature([1, 3]),
                    }
                )
            ]
        )
    )
    r_ep = dc.read_rlds(r_shard, session=test_session).to_values("episode")[0]
    assert r_ep.issues == []
    r_steps = r_ep.read_steps(columns=["tok", "is_action_valid"])
    assert [s["tok"] for s in r_steps] == [[1], [2, 3, 4]]
    assert [s["is_action_valid"] for s in r_steps] == [True, False]


def test_read_rlds_tfds_sibling_ragged_and_nested_ragged(tmp_path, test_session):
    shard = tmp_path / "tfds_ragged.tfrecord"
    shard.write_bytes(
        write_tfrecords(
            [
                encode_example(
                    {
                        "steps/is_first": encode_int64_feature([1, 0]),
                        "steps/is_last": encode_int64_feature([0, 1]),
                        "steps/tok/ragged_flat_values": encode_int64_feature(
                            [10, 20, 30, 40]
                        ),
                        "steps/tok/ragged_row_lengths_0": encode_int64_feature([1, 3]),
                    }
                )
            ]
        )
    )
    ep = dc.read_rlds(shard, session=test_session).to_values("episode")[0]
    assert ep.issues == []
    assert "tok" in ep.step_keys
    assert "tok/ragged_flat_values" not in ep.step_keys
    assert [s["tok"] for s in ep.read_steps()] == [[10], [20, 30, 40]]
    assert [s["tok"] for s in ep.read_steps(columns=["tok"])] == [[10], [20, 30, 40]]
    with pytest.raises(KeyError, match="Unknown RLDS step column"):
        ep.read_steps(columns=["tok/ragged_flat_values"])

    # Nested ragged (ragged_row_lengths_1) is reported explicitly as an issue
    nested = tmp_path / "nested_ragged.tfrecord"
    nested.write_bytes(
        write_tfrecords(
            [
                encode_example(
                    {
                        "steps/is_first": encode_int64_feature([1, 0]),
                        "steps/tok/ragged_flat_values": encode_int64_feature(
                            [10, 20, 30, 40]
                        ),
                        "steps/tok/ragged_row_lengths_0": encode_int64_feature([1, 1]),
                        "steps/tok/ragged_row_lengths_1": encode_int64_feature([1, 3]),
                    }
                )
            ]
        )
    )
    nested_ep = dc.read_rlds(nested, session=test_session).to_values("episode")[0]
    assert any("Unsupported nested ragged" in issue for issue in nested_ep.issues)

    ordinary = tmp_path / "ordinary_ragged_name.tfrecord"
    ordinary.write_bytes(
        write_tfrecords(
            [
                encode_example(
                    {
                        "steps/is_first": encode_int64_feature([1, 0]),
                        "steps/observation/ragged_row_lengths_sensor": (
                            encode_int64_feature([7, 8])
                        ),
                    }
                )
            ]
        )
    )
    ordinary_ep = dc.read_rlds(ordinary, session=test_session).to_values("episode")[0]
    assert ordinary_ep.issues == []
    assert [
        s["observation/ragged_row_lengths_sensor"] for s in ordinary_ep.read_steps()
    ] == [7, 8]


def test_read_rlds_extensionless_brace_and_mixed_dir_file(tmp_path, test_session):
    # Single extensionless TFRecord file (local path and file:// URI)
    ep0 = _make_example_episode(2, instruction="extensionless", episode_id=0)
    shard0 = tmp_path / "shard-000"
    shard0.write_bytes(write_tfrecords([ep0]))

    for target in (shard0, shard0.as_uri()):
        eps = list(dc.read_rlds(target, session=test_session).to_values("episode"))
        assert len(eps) == 1
        assert eps[0].language_instruction == "extensionless"

    # Brace pattern matching extensionless shards
    for i in range(1, 3):
        ep = _make_example_episode(2, instruction=f"brace-{i}", episode_id=i)
        (tmp_path / f"shard-00{i}").write_bytes(write_tfrecords([ep]))

    brace_eps = list(
        dc.read_rlds(str(tmp_path / "shard-{000..002}"), session=test_session)
        .order_by("episode.uid")
        .to_values("episode")
    )
    assert [e.language_instruction for e in brace_eps] == [
        "extensionless",
        "brace-1",
        "brace-2",
    ]

    # Mixed [directory, explicit_file]: must NOT accidentally match a same-named
    # non-TFRecord file nested inside the directory.
    mixed_dir = tmp_path / "mixed_dir"
    (mixed_dir / "sub").mkdir(parents=True)
    ep_dir = _make_example_episode(3, instruction="from-dir", episode_id=10)
    (mixed_dir / "train.tfrecord-00000-of-00001").write_bytes(write_tfrecords([ep_dir]))
    (mixed_dir / "sub" / "shard-000").write_bytes(b"not a tfrecord")

    mixed_eps = list(
        dc.read_rlds([mixed_dir, shard0], session=test_session)
        .order_by("episode.language_instruction")
        .to_values("episode")
    )
    assert [e.language_instruction for e in mixed_eps] == [
        "extensionless",
        "from-dir",
    ]


def test_read_rlds_remote_single_object_uri_not_filtered():
    from datachain.lib.dc.rlds import _TFRECORD_BRACE, _rewrite_directory_uris

    # Remote single extensionless file & brace-expanded remote files are NOT rewritten
    assert _rewrite_directory_uris(
        ["s3://bucket/shard-000"], recursive=True, is_object=lambda _u: True
    ) == ["s3://bucket/shard-000"]

    assert _rewrite_directory_uris(
        ["s3://bucket/shard-{000..001}"], recursive=True, is_object=lambda _u: True
    ) == ["s3://bucket/shard-000", "s3://bucket/shard-001"]

    # Remote bare directory prefix IS rewritten to a TFRecord glob
    assert _rewrite_directory_uris(
        ["s3://bucket/droid"], recursive=True, is_object=lambda _u: False
    ) == [f"s3://bucket/droid/**/{_TFRECORD_BRACE}"]

    # Overlapping brace alternatives sharing a base remain a single brace URI
    assert _rewrite_directory_uris(
        ["s3://bucket/d/{*.tfrecord,train*}"],
        recursive=True,
        is_object=lambda _u: False,
    ) == ["s3://bucket/d/{*.tfrecord,train*}"]


def test_read_rlds_mixed_dir_and_explicit_glob_no_slash_crossing(
    tmp_path, test_session
):
    train_dir = tmp_path / "train"
    sub_dir = train_dir / "sub"
    sub_dir.mkdir(parents=True)

    direct_ep = _make_example_episode(2, instruction="direct bin", episode_id=1)
    nested_ep = _make_example_episode(3, instruction="nested tfrecord", episode_id=2)
    (train_dir / "direct.bin").write_bytes(write_tfrecords([direct_ep]))
    (sub_dir / "ep.tfrecord").write_bytes(write_tfrecords([nested_ep]))
    (sub_dir / "sidecar.bin").write_bytes(b"not a tfrecord")

    eps = list(
        dc.read_rlds(
            [f"{train_dir}/", str(train_dir / "*.bin")],
            session=test_session,
        )
        .order_by("episode.language_instruction")
        .to_values("episode")
    )
    assert [e.language_instruction for e in eps] == [
        "direct bin",
        "nested tfrecord",
    ]
    assert [e.file.path for e in eps] == ["direct.bin", "sub/ep.tfrecord"]


def test_read_rlds_preserves_recorded_validity_flags(tmp_path, test_session):
    shard = tmp_path / "explicit_validity.tfrecord"
    shard.write_bytes(
        write_tfrecords(
            [
                encode_example(
                    {
                        "steps/is_first": encode_int64_feature([1, 0, 0]),
                        "steps/is_last": encode_int64_feature([0, 0, 1]),
                        "steps/is_action_valid": encode_int64_feature([0, 1, 1]),
                        "steps/is_reward_valid": encode_int64_feature([0, 0, 1]),
                        "steps/reward": encode_float_feature([0.0, 0.0, 1.0]),
                    }
                ),
                encode_example(
                    {
                        "steps/is_first": encode_int64_feature([1, 0, 0]),
                        "steps/is_last": encode_int64_feature([0, 0, 1]),
                        "steps/is_reward_valid": encode_int64_feature([0, 0, 1]),
                    }
                ),
            ]
        )
    )
    eps = list(
        dc.read_rlds(shard, session=test_session)
        .order_by("episode.record_index")
        .to_values("episode")
    )
    assert len(eps) == 2

    # Both recorded flags preserved for columns=None and explicit column subsets
    all_steps = eps[0].read_steps()
    assert [s["is_action_valid"] for s in all_steps] == [False, True, True]
    assert [s["is_reward_valid"] for s in all_steps] == [False, False, True]

    subset_steps = eps[0].read_steps(
        columns=["is_action_valid", "steps/is_reward_valid"]
    )
    assert [s["is_action_valid"] for s in subset_steps] == [False, True, True]
    assert [s["is_reward_valid"] for s in subset_steps] == [False, False, True]

    # Partial: recorded is_reward_valid preserved, absent is_action_valid synthesized
    partial_steps = eps[1].read_steps()
    assert [s["is_action_valid"] for s in partial_steps] == [True, True, False]
    assert [s["is_reward_valid"] for s in partial_steps] == [False, False, True]

    partial_subset = eps[1].read_steps(columns=["is_reward_valid"])
    assert [s["is_reward_valid"] for s in partial_subset] == [False, False, True]


def test_read_rlds_directory_glob_filters_tfds_metadata(tmp_path, test_session):
    oxe_root = tmp_path / "oxe"
    for idx, name in enumerate(("ds_alpha", "ds_beta")):
        ds_dir = oxe_root / name / "1.0.0"
        ds_dir.mkdir(parents=True)
        (ds_dir / "dataset_info.json").write_text(f'{{"name": "{name}"}}')
        (ds_dir / "features.json").write_text("{}")
        ep = _make_example_episode(2 + idx, instruction=f"task {name}", episode_id=idx)
        (ds_dir / f"{name}-train.tfrecord-00000-of-00001").write_bytes(
            write_tfrecords([ep])
        )

    for pattern in (
        str(oxe_root / "ds_*" / "1.0.0") + "/",
        str(oxe_root / "ds_*" / "1.0.0" / "*"),
    ):
        eps = list(
            dc.read_rlds(pattern, session=test_session)
            .order_by("episode.language_instruction")
            .to_values("episode")
        )
        assert [e.language_instruction for e in eps] == [
            "task ds_alpha",
            "task ds_beta",
        ]
        assert [e.num_steps for e in eps] == [2, 3]


def test_read_rlds_oxe_codepoints_inner_shape_and_binary_cap(tmp_path, test_session):
    codepoints = [ord(c) for c in "push the blue block"] + [0] * 45
    large_goal_img = b"\xff\xd8\xff\xe0" + b"\xef" * 16_384
    ep_payload = encode_example(
        {
            "episode_metadata/goal_image": encode_bytes_feature([large_goal_img]),
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/is_last": encode_int64_feature([0, 1]),
            "steps/observation/instruction": encode_int64_feature(codepoints * 2),
            "steps/boxes/ragged_flat_values": encode_float_feature(
                [float(i) for i in range(12)]
            ),
            "steps/boxes/ragged_row_lengths_0": encode_int64_feature([1, 2]),
        }
    )
    shard = tmp_path / "oxe_lt.tfrecord"
    shard.write_bytes(write_tfrecords([ep_payload]))

    ep = dc.read_rlds(shard, session=test_session).to_values("episode")[0]
    assert ep.issues == []
    assert ep.language_instruction == "push the blue block"
    assert ep.metadata["episode_metadata/goal_image"] == {
        "__bytes__": len(large_goal_img)
    }
    steps = ep.read_steps(columns=["boxes"])
    assert [s["boxes"] for s in steps] == [
        pytest.approx([0.0, 1.0, 2.0, 3.0]),
        pytest.approx([4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]),
    ]

    # Non-RLDS image TFRecord flags zero-step issue and caps image bytes
    img_shard = tmp_path / "imagenet.tfrecord"
    img_shard.write_bytes(
        write_tfrecords(
            [encode_example({"image/encoded": encode_bytes_feature([large_goal_img])})]
        )
    )
    img_ep = dc.read_rlds(img_shard, session=test_session).to_values("episode")[0]
    assert img_ep.num_steps == 0
    assert any("no step features" in i for i in img_ep.issues)
    assert img_ep.metadata["image/encoded"] == {"__bytes__": len(large_goal_img)}


def test_read_rlds_overlapping_brace_glob_no_duplicates(tmp_path, test_session):
    d = tmp_path / "d"
    d.mkdir()
    ep = _make_example_episode(2, instruction="unique ep", episode_id=0)
    (d / "train.tfrecord").write_bytes(write_tfrecords([ep]))
    (d / "dataset_info.json").write_text("{}")

    eps = list(
        dc.read_rlds(f"{d}/{{*.tfrecord,train*}}", session=test_session).to_values(
            "episode"
        )
    )
    assert len(eps) == 1
    assert eps[0].language_instruction == "unique ep"

    eps_wild = list(
        dc.read_rlds(f"{d}/{{*.tfrecord,*}}", session=test_session).to_values("episode")
    )
    assert len(eps_wild) == 1
    assert eps_wild[0].language_instruction == "unique ep"


def test_read_rlds_cached_parent_listing_retains_explicit_sub_glob(
    tmp_path, test_session
):
    data_dir = tmp_path / "data"
    sub_dir = data_dir / "sub"
    sub_dir.mkdir(parents=True)

    root_ep = _make_example_episode(2, instruction="root tfrecord", episode_id=1)
    sub_ep = _make_example_episode(3, instruction="sub bin shard", episode_id=2)
    (data_dir / "root.tfrecord").write_bytes(write_tfrecords([root_ep]))
    (data_dir / "dataset_info.json").write_text("{}")
    (sub_dir / "shard.bin").write_bytes(write_tfrecords([sub_ep]))
    (sub_dir / "other.txt").write_text("ignore me")

    # Populate cached parent listing for data_dir first.
    dc.list_storage(data_dir, session=test_session).save()

    eps = list(
        dc.read_rlds(
            [data_dir, str(sub_dir / "*.bin")],
            session=test_session,
        )
        .order_by("episode.language_instruction")
        .to_values("episode")
    )
    assert [e.language_instruction for e in eps] == [
        "root tfrecord",
        "sub bin shard",
    ]
    assert [e.file.path for e in eps] == ["root.tfrecord", "sub/shard.bin"]


def test_read_rlds_surrogate_codepoint_sqlite_persistence(tmp_path, test_session):
    shard = tmp_path / "surrogate.tfrecord"
    shard.write_bytes(
        write_tfrecords(
            [
                encode_example(
                    {
                        "steps/is_first": encode_int64_feature([1]),
                        "steps/is_last": encode_int64_feature([1]),
                        "steps/observation/instruction": encode_int64_feature(
                            [0xD800, 0]
                        ),
                    }
                )
            ]
        )
    )

    dc.read_rlds(shard, session=test_session).save("rlds_surrogate_ds")
    reloaded = list(
        dc.read_dataset("rlds_surrogate_ds", session=test_session).to_values("episode")
    )
    assert len(reloaded) == 1
    assert reloaded[0].language_instruction == "\ufffd"
    assert reloaded[0].issues == []


def test_read_rlds_malformed_ragged_row_lengths_missing_policies(
    tmp_path, test_session
):
    bad_float = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/is_last": encode_int64_feature([0, 1]),
            "steps/tok/ragged_flat_values": encode_int64_feature([10, 20]),
            "steps/tok/ragged_row_lengths_0": encode_float_feature([0.5, 1.5]),
        }
    )
    bad_inf = encode_example(
        {
            "steps/is_first": encode_int64_feature([1, 0]),
            "steps/is_last": encode_int64_feature([0, 1]),
            "steps/tok/ragged_flat_values": encode_int64_feature([10, 20]),
            "steps/tok/ragged_row_lengths_0": encode_float_feature([float("inf"), 1.0]),
        }
    )
    good = _make_example_episode(2, instruction="good trailing ep", episode_id=9)
    shard = tmp_path / "bad_ragged_lengths.tfrecord"
    shard.write_bytes(write_tfrecords([bad_float, bad_inf, good]))

    with pytest.raises(FileError, match="Expected integer ragged_row_lengths_0"):
        dc.read_rlds(shard, missing="raise", session=test_session).to_values("episode")

    skipped = list(
        dc.read_rlds(shard, missing="skip", session=test_session)
        .order_by("episode.record_index")
        .to_values("episode")
    )
    assert len(skipped) == 1
    assert skipped[0].language_instruction == "good trailing ep"

    kept = list(
        dc.read_rlds(shard, missing="keep", session=test_session)
        .order_by("episode.record_index")
        .to_values("episode")
    )
    assert len(kept) == 3
    assert kept[0].num_steps == 0
    assert "Expected integer ragged_row_lengths_0" in kept[0].issues[0]
    assert kept[1].num_steps == 0
    assert "Expected integer ragged_row_lengths_0" in kept[1].issues[0]
    assert kept[2].num_steps == 2
    assert kept[2].language_instruction == "good trailing ep"
    assert kept[2].issues == []
