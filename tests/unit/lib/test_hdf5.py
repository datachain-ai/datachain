import json
import logging
import os
import subprocess
import sys

import numpy as np
import pytest

import datachain as dc
from datachain.lib import hdf5 as hdf5_lib
from datachain.lib.file import File, FileChangedError, FileError, TextFile
from datachain.lib.hdf5 import Hdf5DatasetMeta, Hdf5Episode

h5py = pytest.importorskip("h5py")

N = 6


def _write_aloha(path, n=N):
    with h5py.File(path, "w") as f:
        f.attrs["sim"] = True
        f.attrs["compress"] = False
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=np.arange(n * 14).reshape(n, 14) * 1.0)
        obs.create_dataset("qvel", data=np.zeros((n, 14)))
        obs.create_dataset(
            "images/cam_high",
            data=np.zeros((n, 4, 4, 3), dtype="uint8"),
            chunks=(1, 4, 4, 3),
        )
        f.create_dataset("action", data=np.arange(n * 14).reshape(n, 14) * 10.0)


def _write_robomimic(path, demos=(("demo_0", 5), ("demo_1", 3), ("demo_10", 4))):
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "Lift", "type": 1})
        data.attrs["total"] = sum(n for _, n in demos)
        # Created out of natural order on purpose.
        for name, n in sorted(demos, key=lambda d: d[0]):
            g = data.create_group(name)
            g.attrs["num_samples"] = n
            g.create_dataset("actions", data=np.arange(n * 7).reshape(n, 7) * 1.0)
            g.create_dataset("rewards", data=np.zeros(n))
            g.create_dataset("dones", data=np.zeros(n, dtype="int64"))
            g.create_dataset("obs/agentview_image", data=np.zeros((n, 8, 8, 3), "u1"))
            g.create_dataset("next_obs/agentview_image", data=np.zeros((n, 8, 8, 3)))


def _write_isaac_lab(path, demos=(("demo_0", 4), ("demo_1", 2))):
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "Isaac-Lift-Cube-v0"})
        for name, n in demos:
            g = data.create_group(name)
            g.create_dataset("actions", data=np.ones((n, 7)))
            g.create_dataset("obs/policy", data=np.ones((n, 32), dtype="float32"))
            g.create_dataset("initial_state/articulation/robot", data=np.zeros((1, 9)))
            g.create_dataset("states/articulation/robot", data=np.zeros((n, 9)))


def _write_generic(path):
    with h5py.File(path, "w") as f:
        f.attrs["origin"] = np.bytes_(b"lab")
        f.attrs["gains"] = np.array([0.5, 1.5])
        f.create_dataset("meta/scale", data=3.5)
        for name, n in (("ep_2", 3), ("ep_10", 2), ("ep_1", 4)):
            g = f.create_group(f"episodes/{name}")
            g.attrs["success"] = np.bool_(name != "ep_10")
            g.create_dataset("signal", data=np.arange(n))


@pytest.fixture
def h5_dir(tmp_dir):
    root = tmp_dir / "h5"
    root.mkdir()
    _write_aloha(root / "aloha.hdf5")
    _write_robomimic(root / "robomimic.HDF5")
    _write_isaac_lab(root / "isaac.h5")
    _write_generic(root / "generic.H5")
    (root / "notes.txt").write_text("not hdf5")
    return root


def _episodes(uri, session, **kwargs):
    chain = dc.read_hdf5(uri, session=session, **kwargs)
    return [ep for (ep,) in chain.order_by("episode.uid").to_iter("episode")]


def _one(path, session, **kwargs):
    (ep,) = _episodes(path.as_uri(), session, **kwargs)
    return ep


def _rel(uid, root):
    """``uid`` relative to the local directory ``root`` it was listed from."""
    prefix = f"{root.as_uri()}/"
    assert uid.startswith(prefix), uid
    return uid.removeprefix(prefix)


def test_auto_detects_every_profile(h5_dir, test_session):
    eps = _episodes(h5_dir.as_uri(), test_session)
    assert [(_rel(ep.uid, h5_dir), ep.profile, ep.group_path) for ep in eps] == [
        ("aloha.hdf5", "aloha", "/"),
        ("generic.H5", "generic", "/"),
        ("isaac.h5::data/demo_0", "isaac_lab", "/data/demo_0"),
        ("isaac.h5::data/demo_1", "isaac_lab", "/data/demo_1"),
        ("robomimic.HDF5::data/demo_0", "robomimic", "/data/demo_0"),
        ("robomimic.HDF5::data/demo_1", "robomimic", "/data/demo_1"),
        ("robomimic.HDF5::data/demo_10", "robomimic", "/data/demo_10"),
    ]


def test_aloha_episode(h5_dir, test_session):
    ep = _one(h5_dir / "aloha.hdf5", test_session, profile="aloha")
    assert ep.uid == f"{h5_dir.as_uri()}/aloha.hdf5"
    assert ep.file.path == "aloha.hdf5"
    assert ep.num_steps == N
    assert ep.issues == []
    assert ep.attrs == {"sim": True, "compress": False}
    assert ep.dataset_keys() == [
        "action",
        "observations/images/cam_high",
        "observations/qpos",
        "observations/qvel",
    ]
    assert ep.get_dataset_meta("/observations/images/cam_high") == Hdf5DatasetMeta(
        path="observations/images/cam_high",
        shape=[N, 4, 4, 3],
        dtype="uint8",
        chunks=[1, 4, 4, 3],
    )
    assert ep.get_dataset_meta("action").chunks is None
    assert ep.get_dataset_meta("missing") is None
    np.testing.assert_array_equal(ep.read_dataset("action")[:, 0], np.arange(N) * 140.0)


def test_robomimic_episodes_sorted_naturally_with_merged_attrs(h5_dir, test_session):
    chain = dc.read_hdf5(
        (h5_dir / "robomimic.HDF5").as_uri(), profile="robomimic", session=test_session
    )
    eps = list(chain.to_values("episode"))
    eps.sort(key=lambda ep: hdf5_lib._natural_key(ep.group_path))
    assert [ep.group_path for ep in eps] == [
        "/data/demo_0",
        "/data/demo_1",
        "/data/demo_10",
    ]
    assert [ep.num_steps for ep in eps] == [5, 3, 4]
    assert all(ep.profile == "robomimic" and ep.issues == [] for ep in eps)
    attrs = eps[2].attrs
    assert attrs["num_samples"] == 4
    assert attrs["total"] == 12
    assert json.loads(attrs["env_args"])["env_name"] == "Lift"
    assert eps[0].dataset_keys() == [
        "actions",
        "dones",
        "next_obs/agentview_image",
        "obs/agentview_image",
        "rewards",
    ]
    np.testing.assert_array_equal(
        eps[1].read_dataset("actions", start=1, stop=3),
        np.arange(21).reshape(3, 7)[1:3],
    )


def test_read_episodes_yields_natural_order(h5_dir, test_session):
    file = File(source=h5_dir.as_uri(), path="robomimic.HDF5")
    eps = hdf5_lib.read_episodes(file)
    assert [ep.group_path for ep in eps] == [
        "/data/demo_0",
        "/data/demo_1",
        "/data/demo_10",
    ]


def test_episode_attrs_override_container_attrs(tmp_dir, test_session):
    path = tmp_dir / "rm.hdf5"
    _write_robomimic(path, demos=(("demo_0", 2),))
    with h5py.File(path, "a") as f:
        f["data"].attrs["num_samples"] = 99
        f["data"].attrs["shared"] = "container"
        f["data/demo_0"].attrs["shared"] = "episode"
    ep = _one(path, test_session)
    assert ep.attrs["shared"] == "episode"
    assert ep.num_steps == 2


@pytest.mark.parametrize("container", ["/", "/data"])
def test_container_num_samples_does_not_leak_into_episodes(
    tmp_dir, test_session, container
):
    path = tmp_dir / "rm.hdf5"
    _write_robomimic(path, demos=(("demo_0", 3), ("demo_1", 2)))
    with h5py.File(path, "a") as f:
        f[container].attrs["num_samples"] = 999
        for name in ("demo_0", "demo_1"):
            del f[f"data/{name}"].attrs["num_samples"]
    eps = _episodes(path.as_uri(), test_session)
    assert [(ep.group_path, ep.num_steps, ep.issues) for ep in eps] == [
        ("/data/demo_0", 3, []),
        ("/data/demo_1", 2, []),
    ]
    assert all(ep.attrs["num_samples"] == 999 for ep in eps)


@pytest.mark.parametrize(
    "profile,attrs",
    [
        ("robomimic", {"env_args": json.dumps({"env_name": "Lift"}), "total": 0}),
        ("robomimic", {"total": 0}),
        ("isaac_lab", {"env_args": json.dumps({"env_name": "Isaac-Lift-v0"})}),
    ],
)
def test_auto_empty_container_yields_no_episodes(tmp_dir, test_session, profile, attrs):
    path = tmp_dir / "empty.hdf5"
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs.update(attrs)
    file = File(source=tmp_dir.as_uri(), path="empty.hdf5")
    with hdf5_lib._open_hdf5(file) as (h5f, _):
        assert hdf5_lib._detect_profile(h5f, h5py) == profile
    assert _episodes(path.as_uri(), test_session) == []
    assert _episodes(path.as_uri(), test_session, profile=profile) == []


def test_auto_empty_isaac_lab_container_from_root_attrs(tmp_dir, test_session):
    path = tmp_dir / "empty.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs["framework"] = "isaac_lab"
        f.create_group("data")
    assert _episodes(path.as_uri(), test_session) == []


def test_auto_data_group_with_datasets_stays_generic(tmp_dir, test_session):
    path = tmp_dir / "flat.hdf5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data/values", data=np.arange(4))
        f["data"].attrs["total"] = 4
    ep = _one(path, test_session)
    assert (ep.profile, ep.group_path, ep.dataset_keys()) == (
        "generic",
        "/",
        ["data/values"],
    )


def _add_dangling_links(group, missing_file):
    group["broken_ext"] = h5py.ExternalLink(str(missing_file), "/actions")
    group["broken_soft"] = h5py.SoftLink("/does/not/exist")


@pytest.fixture
def dangling_dir(tmp_dir):
    root = tmp_dir / "dangling"
    root.mkdir()
    missing = root / "missing.h5"
    _write_robomimic(root / "rm.hdf5", demos=(("demo_0", 3), ("demo_1", 2)))
    _write_aloha(root / "aloha.hdf5")
    with h5py.File(root / "rm.hdf5", "a") as f:
        _add_dangling_links(f["data"], missing)
        _add_dangling_links(f["data/demo_0"], missing)
        _add_dangling_links(f["data/demo_0/obs"], missing)
    with h5py.File(root / "aloha.hdf5", "a") as f:
        _add_dangling_links(f, missing)
        _add_dangling_links(f["observations"], missing)
    return root


def test_dangling_links_are_skipped(dangling_dir, test_session):
    eps = _episodes(dangling_dir.as_uri(), test_session)
    assert [
        (_rel(ep.uid, dangling_dir), ep.profile, ep.num_steps, ep.issues) for ep in eps
    ] == [
        ("aloha.hdf5", "aloha", N, []),
        ("rm.hdf5::data/demo_0", "robomimic", 3, []),
        ("rm.hdf5::data/demo_1", "robomimic", 2, []),
    ]
    rm = eps[1]
    assert rm.dataset_keys() == [
        "actions",
        "dones",
        "next_obs/agentview_image",
        "obs/agentview_image",
        "rewards",
    ]
    assert rm.read_dataset("actions", stop=1).shape == (1, 7)
    for key in ("broken_ext", "broken_soft", "obs/broken_ext"):
        with pytest.raises(KeyError):
            rm.read_dataset(key)


def test_dangling_links_raising_os_error_are_skipped(dangling_dir, monkeypatch):
    # Older h5py releases raise instead of returning None for broken links.
    original_get = h5py.Group.get

    def get(self, name, *args, **kwargs):
        if str(name).rsplit("/", 1)[-1].startswith("broken_"):
            raise OSError("unable to open external file")
        return original_get(self, name, *args, **kwargs)

    monkeypatch.setattr(h5py.Group, "get", get)
    for name, groups in (
        ("rm.hdf5", ["/data/demo_0", "/data/demo_1"]),
        ("aloha.hdf5", ["/"]),
    ):
        file = File(source=dangling_dir.as_uri(), path=name)
        eps = hdf5_lib.read_episodes(file)
        assert [ep.group_path for ep in eps] == groups
        assert all(ep.issues == [] for ep in eps)
    with pytest.raises(KeyError):
        eps[0].read_dataset("broken_ext")
    assert eps[0].read_dataset("action", stop=2).shape == (2, 14)


def test_isaac_lab_episodes(h5_dir, test_session):
    eps = _episodes((h5_dir / "isaac.h5").as_uri(), test_session, profile="isaac_lab")
    assert [(ep.group_path, ep.num_steps, ep.issues) for ep in eps] == [
        ("/data/demo_0", 4, []),
        ("/data/demo_1", 2, []),
    ]
    assert "initial_state/articulation/robot" in eps[0].dataset_keys()
    assert "Isaac-Lift" in eps[0].attrs["env_args"]
    assert eps[1].read_dataset("obs/policy").shape == (2, 32)


def test_auto_detects_isaac_lab_from_layout_without_attrs(tmp_dir, test_session):
    path = tmp_dir / "isaac.hdf5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data/demo_0/actions", data=np.ones((3, 2)))
        f.create_dataset("data/demo_0/states/rigid_object/cube", data=np.ones((3, 2)))
    assert _one(path, test_session).profile == "isaac_lab"


def test_generic_root_episode(h5_dir, test_session):
    ep = _one(h5_dir / "generic.H5", test_session, profile="generic")
    assert ep.group_path == "/"
    assert ep.dataset_keys() == [
        "episodes/ep_1/signal",
        "episodes/ep_10/signal",
        "episodes/ep_2/signal",
        "meta/scale",
    ]
    assert ep.attrs == {"gains": [0.5, 1.5], "origin": "lab"}
    assert ep.num_steps == 4


@pytest.mark.parametrize("group", ["/episodes", "episodes", "episodes/"])
@pytest.mark.parametrize("profile", ["generic", "auto"])
def test_generic_episode_group(h5_dir, test_session, group, profile):
    eps = _episodes(
        (h5_dir / "generic.H5").as_uri(),
        test_session,
        profile=profile,
        episode_group=group,
    )
    by_group = {ep.group_path: ep for ep in eps}
    assert set(by_group) == {"/episodes/ep_1", "/episodes/ep_2", "/episodes/ep_10"}
    ep = by_group["/episodes/ep_10"]
    assert _rel(ep.uid, h5_dir) == "generic.H5::episodes/ep_10"
    assert ep.profile == "generic"
    assert ep.num_steps == 2
    assert ep.dataset_keys() == ["signal"]
    assert ep.attrs["success"] is False
    assert ep.attrs["origin"] == "lab"
    np.testing.assert_array_equal(ep.read_dataset("signal"), [0, 1])


def test_generic_episode_group_order(h5_dir):
    file = File(source=h5_dir.as_uri(), path="generic.H5")
    eps = hdf5_lib.read_episodes(file, "generic", "/episodes")
    assert [ep.group_path for ep in eps] == [
        "/episodes/ep_1",
        "/episodes/ep_2",
        "/episodes/ep_10",
    ]


def test_generic_episode_group_with_only_datasets(h5_dir, test_session):
    ep = _one(
        h5_dir / "generic.H5",
        test_session,
        profile="generic",
        episode_group="/episodes/ep_2",
    )
    assert (_rel(ep.uid, h5_dir), ep.group_path, ep.num_steps) == (
        "generic.H5::episodes/ep_2",
        "/episodes/ep_2",
        3,
    )


def test_length_mismatch_is_reported(tmp_dir, test_session):
    path = tmp_dir / "aloha.h5"
    _write_aloha(path)
    with h5py.File(path, "a") as f:
        f.create_dataset("observations/effort", data=np.zeros((N - 1, 14)))
    ep = _one(path, test_session)
    assert ep.num_steps == N
    assert ep.issues == [
        f"length_mismatch: observations/effort has {N - 1} steps, expected {N}"
    ]


@pytest.fixture
def slicing_episode(tmp_dir, test_session):
    path = tmp_dir / "slice.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("action", data=np.arange(20).reshape(10, 2))
        f.create_dataset("observations/qpos", data=np.arange(10.0))
        f.create_dataset("scalar", data=7)
        f.create_dataset("label", data="pick")
        f.create_group("observations/images")
    return _one(path, test_session)


def test_read_dataset_slices(slicing_episode):
    ep = slicing_episode
    full = np.arange(20).reshape(10, 2)
    np.testing.assert_array_equal(ep.read_dataset("action"), full)
    np.testing.assert_array_equal(ep.read_dataset("action", start=2, stop=5), full[2:5])
    np.testing.assert_array_equal(ep.read_dataset("action", step=2), full[::2])
    np.testing.assert_array_equal(
        ep.read_dataset("action", start=1, stop=9, step=3), full[1:9:3]
    )
    np.testing.assert_array_equal(ep.read_dataset("action", stop=3), full[:3])
    np.testing.assert_array_equal(ep.read_dataset("action", start=-2), full[-2:])
    assert ep.read_dataset("action", start=5, stop=2).shape == (0, 2)
    np.testing.assert_array_equal(
        ep.read_dataset("/observations/qpos", start=8), [8.0, 9.0]
    )


def test_read_dataset_scalar(slicing_episode):
    ep = slicing_episode
    value = ep.read_dataset("scalar")
    assert isinstance(value, np.ndarray)
    assert value.shape == ()
    assert value == 7
    assert ep.read_dataset("label") == b"pick"
    with pytest.raises(ValueError, match="scalar"):
        ep.read_dataset("scalar", start=0)
    assert ep.get_dataset_meta("scalar").shape == []


def test_read_dataset_empty_dataspace(tmp_dir, test_session):
    path = tmp_dir / "empty.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("action", data=np.arange(4))
        f.create_dataset("nothing", data=h5py.Empty("float32"))
    ep = _one(path, test_session)
    assert ep.get_dataset_meta("nothing").shape == []
    value = ep.read_dataset("nothing")
    assert isinstance(value, np.ndarray)
    assert value.shape == (0,)
    assert value.dtype == np.float32
    for kwargs in ({"start": 0}, {"stop": 1}, {"step": 1}):
        with pytest.raises(ValueError, match="empty HDF5 dataset"):
            ep.read_dataset("nothing", **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start": True},
        {"stop": False},
        {"step": True},
        {"start": 1.0},
        {"stop": "3"},
        {"step": np.bool_(True)},
        {"start": slice(0, 1)},
    ],
)
def test_read_dataset_rejects_non_int_slice_args(slicing_episode, kwargs):
    with pytest.raises(TypeError, match="must be an int or None"):
        slicing_episode.read_dataset("action", **kwargs)


@pytest.mark.parametrize("step", [0, -1, np.int64(-2)])
def test_read_dataset_rejects_non_positive_step(slicing_episode, step):
    with pytest.raises(ValueError, match="step must be a positive integer"):
        slicing_episode.read_dataset("action", step=step)


def test_read_dataset_accepts_numpy_integer_slice_args(slicing_episode):
    np.testing.assert_array_equal(
        slicing_episode.read_dataset(
            "action", start=np.int64(1), stop=np.int32(7), step=np.uint8(3)
        ),
        np.arange(20).reshape(10, 2)[1:7:3],
    )


@pytest.mark.parametrize(
    "group_path,expected",
    [
        ("/data/demo_1", (3, 7)),
        ("data/demo_1", (3, 7)),
        ("data/demo_1/", (3, 7)),
        ("//data//demo_1", (3, 7)),
    ],
)
def test_read_dataset_normalizes_group_path(h5_dir, group_path, expected):
    file = File(source=h5_dir.as_uri(), path="robomimic.HDF5")
    ep = Hdf5Episode(uid="x", file=file, group_path=group_path)
    assert ep.read_dataset("actions").shape == expected


def test_read_dataset_empty_group_path_is_root(h5_dir):
    file = File(source=h5_dir.as_uri(), path="aloha.hdf5")
    ep = Hdf5Episode(uid="x", file=file, group_path="")
    assert ep.read_dataset("action", stop=1).shape == (1, 14)


@pytest.mark.parametrize(
    "group_path", ["/data/demo_99", "/data/demo_1/actions", "missing"]
)
def test_read_dataset_missing_or_non_group_episode(h5_dir, group_path):
    file = File(source=h5_dir.as_uri(), path="robomimic.HDF5")
    ep = Hdf5Episode(uid="x", file=file, group_path=group_path)
    with pytest.raises(KeyError, match="HDF5 episode group"):
        ep.read_dataset("actions")


def test_read_dataset_rejects_invalid_group_path(h5_dir):
    file = File(source=h5_dir.as_uri(), path="robomimic.HDF5")
    ep = Hdf5Episode(uid="x", file=file, group_path="/data/../data/demo_0")
    with pytest.raises(ValueError, match="Invalid HDF5 group path"):
        ep.read_dataset("actions")


@pytest.mark.parametrize(
    "key", ["missing", "observations", "observations/images", "", "/", "a//b"]
)
def test_read_dataset_missing_key(slicing_episode, key):
    with pytest.raises(KeyError):
        slicing_episode.read_dataset(key)


@pytest.mark.parametrize(
    "key", ["..", "../demo_1/actions", "observations/../action", "./action"]
)
def test_read_dataset_rejects_path_traversal(slicing_episode, key):
    with pytest.raises(ValueError, match="Invalid HDF5 dataset key"):
        slicing_episode.read_dataset(key)


def test_read_dataset_stays_inside_episode_group(h5_dir, test_session):
    eps = _episodes((h5_dir / "robomimic.HDF5").as_uri(), test_session)
    ep = next(ep for ep in eps if ep.group_path == "/data/demo_1")
    assert ep.read_dataset("/actions").shape == (3, 7)
    with pytest.raises(KeyError):
        ep.read_dataset("/data/demo_0/actions")


def test_read_dataset_through_stream_when_no_local_path(
    h5_dir, test_session, monkeypatch
):
    ep = _one(h5_dir / "aloha.hdf5", test_session)
    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    np.testing.assert_array_equal(
        ep.read_dataset("observations/qpos", start=1, stop=3),
        (np.arange(N * 14).reshape(N, 14) * 1.0)[1:3],
    )
    streamed = dc.read_hdf5((h5_dir / "robomimic.HDF5").as_uri(), session=test_session)
    assert sorted(streamed.to_values("episode.num_steps")) == [3, 4, 5]


def test_read_dataset_closes_file(h5_dir, test_session):
    ep = _one(h5_dir / "aloha.hdf5", test_session)
    ep.read_dataset("action", start=0, stop=2)
    assert h5py.h5f.get_obj_count(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE) == 0


@pytest.fixture
def broken_dir(tmp_dir):
    root = tmp_dir / "broken"
    root.mkdir()
    _write_aloha(root / "good.hdf5")
    (root / "garbage.h5").write_bytes(b"not an hdf5 file" * 64)
    _write_aloha(root / "truncated.h5", n=200)
    data = (root / "truncated.h5").read_bytes()
    (root / "truncated.h5").write_bytes(data[: len(data) // 3])
    return root


def test_corrupt_files_raise(broken_dir, test_session):
    with pytest.raises(FileError, match="cannot read HDF5 file"):
        dc.read_hdf5(broken_dir.as_uri(), session=test_session).to_values("episode")


def test_corrupt_files_skip(broken_dir, test_session, caplog):
    with caplog.at_level(logging.WARNING, logger="datachain"):
        eps = _episodes(broken_dir.as_uri(), test_session, missing="skip")
    assert [_rel(ep.uid, broken_dir) for ep in eps] == ["good.hdf5"]
    assert "garbage.h5" in caplog.text
    assert "truncated.h5" in caplog.text


def test_corrupt_files_keep(broken_dir, test_session):
    eps = _episodes(broken_dir.as_uri(), test_session, missing="keep")
    assert [_rel(ep.uid, broken_dir) for ep in eps] == [
        "garbage.h5",
        "good.hdf5",
        "truncated.h5",
    ]
    for bad in (eps[0], eps[2]):
        assert bad.group_path == "/"
        assert bad.profile == "auto"
        assert bad.num_steps is None
        assert bad.datasets == []
        assert bad.attrs == {}
        assert len(bad.issues) == 1
        assert bad.issues[0].startswith("corrupt_hdf5: cannot read HDF5 file")
    assert eps[1].num_steps == N
    with pytest.raises(FileError):
        eps[0].read_dataset("action")


def test_missing_episode_group(h5_dir, test_session, caplog):
    uri = (h5_dir / "aloha.hdf5").as_uri()
    with pytest.raises(FileError, match="missing HDF5 group '/episodes'"):
        _episodes(uri, test_session, episode_group="/episodes")
    with caplog.at_level(logging.WARNING, logger="datachain"):
        assert (
            _episodes(uri, test_session, episode_group="episodes", missing="skip") == []
        )
    assert "missing HDF5 group" in caplog.text
    (ep,) = _episodes(uri, test_session, episode_group="/episodes", missing="keep")
    assert (_rel(ep.uid, h5_dir), ep.profile, ep.datasets, ep.num_steps) == (
        "aloha.hdf5",
        "generic",
        [],
        None,
    )
    assert ep.issues == ["missing_group: missing HDF5 group '/episodes'"]


def test_explicit_container_profile_without_data_group(h5_dir, test_session):
    uri = (h5_dir / "aloha.hdf5").as_uri()
    with pytest.raises(FileError, match="missing HDF5 group '/data'"):
        _episodes(uri, test_session, profile="robomimic")
    (ep,) = _episodes(uri, test_session, profile="isaac_lab", missing="keep")
    assert ep.profile == "isaac_lab"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
@pytest.mark.filterwarnings("ignore:This process .* use of fork:DeprecationWarning")
def test_read_dataset_in_forked_child(h5_dir, test_session):
    eps = _episodes((h5_dir / "robomimic.HDF5").as_uri(), test_session)
    ep = next(ep for ep in eps if ep.group_path == "/data/demo_10")
    expected = np.arange(28.0).reshape(4, 7)[1:3]
    np.testing.assert_array_equal(ep.read_dataset("actions", 1, 3), expected)

    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover
        code = 1
        try:
            os.close(read_fd)
            data = ep.read_dataset("actions", 1, 3)
            other = eps[0].read_dataset("obs/agentview_image", stop=1)
            if np.array_equal(data, expected) and other.shape == (1, 8, 8, 3):
                os.write(write_fd, data.tobytes())
                code = 0
        finally:
            os._exit(code)
    os.close(write_fd)
    with os.fdopen(read_fd, "rb") as fh:
        payload = fh.read()
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    np.testing.assert_array_equal(
        np.frombuffer(payload, dtype=expected.dtype).reshape(expected.shape), expected
    )
    np.testing.assert_array_equal(ep.read_dataset("actions", 1, 3), expected)


def test_parallel_read_hdf5(h5_dir, test_session_tmpfile):
    chain = dc.read_hdf5(h5_dir.as_uri(), session=test_session_tmpfile).settings(
        parallel=2
    )
    steps = chain.map(
        rows=lambda episode: int(
            episode.read_dataset(episode.dataset_keys()[0]).shape[0]
        ),
        output=int,
    )
    assert sorted(steps.to_values("rows")) == sorted(
        steps.to_values("episode.num_steps")
    )


def test_missing_h5py_raises_actionable_error(h5_dir, test_session, monkeypatch):
    ep = _one(h5_dir / "aloha.hdf5", test_session)
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match=r"pip install 'datachain\[hdf5\]'"):
        ep.read_dataset("action")
    with pytest.raises(ImportError, match=r"datachain\[hdf5\]"):
        hdf5_lib.read_episodes(ep.file)


def test_import_does_not_require_h5py():
    code = (
        "import sys\n"
        "sys.modules['h5py'] = None\n"
        "import datachain as dc\n"
        "from datachain.lib.hdf5 import Hdf5DatasetMeta, Hdf5Episode\n"
        "assert dc.Hdf5Episode is Hdf5Episode\n"
        "assert not hasattr(dc, 'Hdf5DatasetMeta')\n"
        "assert Hdf5DatasetMeta is not None\n"
        "assert callable(dc.read_hdf5)\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_filter_save_and_reload(h5_dir, test_session):
    (
        dc.read_hdf5(h5_dir.as_uri(), session=test_session)
        .filter(dc.C("episode.profile") == "robomimic")
        .filter(dc.C("episode.num_steps") >= 4)
        .save("hdf5_episodes")
    )
    chain = dc.read_dataset("hdf5_episodes", session=test_session)
    assert chain.signals_schema.values["episode"] is Hdf5Episode
    eps = list(chain.order_by("episode.uid").to_values("episode"))
    assert [_rel(ep.uid, h5_dir) for ep in eps] == [
        "robomimic.HDF5::data/demo_0",
        "robomimic.HDF5::data/demo_10",
    ]
    ep = eps[1]
    assert isinstance(ep.datasets[0], Hdf5DatasetMeta)
    assert ep.get_dataset_meta("obs/agentview_image").shape == [4, 8, 8, 3]
    assert ep.attrs["num_samples"] == 4
    assert ep.attrs["total"] == 12
    assert json.loads(ep.attrs["env_args"])["env_name"] == "Lift"
    np.testing.assert_array_equal(
        ep.read_dataset("actions", start=2, stop=4),
        np.arange(28).reshape(4, 7)[2:4],
    )


def test_profile_literal_validation(h5_dir):
    from pydantic import ValidationError

    file = File(source=h5_dir.as_uri(), path="aloha.hdf5")
    for profile in hdf5_lib.HDF5_PROFILES:
        ep = Hdf5Episode(uid="x", file=file, profile=profile)
        assert ep.profile == profile
    with pytest.raises(ValidationError):
        Hdf5Episode(uid="x", file=file, profile="invalid")  # type: ignore[arg-type]


def test_custom_column(h5_dir, test_session):
    chain = dc.read_hdf5(
        (h5_dir / "aloha.hdf5").as_uri(), column="ep", session=test_session
    )
    assert "episode" not in chain.signals_schema.values
    assert chain.signals_schema.values["ep"] is Hdf5Episode
    assert chain.to_values("ep.num_steps") == [N]


def test_read_hdf5_accepts_path_list(h5_dir, test_session):
    eps = _episodes([h5_dir / "aloha.hdf5", str(h5_dir / "isaac.h5")], test_session)
    assert [_rel(ep.uid, h5_dir) for ep in eps] == [
        "aloha.hdf5",
        "isaac.h5::data/demo_0",
        "isaac.h5::data/demo_1",
    ]


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"profile": "lerobot"}, ValueError),
        ({"missing": "ignore"}, ValueError),
        ({"profile": "aloha", "episode_group": "/episodes"}, ValueError),
        ({"episode_group": "../up"}, ValueError),
        ({"column": ""}, ValueError),
        ({"versions": "all"}, ValueError),
        ({"path": []}, ValueError),
        ({"path": b"/tmp"}, TypeError),
        ({"path": [b"/tmp"]}, TypeError),
    ],
)
def test_read_hdf5_validates_arguments(h5_dir, kwargs, error):
    kwargs = {"path": h5_dir.as_uri(), **kwargs}
    with pytest.raises(error):
        dc.read_hdf5(**kwargs)


def test_delta_processes_only_new_files(tmp_dir, test_session, mocker):
    root = tmp_dir / "delta"
    root.mkdir()
    _write_aloha(root / "one.h5")

    def save(**kwargs):
        return dc.read_hdf5(
            root.as_uri(), update=True, delta=True, session=test_session, **kwargs
        ).save("hdf5_delta")

    first = save()
    assert [_rel(u, root) for u in first.to_values("episode.uid")] == ["one.h5"]
    scan = mocker.spy(hdf5_lib, "read_episodes")
    assert save().version == first.version
    scan.assert_not_called()

    _write_aloha(root / "two.h5", n=3)
    second = save()
    assert sorted(_rel(u, root) for u in second.to_values("episode.uid")) == [
        "one.h5",
        "two.h5",
    ]
    assert scan.call_count == 1

    regenerated = save(profile="generic")
    assert scan.call_count == 3
    assert sorted(regenerated.to_values("episode.profile")) == ["generic", "generic"]


def test_delta_recomputes_when_column_changes(tmp_dir, test_session, mocker):
    root = tmp_dir / "delta"
    root.mkdir()
    _write_aloha(root / "one.h5")
    _write_aloha(root / "two.h5", n=3)

    def save(**kwargs):
        return dc.read_hdf5(
            root.as_uri(), update=True, delta=True, session=test_session, **kwargs
        ).save("hdf5_delta_column")

    first = save()
    assert sorted(_rel(u, root) for u in first.to_values("episode.uid")) == [
        "one.h5",
        "two.h5",
    ]
    scan = mocker.spy(hdf5_lib, "read_episodes")
    assert save().version == first.version
    scan.assert_not_called()

    renamed = save(column="ep")
    assert scan.call_count == 2
    assert "episode" not in renamed.signals_schema.values
    assert sorted(_rel(u, root) for u in renamed.to_values("ep.uid")) == [
        "one.h5",
        "two.h5",
    ]


def test_attrs_converts_numpy_types():
    value = hdf5_lib._jsonable(
        {
            "i": np.int64(3),
            "f": np.float32(0.5),
            "b": np.bool_(True),
            "s": np.bytes_(b"x"),
            "arr": np.array([[1, 2], [3, 4]], dtype="int16"),
            "strs": np.array([b"a", b"b"]),
            "nan": float("nan"),
            "nested": (b"y", [np.uint8(1)]),
        }
    )
    assert json.loads(json.dumps(value, allow_nan=False)) == {
        "i": 3,
        "f": 0.5,
        "b": True,
        "s": "x",
        "arr": [[1, 2], [3, 4]],
        "strs": ["a", "b"],
        "nan": "nan",
        "nested": ["y", [1]],
    }


def test_open_hdf5_reads_local_file_without_catalog(h5_dir):
    file = File(source=h5_dir.as_uri(), path="aloha.hdf5")
    with hdf5_lib._open_hdf5(file) as (h5f, at_source):
        assert at_source
        assert h5f.mode == "r"
        assert h5f["action"].shape == (N, 14)
    episode = Hdf5Episode(uid=file.path, file=file)
    assert episode.read_dataset("action", stop=1).shape == (1, 14)


def _rewrite_aloha(path, n):
    """Replace ``path`` with different contents and a later mtime."""
    mtime = path.stat().st_mtime
    _write_aloha(path, n=n)
    os.utime(path, (mtime + 10, mtime + 10))


def test_read_dataset_rejects_changed_local_file(tmp_dir, test_session):
    root = tmp_dir / "changed"
    root.mkdir()
    _write_aloha(root / "ep.h5")
    ep = _one(root / "ep.h5", test_session)
    assert ep.file._catalog is not None
    _rewrite_aloha(root / "ep.h5", n=2)
    with pytest.raises(FileChangedError):
        ep.read_dataset("action")


def test_read_dataset_prefers_cached_copy(tmp_dir, test_session):
    root = tmp_dir / "cached"
    root.mkdir()
    _write_aloha(root / "ep.h5")
    ep = _one(root / "ep.h5", test_session)
    ep.file.ensure_cached()
    assert ep.file.get_local_path()
    _rewrite_aloha(root / "ep.h5", n=2)
    assert ep.read_dataset("action").shape == (N, 14)


@pytest.fixture
def vds_dir(tmp_dir):
    root = tmp_dir / "vds"
    root.mkdir()
    with h5py.File(root / "backing.bin", "w") as f:
        f.create_dataset("values", data=np.arange(1, 6))
    external = h5py.VirtualLayout(shape=(5,), dtype="i8")
    external[:] = h5py.VirtualSource("backing.bin", "values", shape=(5,))
    internal = h5py.VirtualLayout(shape=(3,), dtype="i8")
    internal[:] = h5py.VirtualSource(".", "raw", shape=(3,))
    with h5py.File(root / "vds.h5", "w") as f:
        f.create_dataset("raw", data=np.arange(3))
        f.create_virtual_dataset("action", external, fillvalue=-1)
        f.create_virtual_dataset("internal", internal, fillvalue=-1)
    return root


def test_external_virtual_dataset_reads_at_original_path(vds_dir, test_session):
    ep = _one(vds_dir / "vds.h5", test_session)
    np.testing.assert_array_equal(ep.read_dataset("action"), [1, 2, 3, 4, 5])


def test_external_virtual_dataset_through_stream_raises(
    vds_dir, test_session, monkeypatch
):
    ep = _one(vds_dir / "vds.h5", test_session)
    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    with pytest.raises(FileError, match="virtual HDF5 dataset 'action'"):
        ep.read_dataset("action")
    np.testing.assert_array_equal(ep.read_dataset("internal"), [0, 1, 2])


def test_external_virtual_dataset_through_cache_copy_raises(vds_dir, test_session):
    ep = _one(vds_dir / "vds.h5", test_session)
    ep.file.ensure_cached()
    with pytest.raises(FileError, match="relocated cache copy"):
        ep.read_dataset("action")
    np.testing.assert_array_equal(ep.read_dataset("internal"), [0, 1, 2])


def test_group_names_keep_whitespace(tmp_dir, test_session):
    path = tmp_dir / "ws.hdf5"
    _write_robomimic(path, demos=(("demo_0", 4), ("demo_0 ", 1)))
    eps = _episodes(path.as_uri(), test_session)
    by_group = {ep.group_path: ep for ep in eps}
    assert set(by_group) == {"/data/demo_0", "/data/demo_0 "}
    assert by_group["/data/demo_0 "].num_steps == 1
    assert by_group["/data/demo_0 "].read_dataset("actions").shape == (1, 7)
    assert by_group["/data/demo_0"].read_dataset("actions").shape == (4, 7)
    assert hdf5_lib._normalize_group(" a /b ") == "/ a /b "


def test_dataset_links_are_listed(tmp_dir, test_session):
    path = tmp_dir / "links.hdf5"
    _write_robomimic(path, demos=(("demo_0", 3),))
    with h5py.File(path, "a") as f:
        f.create_dataset("raw/actions", data=np.zeros((5, 2)))
        demo = f["data/demo_0"]
        demo.create_dataset("aaa", data=np.zeros(2))
        demo["rewards_alias"] = h5py.SoftLink("/data/demo_0/rewards")
        demo["dones_hard"] = demo["dones"]
        demo["obs/up"] = h5py.SoftLink("/data/demo_0")  # group cycle
        demo["obs/self"] = demo["obs"]  # hard-link group cycle
        del demo["actions"]
        demo["actions"] = h5py.SoftLink("/raw/actions")
        del demo.attrs["num_samples"]
        _add_dangling_links(demo, tmp_dir / "missing.h5")
    ep = _one(path, test_session)
    assert ep.dataset_keys() == [
        "aaa",
        "actions",
        "dones",
        "dones_hard",
        "next_obs/agentview_image",
        "obs/agentview_image",
        "rewards",
        "rewards_alias",
    ]
    assert ep.get_dataset_meta("rewards_alias").shape == [3]
    assert ep.get_dataset_meta("actions").shape == [5, 2]
    assert ep.num_steps == 5
    np.testing.assert_array_equal(ep.read_dataset("rewards_alias"), np.zeros(3))


@pytest.mark.parametrize("missing", ["raise", "keep", "skip"])
def test_unsupported_dtype_is_recorded(tmp_dir, test_session, missing):
    path = tmp_dir / "dtype.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("action", data=np.arange(3))
        space = h5py.h5s.create_simple((3,))
        h5py.h5d.create(f.id, b"stamp", h5py.h5t.UNIX_D32LE, space)
        with pytest.raises(TypeError):
            _ = f["stamp"].dtype
    ep = _one(path, test_session, missing=missing)
    assert ep.get_dataset_meta("stamp") == Hdf5DatasetMeta(
        path="stamp", shape=[3], dtype="unknown"
    )
    assert len(ep.issues) == 1
    assert ep.issues[0].startswith("unsupported_dtype: stamp: ")
    assert ep.num_steps == 3
    np.testing.assert_array_equal(ep.read_dataset("action"), [0, 1, 2])


def test_episode_uids_are_unique_across_sources(tmp_dir, test_session):
    dirs = [tmp_dir / "dir_a", tmp_dir / "dir_b"]
    for d in dirs:
        d.mkdir()
        _write_aloha(d / "ep.h5")
        _write_robomimic(d / "rm.hdf5", demos=(("demo_0", 2),))
        (d / "bad.h5").write_bytes(b"not hdf5")
    eps = _episodes([d.as_uri() for d in dirs], test_session, missing="keep")
    uids = [ep.uid for ep in eps]
    assert len(set(uids)) == len(uids) == 6
    assert uids == sorted(
        f"{d.as_uri()}/{rel}"
        for d in dirs
        for rel in ("bad.h5", "ep.h5", "rm.hdf5::data/demo_0")
    )


@pytest.mark.parametrize(
    "source,path,group_path,uid",
    [
        ("s3://one", "episode.h5", "/", "s3://one/episode.h5"),
        ("s3://two/", "episode.h5", "/", "s3://two/episode.h5"),
        ("s3://one", "episode.h5", "/data/demo_0", "s3://one/episode.h5::data/demo_0"),
        ("file:///", "tmp/a.h5", "/", "file:///tmp/a.h5"),
        ("", "episode.h5", "/", "episode.h5"),
        ("", "episode.h5", "/data/demo_0", "episode.h5::data/demo_0"),
    ],
)
def test_episode_uid(source, path, group_path, uid):
    file = File(source=source, path=path)
    assert hdf5_lib._episode_uid(file, group_path) == uid


def test_profile_detection_checks_every_episode(tmp_dir, test_session):
    path = tmp_dir / "late.hdf5"
    with h5py.File(path, "w") as f:
        for i in range(9):
            f.create_dataset(f"data/demo_{i}/actions", data=np.ones((2, 2)))
        f.create_dataset("data/demo_8/initial_state/robot", data=np.zeros((1, 3)))
    eps = _episodes(path.as_uri(), test_session)
    assert [ep.profile for ep in eps] == ["isaac_lab"] * 9

    path = tmp_dir / "custom.hdf5"
    with h5py.File(path, "w") as f:
        for i in range(8):
            f.create_group(f"data/run_{i}")
        f.create_dataset("data/run_8/actions", data=np.ones((2, 2)))
    eps = _episodes(path.as_uri(), test_session)
    assert [ep.profile for ep in eps] == ["robomimic"] * 9


def test_dangling_link_does_not_select_profile(tmp_dir, test_session):
    path = tmp_dir / "rm.hdf5"
    _write_robomimic(path, demos=(("demo_0", 2),))
    with h5py.File(path, "a") as f:
        f["data/demo_0/initial_state"] = h5py.SoftLink("/does/not/exist")
        f["data/demo_0/states/articulation"] = h5py.ExternalLink(
            str(tmp_dir / "missing.h5"), "/x"
        )
    assert _one(path, test_session).profile == "robomimic"


def test_stream_opens_text_file_in_binary_mode(h5_dir, test_session, monkeypatch):
    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    file = TextFile(source=h5_dir.as_uri(), path="aloha.hdf5")
    file._set_stream(test_session.catalog)
    (ep,) = hdf5_lib.read_episodes(file)
    assert ep.num_steps == N
    assert ep.read_dataset("action", stop=1).shape == (1, 14)
    chain = dc.read_hdf5(
        (h5_dir / "aloha.hdf5").as_uri(), type="text", session=test_session
    )
    assert chain.to_values("episode.num_steps") == [N]


def test_attrs_converts_extended_precision():
    value = hdf5_lib._jsonable({"x": np.longdouble(1.5), "y": [np.longdouble(2)]})
    assert json.loads(json.dumps(value, allow_nan=False)) == value
    assert float(value["x"]) == 1.5
    assert float(value["y"][0]) == 2


def test_nul_in_paths_is_rejected(slicing_episode, h5_dir):
    with pytest.raises(ValueError, match="Invalid HDF5 dataset key"):
        slicing_episode.read_dataset("action\x00typo")
    file = File(source=h5_dir.as_uri(), path="robomimic.HDF5")
    ep = Hdf5Episode(uid="x", file=file, group_path="/data/demo_0\x00x")
    with pytest.raises(ValueError, match="Invalid HDF5 group path"):
        ep.read_dataset("actions")
    with pytest.raises(ValueError, match="Invalid HDF5 group path"):
        dc.read_hdf5(h5_dir.as_uri(), episode_group="/episodes\x00x")


@pytest.mark.parametrize("key", ["action", "actions", "qpos", "observations/qpos"])
def test_generic_num_steps_prefers_canonical_step_keys(tmp_dir, test_session, key):
    path = tmp_dir / "calib_and_traj.h5"
    with h5py.File(path, "w") as f:
        # Alphabetically earlier non-trajectory calibration matrix.
        f.create_dataset("a_camera_intrinsics", data=np.eye(3))
        f.create_dataset(key, data=np.zeros((25, 7)))
    ep = _one(path, test_session, profile="generic")
    assert ep.num_steps == 25


# --- Regression tests: streamed ExternalLink (P0 #1) ---


@pytest.fixture
def external_link_dir(tmp_dir):
    root = tmp_dir / "ext_links"
    root.mkdir()
    with h5py.File(root / "ep1.h5", "w") as f:
        f.create_dataset("action", data=np.full((4, 2), 111.0))
        f.create_dataset("g/val", data=np.full((4,), 222.0))
    with h5py.File(root / "index.h5", "w") as f:
        f.create_dataset("action", data=np.full((6, 2), 999.0))
        f["other"] = h5py.ExternalLink("ep1.h5", "/action")
        f["missing_ext"] = h5py.ExternalLink("nonexistent.h5", "/action")
        f["root_ext"] = h5py.ExternalLink("ep1.h5", "/")
        f["ext_group"] = h5py.ExternalLink("ep1.h5", "/g")
        f["soft_to_ext"] = h5py.SoftLink("/other")
        f["soft_via_ext"] = h5py.SoftLink("/ext_group/val")
        f["cycle_a"] = h5py.SoftLink("/cycle_b")
        f["cycle_b"] = h5py.SoftLink("/cycle_a")
    return root


def test_streamed_external_links_blocked_and_recorded(
    external_link_dir, test_session, monkeypatch
):
    # Through a stream (at_source=False), external links must NOT resolve back
    # into index.h5 (999s) or recurse on ExternalLink(..., "/").
    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    ep = _one(external_link_dir / "index.h5", test_session)
    assert ep.dataset_keys() == ["action"]
    assert ep.num_steps == 6
    np.testing.assert_array_equal(ep.read_dataset("action"), np.full((6, 2), 999.0))

    issue_prefixes = {issue.split(": ", 2)[1] for issue in ep.issues}
    assert {
        "other",
        "missing_ext",
        "root_ext",
        "ext_group",
        "soft_to_ext",
        "soft_via_ext",
    }.issubset(issue_prefixes)
    assert all(issue.startswith("external_link: ") for issue in ep.issues)

    for key in (
        "other",
        "missing_ext",
        "root_ext/action",
        "ext_group/val",
        "soft_to_ext",
        "soft_via_ext",
    ):
        with pytest.raises(FileError, match="external HDF5 link"):
            ep.read_dataset(key)

    # Cyclic soft links do not hang or crash.
    with pytest.raises(KeyError):
        ep.read_dataset("cycle_a")


def test_local_external_link_resolves_at_source(external_link_dir, test_session):
    local_ep = _one(external_link_dir / "index.h5", test_session)
    np.testing.assert_array_equal(
        local_ep.read_dataset("other"), np.full((4, 2), 111.0)
    )


def test_cached_copy_external_link_raises_file_error(external_link_dir, test_session):
    ep = _one(external_link_dir / "index.h5", test_session)
    ep.file.ensure_cached()
    with pytest.raises(FileError, match="external HDF5 link"):
        ep.read_dataset("other")


# --- Regression tests: bounded remote reads & block_size (P1 #1) ---


def test_streamed_open_passes_zero_block_size_and_bounds_bytes(
    tmp_dir, test_session, monkeypatch
):
    import io
    from contextlib import contextmanager

    path = tmp_dir / "multi_demo.h5"
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        for i in range(30):
            g = data.create_group(f"demo_{i}")
            g.create_dataset("actions", data=np.ones((20, 7), dtype="float32"))
            g.create_dataset(
                "obs/img",
                data=np.zeros((8, 64, 64, 3), dtype="uint8"),
                chunks=(1, 64, 64, 3),
            )

    raw_bytes = path.read_bytes()
    file_size = len(raw_bytes)
    assert file_size > 2_000_000

    seen_block_sizes: list[int | None] = []
    stats = {"reads": 0, "bytes": 0}

    class _CountingBytesIO(io.BytesIO):
        def read(self, size=-1):
            chunk = super().read(size)
            stats["reads"] += 1
            stats["bytes"] += len(chunk)
            return chunk

    @contextmanager
    def _fake_open(self, mode="rb", *, block_size=None, **kwargs):
        assert mode == "rb"
        seen_block_sizes.append(block_size)
        buf = _CountingBytesIO(raw_bytes)
        try:
            yield buf
        finally:
            buf.close()

    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    monkeypatch.setattr(File, "open", _fake_open)

    file = File(source=tmp_dir.as_uri(), path="multi_demo.h5")
    eps = hdf5_lib.read_episodes(file)
    assert len(eps) == 30
    assert seen_block_sizes == [0]
    # Metadata scan must not amplify reads beyond file size (let alone 50 MiB/seek).
    assert stats["bytes"] < file_size

    stats["reads"] = 0
    stats["bytes"] = 0
    arr = eps[15].read_dataset("obs/img", start=0, stop=2)
    assert arr.shape == (2, 64, 64, 3)
    assert seen_block_sizes == [0, 0]
    # Reading 2 small frames (~24 KiB) should fetch far less than 1 MiB.
    assert stats["bytes"] < 1024 * 1024


# --- Regression tests: transient/auth/stale errors propagate (P1 #2) ---


@pytest.mark.parametrize("missing", ["raise", "skip", "keep"])
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda f: PermissionError("access denied"),
        lambda f: TimeoutError("read timed out"),
        lambda f: ConnectionResetError("connection reset by peer"),
        lambda f: FileChangedError(f.source, f.path, "etag changed"),
    ],
    ids=["permission", "timeout", "connection_reset", "file_changed"],
)
def test_transient_and_auth_errors_not_masked_by_missing(
    h5_dir, test_session, monkeypatch, missing, exc_factory
):
    from contextlib import contextmanager

    @contextmanager
    def _failing_open(self, mode="rb", **kwargs):
        raise exc_factory(self)
        yield  # pragma: no cover

    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    monkeypatch.setattr(File, "open", _failing_open)

    expected_type = type(exc_factory(File(source="s3://b", path="a.h5")))
    with pytest.raises(expected_type):
        dc.read_hdf5(
            (h5_dir / "aloha.hdf5").as_uri(),
            session=test_session,
            missing=missing,
        ).to_values("episode")


@pytest.mark.parametrize("missing", ["skip", "keep"])
def test_mid_read_connection_error_propagates(
    h5_dir, test_session, monkeypatch, missing
):
    from contextlib import contextmanager

    class _MidReadFailingStream:
        def read(self, size=-1):
            raise ConnectionResetError("reset during read")

        def seek(self, offset, whence=0):
            return 0

        def tell(self):
            return 0

        def readable(self):
            return True

        def seekable(self):
            return True

        def close(self):
            pass

    @contextmanager
    def _failing_stream_open(self, mode="rb", **kwargs):
        yield _MidReadFailingStream()

    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    monkeypatch.setattr(File, "open", _failing_stream_open)

    with pytest.raises(ConnectionResetError, match="reset during read"):
        dc.read_hdf5(
            (h5_dir / "aloha.hdf5").as_uri(),
            session=test_session,
            missing=missing,
        ).to_values("episode")


# --- Regression tests: recursive VDS validation (P0 #1) ---


@pytest.fixture
def indirect_vds_dir(tmp_dir):
    root = tmp_dir / "indirect_vds"
    root.mkdir()
    with h5py.File(root / "other.h5", "w") as f:
        f.create_dataset("raw", data=np.array([11, 22], dtype="i8"))

    vds_ext_link = h5py.VirtualLayout(shape=(2,), dtype="i8")
    vds_ext_link[:] = h5py.VirtualSource(".", "ext_raw", shape=(2,))

    inner_ext = h5py.VirtualLayout(shape=(2,), dtype="i8")
    inner_ext[:] = h5py.VirtualSource("other.h5", "raw", shape=(2,))

    nested_vds = h5py.VirtualLayout(shape=(2,), dtype="i8")
    nested_vds[:] = h5py.VirtualSource(".", "inner_ext", shape=(2,))

    unresolved_vds = h5py.VirtualLayout(shape=(2,), dtype="i8")
    unresolved_vds[:] = h5py.VirtualSource(".", "does_not_exist", shape=(2,))

    valid_soft_vds = h5py.VirtualLayout(shape=(2,), dtype="i8")
    valid_soft_vds[:] = h5py.VirtualSource(".", "soft_local", shape=(2,))

    with h5py.File(root / "index.h5", "w") as f:
        f.create_dataset("raw", data=np.array([999, 999], dtype="i8"))
        f["ext_raw"] = h5py.ExternalLink("other.h5", "/raw")
        f["soft_local"] = h5py.SoftLink("/raw")
        f.create_virtual_dataset("via_ext_link", vds_ext_link, fillvalue=-1)
        f.create_virtual_dataset("inner_ext", inner_ext, fillvalue=-1)
        f.create_virtual_dataset("nested_ext", nested_vds, fillvalue=-1)
        f.create_virtual_dataset("unresolved", unresolved_vds, fillvalue=-1)
        f.create_virtual_dataset("via_soft_local", valid_soft_vds, fillvalue=-1)
    return root


@pytest.mark.parametrize("key", ["via_ext_link", "nested_ext", "unresolved"])
def test_streamed_indirect_external_vds_raises(
    indirect_vds_dir, test_session, monkeypatch, key
):
    ep = _one(indirect_vds_dir / "index.h5", test_session)
    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    with pytest.raises(FileError, match=f"virtual HDF5 dataset {key!r}"):
        ep.read_dataset(key)
    # Same-file virtual dataset via a local soft link still reads normally.
    np.testing.assert_array_equal(ep.read_dataset("via_soft_local"), [999, 999])


def test_local_indirect_vds_reads_at_source(indirect_vds_dir, test_session):
    ep = _one(indirect_vds_dir / "index.h5", test_session)
    np.testing.assert_array_equal(ep.read_dataset("via_ext_link"), [11, 22])
    np.testing.assert_array_equal(ep.read_dataset("nested_ext"), [11, 22])


# --- Regression tests: s3fs transient errors through HDF5 boundary (P1 #1) ---


@pytest.mark.parametrize("missing", ["raise", "skip", "keep"])
@pytest.mark.parametrize(
    "err_errno,err_msg",
    [
        (hdf5_lib.errno.EBUSY, "SlowDown"),
        (hdf5_lib.errno.EBUSY, "ServiceUnavailable"),
        (hdf5_lib.errno.EIO, "InternalError"),
    ],
    ids=["slow_down", "service_unavailable", "internal_error"],
)
def test_s3fs_transient_errors_during_open_propagate(
    h5_dir, test_session, monkeypatch, missing, err_errno, err_msg
):
    from contextlib import contextmanager

    class _FailOnFirstReadStream:
        def read(self, size=-1):
            raise OSError(err_errno, err_msg)

        def seek(self, offset, whence=0):
            return 0

        def tell(self):
            return 0

        def readable(self):
            return True

        def seekable(self):
            return True

        def close(self):
            pass

    @contextmanager
    def _failing_open(self, mode="rb", **kwargs):
        yield _FailOnFirstReadStream()

    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    monkeypatch.setattr(File, "open", _failing_open)

    with pytest.raises(OSError, match=err_msg) as exc_info:
        dc.read_hdf5(
            (h5_dir / "aloha.hdf5").as_uri(),
            session=test_session,
            missing=missing,
        ).to_values("episode")
    assert exc_info.value.errno == err_errno


@pytest.mark.parametrize("missing", ["raise", "skip", "keep"])
@pytest.mark.parametrize(
    "err_errno,err_msg",
    [
        (hdf5_lib.errno.EBUSY, "SlowDown"),
        (hdf5_lib.errno.EIO, "InternalError"),
    ],
    ids=["slow_down", "internal_error"],
)
def test_s3fs_transient_errors_during_metadata_traversal_propagate(
    tmp_dir, test_session, monkeypatch, missing, err_errno, err_msg
):
    import io
    from contextlib import contextmanager

    # Write a large dataset first, then reopen in append mode so subsequent
    # object headers live beyond page 0; opening succeeds on page 0 and
    # metadata traversal triggers a later page fetch that fails.
    path = tmp_dir / "multi_page.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("pad", data=np.zeros((256 * 1024,), dtype="uint8"))
    with h5py.File(path, "a") as f:
        f.create_dataset("action", data=np.ones((6, 14), dtype="float32"))
        f.create_dataset("observations/qpos", data=np.ones((6, 14), dtype="float32"))
    raw = path.read_bytes()
    assert len(raw) > 2 * hdf5_lib._READ_PAGE_SIZE

    state = {"reads": 0}

    class _FailAfterHeaderStream(io.BytesIO):
        def read(self, size=-1):
            state["reads"] += 1
            if state["reads"] >= 2:
                raise OSError(err_errno, err_msg)
            return super().read(size)

    @contextmanager
    def _failing_mid_traversal_open(self, mode="rb", **kwargs):
        buf = _FailAfterHeaderStream(raw)
        try:
            yield buf
        finally:
            buf.close()

    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    monkeypatch.setattr(File, "open", _failing_mid_traversal_open)

    with pytest.raises(OSError, match=err_msg) as exc_info:
        dc.read_hdf5(
            path.as_uri(),
            session=test_session,
            missing=missing,
        ).to_values("episode")
    assert exc_info.value.errno == err_errno
    assert state["reads"] >= 2


# --- Regression tests: externally linked episode groups (P1 #2) ---


@pytest.fixture
def external_episode_dir(tmp_dir):
    root = tmp_dir / "ext_episodes"
    root.mkdir()
    _write_robomimic(root / "backing.h5", demos=(("demo_0", 4), ("demo_1", 3)))

    # Partial: demo_0 regular, demo_1 external link.
    _write_robomimic(root / "partial.h5", demos=(("demo_0", 5),))
    with h5py.File(root / "partial.h5", "a") as f:
        f["data/demo_1"] = h5py.ExternalLink("backing.h5", "/data/demo_1")

    # All-external with container attrs.
    with h5py.File(root / "all_ext.h5", "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "Lift"})
        data["demo_0"] = h5py.ExternalLink("backing.h5", "/data/demo_0")
        data["demo_1"] = h5py.ExternalLink("backing.h5", "/data/demo_1")

    # All-external without container attrs (only demo_* external links).
    with h5py.File(root / "all_ext_bare.h5", "w") as f:
        data = f.create_group("data")
        data["demo_0"] = h5py.ExternalLink("backing.h5", "/data/demo_0")

    # Entire /data container is an external link.
    with h5py.File(root / "ext_container.h5", "w") as f:
        f["data"] = h5py.ExternalLink("backing.h5", "/data")

    return root


@pytest.mark.parametrize("profile", ["auto", "robomimic"])
def test_streamed_partial_external_episode_group(
    external_episode_dir, test_session, monkeypatch, caplog, profile
):
    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    uri = (external_episode_dir / "partial.h5").as_uri()

    with pytest.raises(FileError, match=r"external HDF5 link '/data/demo_1'"):
        _episodes(uri, test_session, profile=profile, missing="raise")

    kept = _episodes(uri, test_session, profile=profile, missing="keep")
    assert [(ep.group_path, ep.profile, ep.num_steps) for ep in kept] == [
        ("/data/demo_0", "robomimic", 5),
        ("/data/demo_1", "robomimic", None),
    ]
    assert kept[0].issues == []
    assert len(kept[1].issues) == 1
    assert kept[1].issues[0].startswith("external_link: /data/demo_1:")
    assert kept[1].datasets == []
    with pytest.raises(FileError, match="external HDF5 link"):
        kept[1].read_dataset("actions")

    with caplog.at_level(logging.WARNING, logger="datachain"):
        skipped = _episodes(uri, test_session, profile=profile, missing="skip")
    assert [(ep.group_path, ep.num_steps, ep.issues) for ep in skipped] == [
        ("/data/demo_0", 5, [])
    ]
    assert "/data/demo_1" in caplog.text


@pytest.mark.parametrize("filename", ["all_ext.h5", "all_ext_bare.h5"])
@pytest.mark.parametrize("profile", ["auto", "robomimic"])
def test_streamed_all_external_episode_groups(
    external_episode_dir, test_session, monkeypatch, caplog, filename, profile
):
    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    uri = (external_episode_dir / filename).as_uri()

    with pytest.raises(FileError, match=r"external HDF5 link '/data/demo_0'"):
        _episodes(uri, test_session, profile=profile, missing="raise")

    kept = _episodes(uri, test_session, profile=profile, missing="keep")
    expected_groups = (
        ["/data/demo_0", "/data/demo_1"]
        if filename == "all_ext.h5"
        else ["/data/demo_0"]
    )
    assert [ep.group_path for ep in kept] == expected_groups
    assert all(ep.profile == "robomimic" for ep in kept)
    assert all(
        len(ep.issues) == 1
        and ep.issues[0].startswith(f"external_link: {ep.group_path}:")
        for ep in kept
    )

    with caplog.at_level(logging.WARNING, logger="datachain"):
        skipped = _episodes(uri, test_session, profile=profile, missing="skip")
    assert skipped == []
    assert "/data/demo_0" in caplog.text


def test_streamed_external_container_group(
    external_episode_dir, test_session, monkeypatch, caplog
):
    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    uri = (external_episode_dir / "ext_container.h5").as_uri()

    with pytest.raises(FileError, match=r"external HDF5 link '/data'"):
        _episodes(uri, test_session, profile="robomimic", missing="raise")

    (kept,) = _episodes(uri, test_session, profile="robomimic", missing="keep")
    assert kept.profile == "robomimic"
    assert len(kept.issues) == 1
    assert kept.issues[0].startswith("external_link: ")

    with caplog.at_level(logging.WARNING, logger="datachain"):
        assert _episodes(uri, test_session, profile="robomimic", missing="skip") == []
    assert "external_link:" in caplog.text


# --- Regression tests: non-UTF-8 surrogate-escaped attributes (P1 #3) ---


def test_non_utf8_vlen_attr_persists_in_sqlite(tmp_dir, test_session):
    path = tmp_dir / "non_utf8.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("action", data=np.zeros((3, 2)))
        f.attrs.create("bad_vlen", b"a\xff", dtype=h5py.string_dtype("utf-8"))
        f.attrs["bad_fixed"] = np.bytes_(b"b\xfe")

    # Verify h5py returns a surrogate-escaped str for bad_vlen on read.
    with h5py.File(path, "r") as f:
        raw_val = f.attrs["bad_vlen"]
        assert isinstance(raw_val, str)

    dc.read_hdf5(path.as_uri(), session=test_session).save("hdf5_non_utf8_attrs")
    reloaded = dc.read_dataset("hdf5_non_utf8_attrs", session=test_session)
    (ep,) = list(reloaded.to_values("episode"))
    assert ep.attrs["bad_vlen"] == "a\ufffd"
    assert ep.attrs["bad_fixed"] == "b\ufffd"
    assert ep.num_steps == 3


def test_jsonable_sanitizes_surrogates():
    assert hdf5_lib._jsonable("a\udcff") == "a\ufffd"
    assert hdf5_lib._jsonable("ok") == "ok"
    assert hdf5_lib._jsonable("\ud800").encode("utf-8")


# --- Regression tests: P2 polish (SoftLink "./" & LRU cache) ---


def test_soft_link_with_dot_segment_resolves_when_streamed(
    tmp_dir, test_session, monkeypatch
):
    path = tmp_dir / "dot_softlink.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("action", data=np.arange(6).reshape(3, 2))
        f["alias"] = h5py.SoftLink("./action")

    monkeypatch.setattr(hdf5_lib, "_local_path", lambda file: (None, False))
    ep = _one(path, test_session)
    assert ep.dataset_keys() == ["action", "alias"]
    np.testing.assert_array_equal(ep.read_dataset("alias"), np.arange(6).reshape(3, 2))


def test_block_cached_reader_lru_eviction_and_cross_page_read():
    import io

    data = bytes(range(256))
    reads: list[tuple[int, int]] = []

    class _TrackingBytesIO(io.BytesIO):
        def read(self, size=-1):
            pos = self.tell()
            out = super().read(size)
            reads.append((pos, len(out)))
            return out

    with hdf5_lib._BlockCachedReader(
        _TrackingBytesIO(data), page_size=16, max_pages=2
    ) as reader:
        # Cross-page read spanning page 0 and page 1 (offsets 10..22).
        reader.seek(10)
        assert reader.read(12) == data[10:22]
        assert reads == [(0, 16), (16, 16)]

        # Touch page 0 so page 1 becomes LRU.
        reader.seek(0)
        assert reader.read(4) == data[0:4]
        assert len(reads) == 2

        # Read page 2 -> evicts page 1 (keeps pages 0 and 2).
        reader.seek(32)
        assert reader.read(4) == data[32:36]
        assert len(reads) == 3

        # Page 0 is still cached; page 1 must be re-fetched.
        reader.seek(4)
        assert reader.read(4) == data[4:8]
        assert len(reads) == 3
        reader.seek(16)
        assert reader.read(4) == data[16:20]
        assert len(reads) == 4
