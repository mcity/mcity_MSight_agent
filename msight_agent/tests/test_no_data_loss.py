"""Fixes for paths that destroyed data nobody asked to destroy: the camera calibration reset,
CVAT retry cleanup, re-imported labels, the Voxel51 relaunch and unchecked node names."""
import subprocess
import sys
from types import SimpleNamespace

import pytest

from msight_agent.auto_labeling.tools import cvat, labeled_datasets, voxel51
from msight_agent.msight.runtime import calibration
from msight_agent.msight.tools.nodes import _name_problem


# --- calibration: reset keeps a copy of what it replaces ----------------------------------

def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def msight_repo(tmp_path):
    repo = tmp_path / "MSight_Vision"
    rfdetr = repo / "examples" / "rfdetr"
    (rfdetr / "calibration").mkdir(parents=True)
    (rfdetr / "locmaps").mkdir()
    (rfdetr / "rfdetr_config.yaml").write_text(
        "intrinsics: ./calibration/intrinsics.json\nloc_maps: ./locmaps/map.npz\n")
    (rfdetr / "calibration" / "intrinsics.json").write_text('{"f": 1}')
    (rfdetr / "locmaps" / "map.npz").write_bytes(b"default-map")
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "default")
    return repo


def test_reset_backs_up_an_uploaded_calibration(msight_repo, tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, "CALIBRATION_BACKUP_DIR", tmp_path / "backups")
    intrinsics, locmap = calibration.calibration_paths(msight_repo)
    intrinsics.write_text('{"f": 2}')
    locmap.write_bytes(b"user-map")

    backup = calibration.reset_calibration_to_default(msight_repo)

    assert backup is not None
    assert (backup / "intrinsics.json").read_text() == '{"f": 2}'
    assert (backup / "map.npz").read_bytes() == b"user-map"
    assert intrinsics.read_text() == '{"f": 1}'
    assert locmap.read_bytes() == b"default-map"


def test_reset_does_nothing_when_already_default(msight_repo, tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, "CALIBRATION_BACKUP_DIR", tmp_path / "backups")
    monkeypatch.setattr(calibration, "calibration_status", lambda _: {"state": "default"})
    assert calibration.reset_calibration_to_default(msight_repo) is None
    assert not (tmp_path / "backups").exists()


# --- CVAT: a failed upload removes only the task it created --------------------------------

class _FakeTasks:
    def __init__(self, existing):
        self.tasks = list(existing)
        self.removed = []
        self.calls = 0

    def list(self):
        return list(self.tasks)

    def remove_by_ids(self, ids):
        self.removed += ids
        self.tasks = [t for t in self.tasks if t.id not in ids]

    def create_from_data(self, spec, **_):
        self.calls += 1
        task = SimpleNamespace(id=100 + self.calls, name=spec["name"])
        self.tasks.append(task)
        if self.calls == 1:
            raise RuntimeError("504 Gateway Timeout")
        return task


def test_cvat_retry_keeps_the_users_task_of_the_same_name(monkeypatch):
    monkeypatch.setattr(cvat.time, "sleep", lambda _: None)
    users_task = SimpleNamespace(id=7, name="my_dataset")
    client = SimpleNamespace(tasks=_FakeTasks([users_task]))

    task_id = cvat._create_and_upload_batch(client, "my_dataset", ["/tmp/a.jpg"], ["car"])

    assert task_id == 102
    assert client.tasks.removed == [101]          # the partial task from the failed attempt
    assert users_task in client.tasks.tasks


# --- re-imported labels: the earlier import is kept ----------------------------------------

class _FakeFo:
    def __init__(self, names):
        self.datasets = {n: SimpleNamespace(name=n, persistent=True) for n in names}

    def list_datasets(self):
        return [d.name for d in self.datasets.values()]

    def load_dataset(self, name):
        return next(d for d in self.datasets.values() if d.name == name)


def test_reimport_keeps_the_earlier_labeled_dataset(monkeypatch):
    fake = _FakeFo(["cars_labeled"])
    monkeypatch.setattr(labeled_datasets, "fo", fake)
    earlier = fake.load_dataset("cars_labeled")
    new = SimpleNamespace(name=labeled_datasets.staging_name("cars_labeled"), persistent=False)

    kept = labeled_datasets.publish_labeled(new, "cars_labeled")

    assert kept and kept.startswith("cars_labeled_") and earlier.name == kept
    assert new.name == "cars_labeled" and new.persistent


def test_first_import_keeps_nothing(monkeypatch):
    monkeypatch.setattr(labeled_datasets, "fo", _FakeFo([]))
    new = SimpleNamespace(name="tmp", persistent=False)
    assert labeled_datasets.publish_labeled(new, "cars_labeled") is None
    assert new.name == "cars_labeled"


# --- Voxel51: only this server's own session is stopped ------------------------------------

def _running(proc) -> bool:
    return proc.poll() is None


def test_voxel51_stops_its_own_session_only(tmp_path, monkeypatch):
    monkeypatch.setattr(voxel51, "SESSION_PID_PATH", tmp_path / "session_v51.pid")
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    ours = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "session_v51.py"])
    try:
        voxel51.SESSION_PID_PATH.write_text(str(other.pid))   # a stale pid now used by another process
        voxel51._stop_own_session()
        assert _running(other)

        voxel51.SESSION_PID_PATH.write_text(str(ours.pid))
        voxel51._stop_own_session()
        ours.wait(timeout=5)
        assert not _running(ours)
        assert not voxel51.SESSION_PID_PATH.exists()
    finally:
        for p in (other, ours):
            if _running(p):
                p.kill()


# --- node names --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["detection_viewer_2", "2d_viewer", "s3_pusher", "cam-east"])
def test_valid_node_names(name):
    assert _name_problem(name) is None


@pytest.mark.parametrize("name", ["redis", "Redis", "../../etc/x", "my viewer", "", "a" * 64, "-lead"])
def test_rejected_node_names(name):
    assert _name_problem(name)


def test_a_node_name_cannot_claim_another_detector_family():
    assert _name_problem("yolo_detector", "rfdetr_detector")
    assert _name_problem("yolo_detector", "yolo_onestage_detection") is None
    assert _name_problem("rfdetr_2", "rfdetr_detector") is None
