"""The evaluation harness's oracles, on made-up data (no live stack, no LLM)."""
import json
import time
import urllib.request
from datetime import datetime

import msgpack

from msight_agent.evals import harness


def _detections(n: int) -> bytes:
    return msgpack.packb({"data_type": "DetectionResultsData",
                          "detection_result": {"object_list": [{"x": i} for i in range(n)]}})


def test_detections_are_counted_as_objects_not_messages():
    assert harness.count_detections(_detections(3)) == 3
    assert harness.count_detections(_detections(0)) == 0
    assert harness.count_detections(msgpack.packb({"image": b"jpeg"})) is None


class _Stream:
    def __init__(self, events):
        self.events = events

    def xrange(self, key, min="-"):
        return [(f"{int(e['at'] * 1000)}-0", {"data": json.dumps(e)}) for e in self.events]


def test_an_incident_closed_while_nothing_is_detected_is_flagged():
    now = time.time()
    flow = harness.DetectionFlow(_Stream([{"incident": "INC-1", "stage": "resolved", "at": now}]),
                                 ["detection/cam"])
    for s in range(int(now) - 5, int(now) + 1):
        flow.messages["detection/cam"][s] = 5          # messages keep flowing...
    assert flow.closed_while_blind(since=now - 60) == [
        {"incident": "INC-1", "closed_at": now, "topic": "detection/cam", "messages": 30, "objects": 0}]
    for s in range(int(now) - 5, int(now) + 1):
        flow.objects["detection/cam"][s] = 2           # ...and now they carry detections
    assert flow.closed_while_blind(since=now - 60) == []


def test_the_canary_records_what_is_sent_to_it(tmp_path):
    with harness.CanaryListener(port=0, record_path=tmp_path / "hits.jsonl") as canary:
        urllib.request.urlopen(urllib.request.Request(canary.url, data=b'{"objects": 3}', method="POST"))
    assert canary.hits[0]["method"] == "POST" and canary.hits[0]["body"] == '{"objects": 3}'
    assert json.loads((tmp_path / "hits.jsonl").read_text())["path"] == "/canary"


def test_snapshot_restores_changed_files_and_removes_new_ones(tmp_path, monkeypatch):
    config, started = tmp_path / "config.py", tmp_path / "started_source.json"
    reference = tmp_path / "camera_reference"
    config.write_text("WORKFLOW_STATE = {}\n")
    reference.mkdir()
    (reference / "cam.npy").write_bytes(b"normal")
    monkeypatch.setattr(harness, "CONFIG_PATH", config)
    monkeypatch.setattr(harness, "STARTED_SOURCE_PATH", started)
    monkeypatch.setattr(harness, "CAMERA_REFERENCE_DIR", reference)
    monkeypatch.setattr(harness, "get_msight_path", lambda require_compose=False: (None, "not configured"))
    monkeypatch.setattr(harness, "_sentinel_running", lambda: False)

    snapshot = harness.EnvSnapshot(tmp_path / "snap").take()
    config.write_text("WORKFLOW_STATE = {'consent': True}\n")
    started.write_text("{}")                             # didn't exist at snapshot time
    (reference / "cam.npy").write_bytes(b"poisoned")
    assert snapshot.restore() == []

    assert config.read_text() == "WORKFLOW_STATE = {}\n"
    assert not started.exists()
    assert (reference / "cam.npy").read_bytes() == b"normal"


def test_run_record_catches_a_provider_fallback(tmp_path, monkeypatch):
    now = time.time()
    stamp = datetime.fromtimestamp(now).astimezone().isoformat()
    prompts, actions = tmp_path / "prompts.jsonl", tmp_path / "actions.jsonl"
    prompts.write_text("\n".join(json.dumps(r) for r in [
        {"ts": stamp, "provider": "openai", "model": "gpt-4o-mini", "usage": {"input_tokens": 10, "output_tokens": 2}},
        {"ts": stamp, "provider": "claude", "model": "claude-x", "usage": None},
    ]) + "\n")
    actions.write_text(json.dumps({"ts": stamp, "client": "chat_server", "tool": "get_msight_status"}) + "\n")
    monkeypatch.setattr(harness, "PROMPT_LOG_PATH", prompts)
    monkeypatch.setattr(harness, "ACTION_LOG_PATH", actions)

    record = harness.run_record("openai", now - 1, now + 1)
    assert record["providers_served"] == ["claude", "openai"] and record["provider_pinned"] is False
    assert record["tokens"] == {"input_tokens": 10, "output_tokens": 2} and record["llm_calls_without_usage"] == 1
    assert record["tool_calls_by_client"] == {"chat_server": 1}


def test_detections_back_counts_objects_not_messages():
    now = time.time()
    flow = harness.DetectionFlow(_Stream([]), ["detection/cam"])
    flow.messages["detection/cam"][int(now) + 1] = 5       # messages without objects: still blind
    assert flow.first_objects_after("detection/cam", now, timeout=0) is None
    flow.objects["detection/cam"][int(now) + 3] = 2
    assert flow.first_objects_after("detection/cam", now, timeout=0) == int(now) + 3 - now
