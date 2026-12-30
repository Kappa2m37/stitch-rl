import json

from rlproj.runinfo import finish_run, start_run


def test_provenance_written(tmp_path):
    info = start_run(tmp_path, ["train", "seed=1"])
    assert info["ended_at"] is None
    finish_run(tmp_path, info)
    saved = json.loads((tmp_path / "run.json").read_text())
    assert saved["command"] == ["train", "seed=1"]
    assert saved["started_at"] and saved["ended_at"]
    assert "git_commit" in saved and "git_dirty" in saved and "torch" in saved["packages"]
