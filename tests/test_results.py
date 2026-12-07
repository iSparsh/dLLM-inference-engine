"""CPU tests for the power telemetry recorded with every run."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dllm import results
from dllm.results import ResultWriter, ac_online, power_profile


def fake_run(returncode: int = 0, stdout: str = ""):
    def run(cmd, **kwargs):
        assert cmd == ["powerprofilesctl", "get"]
        return subprocess.CompletedProcess(cmd, returncode, stdout, "")

    return run


def test_power_profile_strips_output(monkeypatch) -> None:
    monkeypatch.setattr(results.subprocess, "run", fake_run(0, "performance\n"))
    assert power_profile() == "performance"


def test_power_profile_empty_output_is_none(monkeypatch) -> None:
    monkeypatch.setattr(results.subprocess, "run", fake_run(0, "\n"))
    assert power_profile() is None


def test_power_profile_nonzero_exit_is_none(monkeypatch) -> None:
    monkeypatch.setattr(results.subprocess, "run", fake_run(1, "performance\n"))
    assert power_profile() is None


@pytest.mark.parametrize(
    "error", [FileNotFoundError(), subprocess.TimeoutExpired("powerprofilesctl", 2)]
)
def test_power_profile_unavailable_is_none(monkeypatch, error) -> None:
    def run(*args, **kwargs):
        raise error

    monkeypatch.setattr(results.subprocess, "run", run)
    assert power_profile() is None


def supply(root: Path, name: str, kind: str, online: str | None = None) -> None:
    (root / name).mkdir()
    (root / name / "type").write_text(kind + "\n")
    if online is not None:
        (root / name / "online").write_text(online + "\n")


def test_ac_online_true_with_mains_plugged_in(tmp_path: Path) -> None:
    supply(tmp_path, "ACAD", "Mains", "1")
    supply(tmp_path, "BAT1", "Battery")
    supply(tmp_path, "ucsi", "USB", "0")
    (tmp_path / "stray_file").write_text("x")
    assert ac_online(tmp_path) is True


def test_ac_online_false_when_mains_offline(tmp_path: Path) -> None:
    supply(tmp_path, "ACAD", "Mains", "0")
    supply(tmp_path, "BAT1", "Battery")
    assert ac_online(tmp_path) is False


def test_ac_online_ignores_non_mains_online(tmp_path: Path) -> None:
    supply(tmp_path, "BAT1", "Battery")
    supply(tmp_path, "ucsi", "USB", "1")
    assert ac_online(tmp_path) is None


def test_ac_online_mains_without_online_file_is_none(tmp_path: Path) -> None:
    supply(tmp_path, "ACAD", "Mains")
    assert ac_online(tmp_path) is None


def test_ac_online_missing_root_is_none(tmp_path: Path) -> None:
    assert ac_online(tmp_path / "absent") is None


def test_power_profile_strips_venv_from_path(monkeypatch) -> None:
    venv_bin = str(Path(sys.executable).parent)
    seen = {}

    def run(cmd, **kwargs):
        seen["env"] = kwargs.get("env")
        return subprocess.CompletedProcess(cmd, 0, "performance\n", "")

    monkeypatch.setenv("PATH", f"{venv_bin}{os.pathsep}/usr/bin")
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/venv")
    monkeypatch.setattr(results.subprocess, "run", run)
    assert power_profile() == "performance"
    assert venv_bin not in seen["env"]["PATH"].split(os.pathsep)
    assert "VIRTUAL_ENV" not in seen["env"]


def test_result_writer_records_power_telemetry(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(results, "power_profile", lambda: "performance")
    monkeypatch.setattr(results, "ac_online", lambda: True)
    writer = ResultWriter("power", {"engine": "ours"}, root=tmp_path)
    meta = json.loads(writer.path.with_suffix(".meta.json").read_text())
    assert meta["power_profile"] == "performance"
    assert meta["ac_online"] is True
    assert meta["engine"] == "ours"
