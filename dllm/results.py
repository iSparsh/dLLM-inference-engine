"""Write one metadata sidecar and append JSONL measurements per run."""

import json
import os
import platform
import subprocess
import sys
import uuid
from pathlib import Path

import torch

from . import ops
from .timing import gpu_state


_REPO_ROOT = Path(__file__).resolve().parents[1]


def git_sha() -> str:
    p = subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    return p.stdout.strip() if p.returncode == 0 else "unknown"


def git_dirty() -> bool | None:
    p = subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
    )
    return bool(p.stdout.strip()) if p.returncode == 0 else None


def gpu_family(gpu: str | None) -> str | None:
    """Normalize GPU variant names that belong to the same hardware family (e.g. Euler RTX 4000 Ada)."""
    if gpu and "RTX 4000" in gpu and "Ada" in gpu:
        return "NVIDIA RTX 4000 Ada"
    return gpu


def _system_env() -> dict[str, str]:
    """Environment without the active virtualenv bin dir so system CLIs find system libs."""
    env = dict(os.environ)
    venv = env.pop("VIRTUAL_ENV", None)
    if venv:
        venv_dirs = {str(Path(sys.executable).parent), str(Path(venv) / "bin")}
        paths = [
            p for p in env.get("PATH", "").split(os.pathsep) if p and p not in venv_dirs
        ]
        env["PATH"] = os.pathsep.join(paths)
    return env


def power_profile() -> str | None:
    """The desktop power profile (for example "performance"), or None if unavailable."""
    try:
        p = subprocess.run(
            ["powerprofilesctl", "get"],
            capture_output=True,
            text=True,
            timeout=2,
            env=_system_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (p.stdout.strip() or None) if p.returncode == 0 else None


def ac_online(
    power_supply_root: Path = Path("/sys/class/power_supply"),
) -> bool | None:
    """Whether a mains supply is online, or None if the system reports no mains supply."""
    if not power_supply_root.is_dir():
        return None
    seen = False
    try:
        entries = sorted(power_supply_root.iterdir())
    except OSError:
        return None
    for entry in entries:
        try:
            if not entry.is_dir() or (entry / "type").read_text().strip() != "Mains":
                continue
            online = (entry / "online").read_text().strip()
        except OSError:
            continue
        seen = True
        if online == "1":
            return True
    return False if seen else None


def check_power(skip: bool = False, require_ac: bool = False) -> None:
    """Enforce AC power and performance profile before running timed benchmarks."""
    if skip:
        return
    ac = ac_online()
    if ac is False or (require_ac and ac is not True):
        raise RuntimeError(
            "No online AC mains power supply found. Plug in AC or skip power check."
        )
    prof = power_profile()
    if prof is None and require_ac:
        raise RuntimeError(
            "Cannot read power profile with `powerprofilesctl get`. Set 'performance' or skip power check."
        )
    if prof is not None and prof != "performance":
        raise RuntimeError(
            f"Expected power profile 'performance', got {prof!r}. Run `powerprofilesctl set performance`."
        )


class ResultWriter:
    def __init__(
        self, experiment: str, metadata: dict, root: Path = Path("results")
    ) -> None:
        self.run_id = uuid.uuid4().hex
        folder = root / experiment
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{self.run_id}.jsonl"
        meta = {
            **metadata,
            **gpu_state(),
            "power_profile": power_profile(),
            "ac_online": ac_online(),
            "git_sha": git_sha(),
            "git_dirty": git_dirty(),
            "host": platform.node(),
            "torch": str(torch.__version__),
            "ops": ops.available(),
            "run_id": self.run_id,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        self.path.with_suffix(".meta.json").write_text(
            json.dumps(meta, indent=2) + "\n"
        )

    def write(self, row: dict) -> None:
        with self.path.open("a") as stream:
            stream.write(json.dumps({**row, "run_id": self.run_id}) + "\n")
