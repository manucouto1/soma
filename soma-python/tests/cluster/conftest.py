"""A cluster of containers, brought up for the session.

Opt-in, because building the images takes minutes and `pytest tests/` has to
keep taking seconds::

    SOMA_CLUSTER=1 python -m pytest tests/cluster -q

The store volume is wiped every session: half of what is tested is what a worker
does on first sight, and a warm store would answer for a run that never happened.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
COMPOSE = HERE / "docker" / "compose.yaml"

# At import time: the test module asks for `pipeline` while being collected.
sys.path.insert(0, str(HERE / "clone"))

#: Which port reaches which worker: `.at(...)` says the name, this resolves it.
PORTS = {
    "a": 7001,
    "b": 7002,
    "old": 7003,
    "gpu": 7004,
    "lucky": 7005,
    "gpu-b": 7006,
}

#: Up by default; `worker-gpu` is profiled because its image is eleven gigabytes.
CPU = {name: port for name, port in PORTS.items() if not name.startswith("gpu")}

#: The images are built by then, so this times a process starting, not a download.
PATIENCE = 60


def compose(*args, check=True, timeout=1800):
    """One `docker compose` call against this project's file."""
    return subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), *args],
        check=check,
        timeout=timeout,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="session")
def cluster():
    """The workers, up and answering. Yields the ports they are reachable on."""
    if os.environ.get("SOMA_CLUSTER") not in ("1", "build"):
        pytest.skip("set SOMA_CLUSTER=1 to run against real containers")
    if shutil.which("docker") is None:
        pytest.skip("there is no docker here")

    # A clean slate, volumes included; the images stay.
    compose("down", "-v", check=False)
    # Never `--build`: forcing it re-exports eleven gigabytes every session.
    rebuild = ["--build"] if os.environ["SOMA_CLUSTER"] == "build" else []
    up = compose("up", "-d", *rebuild, check=False)
    if up.returncode != 0:
        pytest.skip(f"the cluster would not come up:\n{up.stderr[-2000:]}")

    for name, port in CPU.items():
        if not _ready(f"worker-{name}", port):
            pytest.skip(f"`worker-{name}` never opened {port}")
    yield PORTS
    # Left standing: the next session wipes them, and you can look at a failure.


@pytest.fixture(scope="session")
def sends_the_code(cluster):
    """A worker that has to be sent everything, by address."""

    def at(which, **kw):
        from somatize import Worker

        # By full name: `cluster.nodes` is what `sys.modules` has.
        return Worker.at(
            f"127.0.0.1:{cluster[which]}", mode="network", send=["cluster.nodes"], **kw
        )

    return at


@pytest.fixture(scope="session")
def has_the_code(cluster):
    """A worker that already has the project, and is sent names and state."""

    def at(which, **kw):
        from somatize import Worker

        return Worker.at(f"127.0.0.1:{cluster[which]}", mode="project", **kw)

    return at


@pytest.fixture(scope="session")
def gpu(cluster):
    """The worker with the device, up. Skips if not: its image is eleven gigabytes."""
    if not _up_with_torch("worker-gpu", PORTS["gpu"]):
        pytest.skip("there is no `worker-gpu`: build it with `--profile gpu`")
    return "gpu"


@pytest.fixture(scope="session")
def two_with_torch(gpu):
    """Both workers that have torch. Two because a worker holds one catalog, so
    two clients on different graphs would have the second told to reconnect."""
    if not _up_with_torch("worker-gpu-b", PORTS["gpu-b"]):
        pytest.skip("there is no `worker-gpu-b`: build it with `--profile gpu`")
    return ("gpu", "gpu-b")


def _up_with_torch(service, port):
    """Brings up a profiled worker. The `--build` matters: without it these stay on
    last week's wheel and complain about a protocol the client no longer speaks.
    """
    rebuild = ["--build"] if os.environ.get("SOMA_CLUSTER") == "build" else []
    up = compose("--profile", "gpu", "up", "-d", *rebuild, service, check=False)
    return up.returncode == 0 and _ready(service, port)


@pytest.fixture(scope="session")
def worker_logs():
    """What a worker said on its `stderr`, which is where a worker talks."""

    def of(service):
        return compose("logs", "--no-log-prefix", service, check=False).stdout

    return of


@pytest.fixture(scope="session")
def in_container():
    """A command run inside one of them, to look at what it has."""

    def run(service, *command):
        return compose("exec", "-T", service, *command, check=False).stdout

    return run


def _ready(service, port, patience=PATIENCE):
    """Whether that worker is really serving yet: docker answers a published port before
    the process behind it listens, so the `listening on …` line is the signal.
    """
    until = time.monotonic() + patience
    while time.monotonic() < until:
        said = compose("logs", "--no-log-prefix", service, check=False).stdout
        if "listening on" in said and _connects(port):
            return True
        time.sleep(0.2)
    return False


def _connects(port):
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0
