"""The whole example, running the way a user would run it.

Two programs: each client is a real `python client_x.py`, so whatever does not
arrive over the wire does not arrive. The files are in `tests/integration/`, one
client per way of reaching a worker, plus `client_whole.py` for comparison.
"""

import ast
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

pytest.importorskip("cloudpickle")

HERE = Path(__file__).parent / "integration"
DEADLINE = 60


def run(program, *args, cwd=None, expect_failure=False):
    """Launches a client as a program. `cwd` is not a detail: the worker inherits it,
    so launching where `net.py` lives gifts it the import. The first three attempts
    went green without `send=` doing anything.
    """
    done = subprocess.run(
        [sys.executable, str(HERE / program), *args],
        cwd=cwd or HERE,
        capture_output=True,
        text=True,
        timeout=DEADLINE,
    )
    if expect_failure:
        assert done.returncode != 0, f"it had to fail and it did not:\n{done.stdout}"
    else:
        assert done.returncode == 0, f"it failed:\n{done.stdout}\n{done.stderr}"
    return done


def tagged(output, tag):
    """What the client printed after `TAG `."""
    for line in output.splitlines():
        if line.startswith(f"{tag} "):
            return line[len(tag) + 1 :]
    raise AssertionError(f"`{tag}` was not printed in:\n{output}")


def test_undistributed_everything_runs_in_the_clients_process():
    done = run("client_whole.py")
    output = ast.literal_eval(tagged(done.stdout, "OUTPUT"))
    here = float(tagged(done.stdout, "HERE"))

    assert output["how_many"] == 4.0
    assert output["long_ones"] == ["quickly"]
    assert output["pids"] == [here], "something ran away without anyone sending it"


def test_distributing_across_two_workers_gives_the_result_and_two_processes():
    done = run("client_child.py")
    output = ast.literal_eval(tagged(done.stdout, "OUTPUT"))
    here = float(tagged(done.stdout, "HERE"))

    assert output["how_many"] == 4.0
    assert output["long_ones"] == ["quickly"]
    assert here not in output["pids"], "something ran in the client"
    assert len(output["pids"]) == 2, "the two hosts had to be two processes"


def test_the_plan_shows_the_three_trips():
    # The shape is visible before anything executes.
    plan = tagged(run("client_child.py").stdout, "PLAN")

    assert plan.count("Remote") == 3, plan
    assert "Wave" in plan, plan
    assert 'Host("w1")' in plan and 'Host("w2")' in plan, plan


def test_what_is_declared_is_what_comes_out_of_hosts():
    hosts = ast.literal_eval(tagged(run("client_child.py").stdout, "HOSTS"))

    assert hosts == {"tokenize": "w1", "count": "w1", "oddities": "w2"}


def test_distributed_gives_the_same_as_whole():
    # Distributing is a decision, not a change of semantics.
    whole = ast.literal_eval(tagged(run("client_whole.py").stdout, "OUTPUT"))
    distributed = ast.literal_eval(tagged(run("client_child.py").stdout, "OUTPUT"))

    assert distributed["how_many"] == whole["how_many"]
    assert distributed["long_ones"] == whole["long_ones"]


def test_a_generic_worker_receives_the_network_and_executes_it(tmp_path):
    # From a directory without `net.py`: what reaches the worker came by wire.
    done = run("client_generic.py", cwd=tmp_path)
    output = ast.literal_eval(tagged(done.stdout, "OUTPUT"))
    here = float(tagged(done.stdout, "HERE"))

    assert output["how_many"] == 4.0
    assert output["long_ones"] == ["quickly"]
    assert here not in output["pids"]
    assert len(output["pids"]) == 2


def test_without_send_the_generic_worker_cannot_open_what_it_is_sent(tmp_path):
    # Without `send`, cloudpickle stores a reference the worker cannot follow.
    done = run("client_generic.py", "--no-send", cwd=tmp_path, expect_failure=True)

    assert "net" in done.stderr, done.stderr
    assert "send=" in done.stderr, f"the message has to say what to do:\n{done.stderr}"


def test_the_worker_does_not_write_to_its_stdout():
    # A print would be read as a length, so the worker redirects `stdout`.
    done = run("client_child.py")

    assert "OUTPUT" in done.stdout
    assert done.stderr == "", f"the worker spoke where it should not:\n{done.stderr}"


# The worker stands up first, which is the only way to show it is a process.


@contextmanager
def standing_worker(tmp_path, clone=None, lucky=False):
    """Stands up a worker on port `0` and says where it landed, or two concurrent runs
    collide. From `tmp_path`, where nothing of ours is: whatever it used, it travelled.
    """
    command = [sys.executable, "-m", "somatize.remote.worker", "--listen", "127.0.0.1:0"]
    if lucky:
        command.append("--lucky")
    # Without `clone` it can only serve artifacts that bring the code inside.
    environment = dict(os.environ)
    if clone is not None:
        environment["PYTHONPATH"] = str(clone)
    process = subprocess.Popen(
        command,
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    said = []
    try:
        line = process.stdout.readline()
        assert line.startswith("listening on "), f"it did not say where it listens: {line!r}"
        yield Standing(line[len("listening on ") :].strip(), said)
    finally:
        process.kill()
        # `stderr` can only be read once it will not be written to again.
        said.append(process.communicate(timeout=DEADLINE)[1])


class Standing:
    """A standing worker: its address and, at the end, what it said on `stderr`."""

    def __init__(self, addr, said):
        self.addr = addr
        self._said = said

    def __str__(self):
        return self.addr

    @property
    def said(self):
        assert self._said, "it can only be read once the worker has finished"
        return self._said[0]


def test_a_separately_stood_up_worker_serves_a_client_that_connects(tmp_path):
    with standing_worker(tmp_path) as w:
        done = run("client_connects.py", w.addr, cwd=tmp_path)

    output = ast.literal_eval(tagged(done.stdout, "OUTPUT"))
    here = float(tagged(done.stdout, "HERE"))

    assert output["how_many"] == 4.0
    assert output["long_ones"] == ["quickly"]
    assert here not in output["pids"], "something ran in the client"


def test_the_worker_stays_standing_when_the_client_leaves(tmp_path):
    # Two clients in a row: if it died with the first, the second cannot connect.
    with standing_worker(tmp_path) as w:
        first = run("client_connects.py", w.addr, cwd=tmp_path)
        second = run("client_connects.py", w.addr, cwd=tmp_path)

    pids = ast.literal_eval(tagged(first.stdout, "OUTPUT"))["pids"]
    others = ast.literal_eval(tagged(second.stdout, "OUTPUT"))["pids"]

    assert pids == others, "it is not the same process from one client to the next"


def test_the_two_hosts_can_be_the_same_worker(tmp_path):
    # Two names, one destination, and the graph does not find out.
    with standing_worker(tmp_path) as w:
        done = run("client_connects.py", w.addr, cwd=tmp_path)

    pids = ast.literal_eval(tagged(done.stdout, "OUTPUT"))["pids"]
    assert len(pids) == 1, f"a single process was expected on the other side: {pids}"


def test_a_worker_with_the_project_receives_only_names_and_state(tmp_path):
    with standing_worker(tmp_path, clone=HERE) as w:
        done = run("client_project.py", w.addr, cwd=tmp_path)

    output = ast.literal_eval(tagged(done.stdout, "OUTPUT"))
    assert output["how_many"] == 4.0
    assert output["long_ones"] == ["quickly"]
    assert float(tagged(done.stdout, "HERE")) not in output["pids"]


def test_the_code_does_not_go_over_the_wire(tmp_path):
    # Sending names and not bytecode: cloudpickle of this goes past ten kilobytes.
    with standing_worker(tmp_path, clone=HERE) as w:
        done = run("client_project.py", w.addr, cwd=tmp_path)

    assert int(tagged(done.stdout, "SIZE")) < 1024


def test_a_worker_without_the_project_says_so_instead_of_guessing(tmp_path):
    # It cannot resolve `net:Count`, and importing a namesake would be wrong.
    with standing_worker(tmp_path) as w:
        done = run("client_project.py", w.addr, cwd=tmp_path, expect_failure=True)

    assert "net" in done.stderr, done.stderr
    assert "network" in done.stderr, f"the message has to say the way out:\n{done.stderr}"


def other_version(tmp_path):
    """A clone of the project with `Count` changed."""
    clone = tmp_path / "clone"
    clone.mkdir()
    source = (HERE / "net.py").read_text()
    changed = source.replace(
        'return {"how_many": float(len(words))',
        'return {"how_many": float(len(words) * 100)',
    )
    assert changed != source, "the test is changing nothing"
    (clone / "net.py").write_text(changed)
    return clone


def test_a_worker_with_another_version_of_the_code_stops(tmp_path):
    # A half-updated worker would execute other code and nobody would notice.
    with standing_worker(tmp_path, clone=other_version(tmp_path)) as w:
        done = run("client_project.py", w.addr, cwd=tmp_path, expect_failure=True)

    assert "Count(" in done.stderr, done.stderr
    assert "--lucky" in done.stderr, f"it has to say the way out:\n{done.stderr}"


def test_with_lucky_it_executes_whatever_it_has_and_reports_it(tmp_path):
    # And it shows in the result: the worker's `Count` multiplies by a hundred.
    with standing_worker(tmp_path, clone=other_version(tmp_path), lucky=True) as w:
        done = run("client_project.py", w.addr, cwd=tmp_path)

    output = ast.literal_eval(tagged(done.stdout, "OUTPUT"))
    assert output["how_many"] == 400.0, "the worker's code did not run"

    # Silently running another version is discovered three days later.
    assert "--lucky" in w.said, w.said
    assert "Count(" in w.said, w.said
