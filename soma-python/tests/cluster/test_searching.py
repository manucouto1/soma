"""What is asserted about the study in `searching.py`.

**The code being tested is not here**: `spam.py` is the domain and `searching.py`
the study, and that one is the whole use case in one screen. This file starts
them and checks what came out — the first level-3 test with a real pipeline
under it rather than a tensor of noise.

Each machine gets workers of its own, because a worker holds one catalog. What
they share is the directory.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from somatize import Store
from somatize.study import DONE, PRUNED, finished, trials

from . import spam
from .searching import EPOCHS, STUDY, TRIALS, sampler, space

HERE = Path(__file__).resolve().parent

#: Two, because a machine searching needs a worker with torch to itself.
PAIRS = [("a", "gpu"), ("b", "gpu-b")]

MESSAGES = 600


@pytest.fixture(scope="session")
def data():
    """The messages, fetched once; skips if the hub cannot be reached."""
    pytest.importorskip("datasets")
    try:
        return spam.messages(MESSAGES)
    except Exception as why:  # noqa: BLE001 - a hub is a hub
        pytest.skip(f"`{spam.NAME}` could not be fetched: {why}")


@pytest.fixture(scope="session")
def searched(tmp_path_factory, cluster, two_with_torch, data):
    """Every machine, one directory, one study. Run once for the whole file."""
    where = str(tmp_path_factory.mktemp("study") / "shared")
    # The dataset goes in **once**, here, and every machine reads spans of it.
    spam.stored(Store(where), *data)

    running = [
        subprocess.Popen(
            [
                sys.executable, str(HERE / "searching.py"), where, f"m{which}",
                str(cluster[cheap]), str(cluster[with_torch]),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for which, (cheap, with_torch) in enumerate(PAIRS)
    ]

    took = []
    for which, machine in enumerate(running):
        out, err = machine.communicate(timeout=900)
        assert machine.returncode == 0, f"machine {which}:\n{err[-3000:]}"
        took.append(json.loads(out.splitlines()[-1]))
    return Store(where), took


def test_every_trial_ran_exactly_once_across_all_of_them(searched):
    # No queue and no coordinator: a claim divides the eight trials.
    _, took = searched

    everything = sorted(one["trial"] for machine in took for one in machine)

    assert everything == list(range(TRIALS)), "a trial ran twice or not at all"
    assert sum(1 for machine in took if machine) >= 2, "one machine took it all"


def test_and_they_searched_what_one_machine_alone_would_have(searched):
    # `ask` is a function of the index, so spreading it tries the same points.
    store, _ = searched

    tried = [str(one["point"]) for one in trials(store, space, study=STUDY)]

    assert tried == [str(sampler.ask(space, trial, [])) for trial in range(TRIALS)]


def test_the_record_says_which_machine_ran_which(searched):
    store, _ = searched

    who = {one["who"] for one in trials(store, space, study=STUDY)}

    assert who <= {f"m{which}" for which in range(len(PAIRS))}
    assert len(who) >= 2


def test_something_it_tried_actually_learnt_to_tell_spam_from_ham(searched):
    # 13% spam, so "always ham" already scores ~0.39 and under that is real.
    _, took = searched

    best = min(
        one["reports"][-1] for machine in took for one in machine if one["reports"]
    )

    assert best < 0.2, f"nothing the study tried learnt anything: best was {best}"


def test_the_configurations_are_not_all_the_same_one(searched):
    # A sampler returning one point every time would pass everything above.
    store, _ = searched

    tried = [str(one["point"]) for one in trials(store, space, study=STUDY)]

    assert len(set(tried)) == TRIALS


def test_what_was_given_up_on_stopped_early_and_what_was_not_ran_to_the_end(searched):
    # A pruner answers and the loop stops, so the evidence is the curves.
    _, took = searched
    every = [one for machine in took for one in machine]

    for one in every:
        if one["state"] == PRUNED:
            assert len(one["reports"]) < EPOCHS, one
        else:
            assert one["state"] == DONE
            assert len(one["reports"]) == EPOCHS, one


def test_a_trial_that_was_given_up_on_is_not_a_configuration_that_scored_badly(searched):
    # Real and not comparable: a sampler learns from what ran to the end.
    store, _ = searched

    ran_out = [one for one in trials(store, space, study=STUDY) if one["state"] == DONE]

    assert len(finished(store, space, study=STUDY)) == len(ran_out)


def test_the_preprocessing_ran_where_there_is_no_torch_at_all(in_container, searched):
    # `worker-a` is 193 MB with no torch, and it tokenised every message.
    said = in_container(
        "worker-a",
        "python",
        "-c",
        "import importlib.util; print(importlib.util.find_spec('torch'))",
    )

    assert said.strip() == "None", f"worker-a has torch after all: {said}"


def test_and_the_embedding_was_trained_on_the_machine_that_has_it(searched):
    # Its weights never came home, so the loss coming down proves the gradient did.
    _, took = searched
    every = [one["reports"] for machine in took for one in machine]

    assert any(
        len(reports) > 1 and reports[-1] < reports[0] * 0.9 for reports in every
    ), f"no trial's loss moved: the far half never learnt anything: {every}"
