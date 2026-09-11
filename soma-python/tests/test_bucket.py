"""The same store, on a bucket, where nothing above it changes.

The trait's promises are checked in Rust; here it is the half that only exists
in Python — credentials, codecs, and level 3 using the thing by duck. Needs
something to talk to, so without `SOMA_S3` the bucket half skips::

    docker compose -f store/tests/docker/compose.yaml up -d
    SOMA_S3=http://127.0.0.1:9000 python -m pytest tests/test_bucket.py -q
"""

import os

import pytest

from somatize import Graph, Node, Store
from somatize.study import DONE, RUNNING, Sampler, Space, finished, report, take, trials

ENDPOINT = os.environ.get("SOMA_S3")

needs_a_bucket = pytest.mark.skipif(
    ENDPOINT is None, reason="set SOMA_S3 to run against a real bucket"
)

KEY = os.environ.get("SOMA_S3_KEY", "somanext")
SECRET = os.environ.get("SOMA_S3_SECRET", "somanextsecret")
BUCKET = os.environ.get("SOMA_S3_BUCKET", "soma")


@pytest.fixture
def bucket():
    return Store.on_bucket(ENDPOINT, BUCKET, key=KEY, secret=SECRET)


@pytest.fixture
def mine():
    """Names of this run's own: a bucket is not thrown away between runs, so every name
    carries the process that wrote it.
    """
    return lambda what: f"test/{os.getpid()}/{what}"


def test_a_bucket_with_no_credentials_anywhere_says_which_one_it_wanted(monkeypatch):
    # Where everything else looks, and the message names the variable if unset.
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)

    with pytest.raises(ValueError, match="AWS_ACCESS_KEY_ID"):
        Store.on_bucket("http://127.0.0.1:1", "soma")


def test_an_endpoint_that_is_not_there_says_so_instead_of_being_found_out_later(mine):
    # It talks to the endpoint before returning, so a wrong address fails here.
    with pytest.raises(RuntimeError, match="could not be reached"):
        Store.on_bucket("http://127.0.0.1:1", "soma", key="k", secret="s")


@needs_a_bucket
def test_credentials_are_taken_from_the_environment_when_none_are_given(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)

    assert repr(Store.on_bucket(ENDPOINT, BUCKET)) == f"Store({ENDPOINT}/{BUCKET})"


@needs_a_bucket
def test_what_it_saves_it_gives_back(bucket):
    digest = bucket.put(b"a tensor, once")

    assert bucket.get(digest) == b"a tensor, once"


@needs_a_bucket
def test_a_name_points_at_bytes_and_carries_what_was_said_beside_it(bucket, mine):
    name = mine("round/3")
    digest = bucket.put(b"weights")

    bucket.bind(name, digest, {"round": "3", "clients": "4"})
    found = bucket.resolve(name)

    assert found.digest == digest
    assert found.meta == [("round", "3"), ("clients", "4")]
    assert found.when > 0


@needs_a_bucket
def test_a_name_nobody_has_can_be_claimed_and_one_somebody_has_cannot(bucket, mine):
    # A conditional PUT rather than a link, and everything above leans on it.
    name = mine("the/work")
    ours, theirs = bucket.put(b"me"), bucket.put(b"somebody else")

    assert bucket.claim(name, ours) is True
    assert bucket.claim(name, theirs) is False
    assert bucket.resolve(name).digest == ours, "the second one overwrote it"


@needs_a_bucket
def test_a_map_of_tensors_goes_in_and_comes_out_a_map_of_tensors(bucket, mine):
    # A codec is a fact about the value and not about where it is going.
    torch = pytest.importorskip("torch")
    import somatize.torch  # noqa: F401

    bucket.keep(mine("round/0"), {"body": {"0": torch.ones(2, 3)}})

    back = bucket.recall(mine("round/0"))

    assert torch.equal(back["body"]["0"], torch.ones(2, 3))


@needs_a_bucket
def test_recalling_what_nobody_kept_is_nothing_and_not_a_failure(bucket, mine):
    assert bucket.recall(mine("never")) is None


class Counts(Node):
    """Says how many times it was really asked. A hit is invisible otherwise."""

    def __init__(self):
        self.calls = 0

    def forward(self, x, ctx):
        self.calls += 1
        return x


@needs_a_bucket
def test_what_a_graph_keeps_can_live_on_a_bucket(bucket, mine):
    # It took a path and only a path, so a cluster with nothing mounted had no cache.
    counts = Counts()
    g = Graph.somatize(counts.named("n").frozen().cached(salt=mine("cache")))

    assert g.forward(7.0, store=bucket) == 7.0
    assert g.forward(7.0, store=bucket) == 7.0
    assert counts.calls == 1, "the second answer came out of the bucket"


def searched(store, study):
    """One machine's whole run of a small study: what is compared is the bookkeeping,
    not the search.
    """
    space = Space().real("lr", 1e-5, 1e-1, log=True)
    sampler = Sampler.sobol(seed=0)
    for trial in range(2):
        point = sampler.ask(space, trial, finished(store, space, study=study))
        assert take(store, point, study=study, trial=trial, me="one"), "nobody else"
        report(
            store,
            point,
            [1.0, 0.5],
            study=study,
            trial=trial,
            me="one",
            state=DONE,
        )
    return space


@needs_a_bucket
def test_a_study_over_a_bucket_and_over_a_directory_answers_the_same(bucket, tmp_path):
    # Written against a directory, with a bucket arriving under them by duck.
    study = f"spam-{os.getpid()}"
    directory = Store(str(tmp_path))

    space = searched(bucket, study)
    searched(directory, study)

    assert finished(bucket, space, study=study) == finished(directory, space, study=study)
    assert trials(bucket, space, study=study) == trials(directory, space, study=study)


@needs_a_bucket
def test_a_trial_another_machine_is_holding_is_visible_before_it_finishes(bucket):
    # The record is rewritten as it goes and `running` is in it; nobody is asked.
    study = f"held-{os.getpid()}"
    space = Space().real("lr", 1e-5, 1e-1, log=True)
    point = Sampler.sobol(seed=0).ask(space, 0, [])

    take(bucket, point, study=study, trial=0, me="the other one")

    (seen,) = trials(bucket, space, study=study)
    assert seen["state"] == RUNNING
    assert seen["score"] is None
    assert seen["who"] == "the other one"
