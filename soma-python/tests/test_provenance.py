"""What a kept value says about where it came from.

A key does not run backwards, so what cannot be recovered is written beside the
value when it is known: the input's name and the environment, neither of which
is in any key. None of it may depend on a caller who remembered.
"""

import json
import sys
import types

import pytest

from somatize import Graph, Node, Store
from somatize import _environment


class Embed(Node):
    def __init__(self, scale=0.5):
        self.scale = scale

    def forward(self, x, ctx):
        return [len(t) * self.scale for t in x]


@pytest.fixture
def kept(tmp_path):
    """A graph that keeps one thing, and the store it kept it in."""

    def run(**how):
        g = Graph.somatize(Embed().named("embed").frozen().cached())
        g.freeze("embed", "weights-v1")
        g.forward(["hello", "and", "goodbye"], store=str(tmp_path), **how)
        return Store(str(tmp_path))

    return run


def said_of(store, node="embed"):
    """What was written beside the one value this graph keeps."""
    for bound in store.bound():
        meta = dict(bound.meta)
        if meta.get("node") == node:
            return meta
    raise AssertionError(f"nothing kept for `{node}`: {[b.name for b in store.bound()]}")


def test_a_value_says_which_node_and_which_code_made_it(kept):
    said = said_of(kept())

    assert said["node"] == "embed"
    assert said["fingerprint"], said


def test_a_value_says_what_the_graph_was_fed(kept):
    # Only a keeper can hash a value, so nothing recovers this afterwards.
    said = said_of(kept())

    assert said["input"].startswith("sha256:"), said


def test_a_value_says_what_it_was_produced_against(kept):
    # A fingerprint stops at what is installed, so two interpreters name alike.
    said = said_of(kept())

    assert said["env"] == _environment.named(_environment.environment())


def test_the_environment_is_written_out_in_full_beside_its_digest(kept):
    # Twelve characters group and explain nothing, so the reading is bound too.
    store = kept()
    said = said_of(store)

    reading = store.recall(f"{_environment.WHERE}/{said['env']}")
    assert reading["python"], reading
    assert reading == _environment.environment()


def test_nobody_has_to_ask_for_any_of_it(kept):
    # Provenance that must be remembered is missing from the runs nobody expected.
    said = said_of(kept())

    assert {"node", "fingerprint", "input", "env"} <= set(said), said


def test_what_the_caller_knows_is_written_too(kept):
    # Words the engine does not know: text in, text out, untouched.
    said = said_of(kept(stamping={"run": "an-investigation/3847d0c1"}))

    assert said["run"] == "an-investigation/3847d0c1"


def test_a_caller_cannot_make_a_value_lie_about_its_node(kept):
    # A value that came back naming another node is what this must not allow.
    with pytest.raises(ValueError, match="written by the engine"):
        kept(stamping={"node": "other"})


def test_a_stamp_that_is_not_text_is_refused_rather_than_stringified(kept):
    # `str()` would write a home directory or an address into a kept record.
    with pytest.raises(ValueError, match="text"):
        kept(stamping={"when": 1750000000})


def test_two_runs_in_one_environment_write_one_reading(kept, tmp_path):
    # Bound and not claimed: a claim would ask who won a race with no loser.
    kept()
    store = kept()

    readings = [b for b in store.bound() if b.name.startswith(f"{_environment.WHERE}/")]
    assert len(readings) == 1, [b.name for b in readings]


def test_what_is_installed_is_read_once_and_not_once_per_run(monkeypatch):
    # Uncached this was 358 ms a run, and nothing went red; only the clock knew.
    import importlib.metadata as about

    scans, versions = [], []
    scan, version = about.packages_distributions, about.version

    def counting_scan():
        scans.append(1)
        return scan()

    def counting_version(distribution):
        versions.append(distribution)
        return version(distribution)

    monkeypatch.setattr(about, "packages_distributions", counting_scan)
    monkeypatch.setattr(about, "version", counting_version)
    # The count only means anything from cold, and `cache_clear` is the cache's.
    _environment._installed.cache_clear()
    _environment._version.cache_clear()
    try:
        first, second = _environment.environment(), _environment.environment()
    finally:
        _environment._installed.cache_clear()
        _environment._version.cache_clear()

    assert first == second
    assert len(scans) == 1, f"scanned {len(scans)} times"
    assert sorted(versions) == sorted(set(versions)), f"read twice: {versions}"


def test_a_module_imported_after_the_first_reading_is_still_in_the_next(monkeypatch):
    # Only what is installed is frozen: the process reaches for more as it runs.
    monkeypatch.setattr(_environment, "_installed", lambda: {"nothing": ["pytest"]})

    before = _environment.environment()
    assert "pytest" not in before

    monkeypatch.setitem(sys.modules, "nothing", types.ModuleType("nothing"))
    assert "pytest" in _environment.environment()


def test_the_environment_is_the_same_name_twice(tmp_path):
    # Over JSON with sorted keys, so it is a function of what is in it.
    assert _environment.named(_environment.environment()) == _environment.named(
        _environment.environment()
    )
    assert json.dumps(_environment.environment(), sort_keys=True)


def test_a_run_with_nowhere_to_keep_things_says_nothing_about_anything(tmp_path):
    # Nothing kept, so a reading would label a value that does not exist.
    g = Graph.somatize(Embed().named("embed").frozen().cached())
    g.freeze("embed", "weights-v1")

    assert g.forward(["word"]) == [2.0]
    assert not list(tmp_path.iterdir())
