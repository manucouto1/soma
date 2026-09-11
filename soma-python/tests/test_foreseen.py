"""The names a graph will use, asked without running it, and what an edit did.

Every name is knowable with nothing executed, and two versions name a node
differently exactly when its recipe changed. Each way of answering *nothing to
say* by accident has a finding: `UNKNOWN`, `STALE`, `SUSPECT`, `UNVERSIONED`.
"""

import json

import pytest

from somatize import Graph, Node, foreseen

from conftest import Add


class Counts(Node):
    """Says how many times it was really asked, so that *nothing ran* is a
    number and not a hope."""

    def __init__(self):
        self.calls = 0

    def forward(self, x, ctx):
        self.calls += 1
        return x


class Explodes(Node):
    """Cannot run at all. Its name does not depend on that."""

    def forward(self, x, ctx):
        raise AssertionError("nothing should have asked this to run")


class Encoder(Node):
    """The same thing under another name, for when two classes have to differ."""

    def forward(self, x, ctx):
        return x


@pytest.fixture
def store(tmp_path):
    """A store of its own, which is a directory."""
    return str(tmp_path)


def chain(salt=None, head=Counts):
    """`a >> b`, both settled and both kept, with the salt on the head."""
    return Graph.somatize(
        Counts().named("a").frozen().cached()
        >> head().named("b").frozen().cached(salt=salt)
    )


def three(salt=None):
    """`a >> b >> c`, all settled and all kept, with the salt in the middle."""
    return Graph.somatize(
        Counts().named("a").frozen().cached()
        >> Counts().named("b").frozen().cached(salt=salt)
        >> Counts().named("c").frozen().cached()
    )


def test_a_name_is_had_without_running_the_node_that_earns_it(store):
    g = Graph.somatize(Counts().named("a") >> Explodes().named("b").cached())

    assert sorted(foreseen.names(g, "anything", store=store)) == ["a", "b"]


def test_the_names_do_not_depend_on_having_a_store():
    # A store is only where the hash comes from, or a diff would depend on it.
    g = chain()

    assert foreseen.names(g, "x") == foreseen.names(g, "x", store=None)


def test_what_cannot_be_foreseen_is_missing_rather_than_wrong(store):
    # A mapped node is named by items nobody has yet, and so is everything below.
    g = Graph.somatize(Add(1).named("a").mapped() >> Counts().named("b"))

    assert foreseen.names(g, [1, 2], store=store) == {}


def test_what_is_already_kept_says_what_would_not_have_to_run(store):
    g = chain()

    assert foreseen.unneeded(g, "x", store=store) == []
    g.forward("x", store=store)

    assert foreseen.unneeded(g, "x", store=store) == ["a"]


def test_asking_what_would_not_run_needs_somewhere_to_look():
    # The one question about what is *in* the store, so a temporary one lies.
    with pytest.raises(TypeError):
        foreseen.unneeded(chain(), "x")


def test_a_graph_compared_with_itself_has_nothing_said_about_it():
    # Absence is the answer for a node that is fine, and has to be reachable.
    assert foreseen.changes(three(), three()) == {}


def test_a_salt_changes_the_node_it_is_on_and_nothing_above_it():
    # A salt reaches its own node and no name above it.
    assert foreseen.changes(three(), three(salt="a100-fp16")) == {
        "b": ["SALTED"],
        "c": ["DOWNSTREAM"],
    }


def test_another_class_under_the_same_name_is_a_change_of_shape():
    assert foreseen.changes(chain(), chain(head=Encoder)) == {"b": ["CHANGED"]}


def test_other_weights_under_the_same_code_are_not_a_change_of_shape():
    # Weights belong to a version and are not one, so this is not a rewrite.
    before, after = chain(), chain()
    before.freeze("b", "sha256:monday")
    after.freeze("b", "sha256:tuesday")

    assert foreseen.changes(before, after) == {"b": ["RESETTLED"]}


def test_two_parts_of_one_recipe_moving_says_both():
    # Not a partition: a rework that also bumps the salt is two true things.
    before, after = chain(), chain(head=Encoder, salt="v2")

    assert foreseen.changes(before, after) == {"b": ["CHANGED", "SALTED"]}


def test_rewiring_a_node_is_a_change_of_its_own_and_not_an_inherited_one():
    # Nothing it is made of moved: a key is made of the keys above it too.
    def built(feeding):
        g = Graph()
        for node in ("a", "b", "c"):
            g.node(node, Counts())
            g.freeze(node)
            g.written_as(node, "aaaaaaaa")
        for source in feeding:
            g.edge(source, "c")
        g.cache("c")
        return g

    assert foreseen.changes(built(["a", "b"]), built(["a"])) == {"c": ["CHANGED"]}


def test_a_node_that_is_only_in_one_of_them_is_not_a_change_to_a_name():
    before = Graph.somatize(Counts().named("a") >> Counts().named("b"))
    after = Graph.somatize(Counts().named("a") >> Counts().named("c"))

    assert foreseen.changes(before, after) == {"b": ["GONE"], "c": ["ADDED"]}


def test_a_mapped_node_cannot_be_told_about_either_way():
    # Never nothing-said, which reads exactly like having checked.
    def built(salt):
        return Graph.somatize(
            Add(1).named("a").mapped() >> Counts().named("b").cached(salt=salt)
        )

    assert foreseen.changes(built(None), built("v2")) == {
        "a": ["UNKNOWN"],
        "b": ["UNKNOWN"],
    }


def test_the_input_cancels_out_of_the_comparison():
    # The input cancels out of every comparison, so asking with none is correct.
    before, after = three(), three(salt="v2")

    assert foreseen.changes(before, after) == foreseen.changes(
        before, after, "a whole batch"
    )


def test_an_edit_the_key_cannot_see_is_said_out_loud():
    # The fingerprint is out of the key, so an edit renames nothing.
    before, after = chain(), chain()
    before.written_as("b", "aaaaaaaa")
    after.written_as("b", "bbbbbbbb")

    assert foreseen.changes(before, after) == {"b": ["STALE"]}


def test_what_is_under_a_stale_node_is_not_told_it_is_fine():
    # Nothing about these moved, which is why silence would read as *fine*.
    before, after = three(), three()
    before.written_as("a", "aaaaaaaa")
    after.written_as("a", "bbbbbbbb")

    assert foreseen.changes(before, after) == {
        "a": ["STALE"],
        "b": ["SUSPECT"],
        "c": ["SUSPECT"],
    }


def test_a_node_that_recomputes_still_recomputes_from_a_stale_answer():
    # `b` both recomputes and recomputes from stale: a partition carries one.
    before, after = three(), three(salt="v2")
    before.written_as("a", "aaaaaaaa")
    after.written_as("a", "bbbbbbbb")

    assert foreseen.changes(before, after) == {
        "a": ["STALE"],
        "b": ["SALTED", "SUSPECT"],
        "c": ["DOWNSTREAM", "SUSPECT"],
    }


def test_a_class_nobody_can_version_says_so_rather_than_nothing():
    # A class defined in a cell has no source, and so no version to compare.
    def built():
        g = Graph()
        g.node("a", Counts())
        g.node("b", Counts())
        g.edge("a", "b")
        g.freeze("a")
        g.freeze("b")
        g.cache("b")
        return g

    before, after = built(), built()
    assert not before.fingerprints()

    assert foreseen.changes(before, after) == {"b": ["UNVERSIONED"]}


def test_a_node_nothing_is_kept_of_is_not_told_off_for_having_no_version():
    # Scoped to what is kept, since that is where a version is recorded.
    before = Graph.somatize(Counts().named("a") >> Counts().named("b"))
    after = Graph.somatize(Counts().named("a") >> Counts().named("b"))

    assert not before.fingerprints()
    assert foreseen.changes(before, after) == {}


def test_a_bumped_salt_is_what_stale_is_asking_for():
    # The same edit answered and not answered: with the salt moved, it reruns.
    before, after = chain(), chain(salt="v2")
    before.written_as("b", "aaaaaaaa")
    after.written_as("b", "bbbbbbbb")

    assert foreseen.changes(before, after) == {"b": ["SALTED"]}


def test_a_snapshot_answers_exactly_as_the_graph_it_was_taken_of():
    # Whichever side arrives as which, the findings are the same ones.
    before, after = three(), three(salt="v2")
    kept = (foreseen.snapshot(before), foreseen.snapshot(after))
    live = foreseen.changes(before, after)

    assert foreseen.changes(*kept) == live
    assert foreseen.changes(kept[0], after) == live
    assert foreseen.changes(before, kept[1]) == live


def test_a_snapshot_survives_the_graph_it_came_from():
    # Two versions of a module do not coexist, so commits are compared as text.
    before = three()
    kept = json.loads(json.dumps(foreseen.snapshot(before)))
    del before

    assert foreseen.changes(kept, three(salt="v2")) == {
        "b": ["SALTED"],
        "c": ["DOWNSTREAM"],
    }


def test_what_is_under_a_stale_node_is_found_through_a_snapshot_too():
    # `SUSPECT` needs the topology, so a snapshot has to carry the edges.
    monday, tuesday = three(), three()
    monday.written_as("a", "aaaaaaaa")
    tuesday.written_as("a", "bbbbbbbb")

    assert foreseen.changes(
        foreseen.snapshot(monday), foreseen.snapshot(tuesday)
    ) == {"a": ["STALE"], "b": ["SUSPECT"], "c": ["SUSPECT"]}


def test_a_snapshot_carries_the_words_and_not_only_the_digest():
    # Sixty-four hex characters answer nothing, so the words ride along unused.
    kept = foreseen.snapshot(chain())

    assert kept["declared"] == {"a": "Counts()", "b": "Counts()"}


def test_the_names_foreseen_are_json_and_ordered_by_id(store):
    # It crosses a process boundary, so it is ordered and not a hash map's order.
    g = Graph.somatize(
        Counts().named("c").frozen().cached() >> Counts().named("a").frozen().cached()
    )

    said = json.loads(g.foreseen_json("x", store=store))

    assert list(said["keys"]) == ["a", "c"]
