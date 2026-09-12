"""Sending a slice of the graph to another process, from Python.

Declaring that a node runs away starts no process; executing it stands up a
real worker. `register_pickle_by_value` below is because cloudpickle sends an
importable module by reference, and a test module is not importable over there.
"""

import os
import sys

import pytest

from somatize import Broker, Graph, Node, Opaque, Worker

cloudpickle = pytest.importorskip("cloudpickle")
cloudpickle.register_pickle_by_value(sys.modules[__name__])


class Add(Node):
    def __init__(self, how_much):
        self.how_much = how_much

    def forward(self, x, ctx):
        return x + self.how_much


class Mean(Node):
    def forward(self, inputs, ctx):
        return sum(inputs.values()) / len(inputs)


class WhereIRan(Node):
    def forward(self, x, ctx):
        return float(os.getpid())


class HowManyTimes(Node):
    """How many times this object was called: a resent artifact restarts the count."""

    def __init__(self):
        self.times = 0

    def forward(self, x, ctx):
        self.times += 1
        return float(self.times)


class Fail(Node):
    def forward(self, x, ctx):
        raise ValueError("I broke in the worker")


class Doubles(Node):
    """A tensor in, the same tensor out, still wrapped so it crosses."""

    def forward(self, x, ctx):
        return Opaque(x * 2)


class Shape(Node):
    """Answers something only a tensor could answer."""

    def forward(self, x, ctx):
        return [float(n) for n in x.shape]


class MakesATensor(Node):
    def forward(self, x, ctx):
        import torch

        return Opaque(torch.tensor([1.0, 2.0, 3.0]))


class WhatAmIGiven(Node):
    def forward(self, x, ctx):
        return type(x).__name__


class CountsATensor(Node):
    """Says in a tensor how many times it was asked; a number needs no codec to be kept."""

    def __init__(self):
        import torch

        self.calls = 0
        self.settled = [torch.tensor([1.0])]

    def parameters(self):
        return self.settled

    def forward(self, x, ctx):
        import torch

        self.calls += 1
        return Opaque(torch.tensor([float(self.calls)]))


class Chatterbox(Node):
    """Prints to `stdout` with `flush=True`: buffered, it releases on exit — after the
    answer travelled — and the test passes with the redirection removed. Verified.
    """

    def forward(self, x, ctx):
        print("hello from the worker", flush=True)
        return x


class Opaquely(Node):
    def forward(self, x, ctx):
        return Opaque(object())


class WhichDevice(Node):
    def forward(self, x, ctx):
        return ctx.device


def generic(host="w1", **how):
    """A broker that knows where an empty worker is, one that gets sent the code.

    `mode="network"` explicitly: these classes are in no worker's clone, so the
    default `project` strategy could not resolve them.
    """
    return Broker.embedded({host: Worker.generic(mode="network", **how)})


def test_at_sends_a_node_to_a_host():
    g = Graph.somatize(Add(1).named("a") >> Add(2).named("b").at("w1"))
    assert g.hosts() == {"b": "w1"}


def test_at_sends_the_whole_piece():
    g = Graph.somatize((Add(1).named("a") >> Add(2).named("b")).at("w1"))
    assert g.hosts() == {"a": "w1", "b": "w1"}


def test_with_hosts_the_innermost_one_wins_too():
    g = Graph.somatize((Add(1).named("a").at("w1") >> Add(2).named("b")).at("w2"))
    assert g.hosts() == {"a": "w1", "b": "w2"}


def test_an_inner_device_does_not_stop_the_outer_host_from_arriving():
    # With one field, `a` would lose its host for having asked for a GPU.
    g = Graph.somatize((Add(1).named("a").on("meta") >> Add(2).named("b")).at("w1"))

    assert g.hosts() == {"a": "w1", "b": "w1"}
    assert g.devices() == {"a": "meta"}


def test_the_order_of_on_and_at_does_not_matter():
    one = Graph.somatize((Add(1).named("a") >> Add(2).named("b")).on("meta").at("w1"))
    other = Graph.somatize((Add(1).named("a") >> Add(2).named("b")).at("w1").on("meta"))

    assert one.hosts() == other.hosts()
    assert one.devices() == other.devices()


def test_place_at_by_hand_does_the_same():
    g = Graph()
    g.node("a", Add(1))
    g.place_at("a", "w1")
    assert g.hosts() == {"a": "w1"}


def test_place_at_on_a_node_that_does_not_exist_fails():
    g = Graph()
    with pytest.raises(ValueError, match="ghost"):
        g.place_at("ghost", "w1")


def test_the_plan_shows_the_trip():
    g = Graph.somatize(Add(1).named("a") >> Add(2).named("b").at("w1"))
    plan = g.plan()

    assert "Remote" in plan
    assert 'Host("w1")' in plan


def test_a_whole_chain_on_one_host_is_a_single_trip():
    g = Graph.somatize((Add(1).named("a") >> Add(2).named("b") >> Add(4).named("c")).at("w1"))
    assert g.plan().count("Remote") == 1


def test_without_hosts_the_plan_is_the_usual_one():
    g = Graph.somatize(Add(1).named("a") >> Add(2).named("b"))
    assert "Remote" not in g.plan()


def test_placing_devices_only_distributes_nothing():
    # The CU10 invariant: a device is inert as far as the traversal goes.
    g = Graph.somatize((Add(1).named("a") >> Add(2).named("b")).on("meta"))
    assert "Remote" not in g.plan()


def test_a_node_sent_away_runs_in_another_process():
    where = WhereIRan()
    g = Graph.somatize(where.named("where").at("w1"))
    w = generic()

    output = g.forward(None, broker=w)

    assert output != float(os.getpid()), "it ran here: the distribution gets nowhere"


def test_the_same_graph_undistributed_runs_here():
    where = WhereIRan()
    g = Graph.somatize(where.named("where"))
    assert g.forward(None) == float(os.getpid())


def test_what_is_produced_here_reaches_the_worker_and_what_is_there_comes_back():
    # `a` here, `b` there reading from `a`, `c` here again reading from `b`.
    a, b, c = Add(1), Add(10), Add(100)
    g = Graph.somatize(a.named("a") >> b.named("b").at("w1") >> c.named("c"))
    w = generic()

    assert g.forward(0, broker=w) == 111


def test_a_fan_in_with_one_branch_away_gives_the_same_as_all_of_it_here():
    def net():
        return Add(1), Add(10), Add(100), Mean()

    s, l, r, j = net()
    here = Graph.somatize(s.named("s") >> (l.named("l") | r.named("r")) >> j.named("j"))
    expected = here.forward(0)

    s, l, r, j = net()
    away = Graph.somatize(s.named("s") >> (l.named("l").at("w1") | r.named("r")) >> j.named("j"))
    w = generic()

    assert away.forward(0, broker=w) == expected


def test_two_workers_are_two_processes():
    one, other = WhereIRan(), WhereIRan()
    g = Graph.somatize(one.named("one").at("w1") | other.named("other").at("w2"))
    both = Broker.embedded(
        {
            "w1": Worker.generic(mode="network"),
            "w2": Worker.generic(mode="network"),
        }
    )

    output = g.forward(None, broker=both)

    assert output["one"] != output["other"]
    assert float(os.getpid()) not in output.values()


def test_the_artifact_is_sent_only_once():
    # A resent artifact would be unpacked anew and the count would go back to 1.
    how_many = HowManyTimes()
    g = Graph.somatize(how_many.named("how_many").at("w1"))
    w = generic()

    assert [g.forward(None, broker=w) for _ in range(3)] == [1.0, 2.0, 3.0]


def test_the_placement_travels_with_the_slice():
    # Crossing two seams: Python → Rust → the wire → Rust → Python.
    q = WhichDevice()
    g = Graph.somatize(q.named("q").at("w1").on("meta"))
    w = generic()

    assert g.forward(None, broker=w) == "meta"


def test_a_print_in_a_node_does_not_break_the_wire():
    # Messages go over `stdout`, so the worker redirects Python's to `stderr`.
    chatterbox = Chatterbox()
    g = Graph.somatize(chatterbox.named("chatterbox").at("w1"))
    w = generic()

    assert g.forward("intact", broker=w) == "intact"


def test_a_mode_that_is_not_one_of_the_two_is_rejected():
    with pytest.raises(ValueError, match="'project' or 'network'"):
        Worker.generic(mode="carrier-pigeon")


def test_a_host_without_a_worker_is_not_executed_here_just_in_case():
    where = WhereIRan()
    g = Graph.somatize(where.named("where").at("the_one_that_is_not_there"))

    with pytest.raises(ValueError, match="the_one_that_is_not_there"):
        g.forward(None)


def test_a_failure_over_there_comes_back_with_the_host_and_the_reason():
    broken = Fail()
    g = Graph.somatize(broken.named("broken").at("w1"))
    w = generic()

    with pytest.raises(ValueError) as e:
        g.forward(None, broker=w)

    said = str(e.value)
    assert "w1" in said, said
    assert "broken" in said, said
    assert "I broke in the worker" in said, said


def test_an_opaque_nobody_can_write_down_does_not_leave_this_process():
    """The frontier moved from "an opaque" to "an opaque nobody registered a codec for"."""
    opaquely, add = Opaquely(), Add(1)
    g = Graph.somatize(opaquely.named("opaquely") >> add.named("a").at("w1"))
    w = generic()

    with pytest.raises(ValueError, match="nothing says how to write one down"):
        g.forward(None, broker=w)


def test_and_it_says_which_type_it_was_and_how_to_say_so():
    opaquely, add = Opaquely(), Add(1)
    g = Graph.somatize(opaquely.named("opaquely") >> add.named("a").at("w1"))
    w = generic()

    with pytest.raises(ValueError) as e:
        g.forward(None, broker=w)

    said = str(e.value)
    assert "`object`" in said, said
    assert "codec(" in said, said


def test_an_opaque_produced_over_there_that_nobody_can_write_down_stays_there():
    """Somebody here is waiting for it, so it refuses in the codec's words, not the wire's."""
    opaquely = Opaquely()
    g = Graph.somatize(opaquely.named("opaquely").at("w1"))
    w = generic()

    with pytest.raises(ValueError, match="nothing says how to write one down"):
        g.forward(None, broker=w)


def test_a_tensor_crosses_whole_and_is_the_same_tensor_over_there():
    torch = pytest.importorskip("torch")
    import somatize.torch  # noqa: F401  — registers the codec for a tensor

    doubles, shape = Doubles(), Shape()
    g = Graph.somatize(doubles.named("doubles") >> shape.named("shape").at("w1"))
    w = generic()

    # A list of floats has no `shape`, so this passes only if a tensor arrived.
    out = g.forward(Opaque(torch.ones(3, 4)), broker=w)

    assert out == [3.0, 4.0], out


def test_a_tensor_produced_over_there_comes_back_a_tensor():
    torch = pytest.importorskip("torch")
    import somatize.torch  # noqa: F401

    makes = MakesATensor()
    g = Graph.somatize(makes.named("makes").at("w1"))
    w = generic()

    out = g.forward(None, broker=w)

    assert torch.is_tensor(out), type(out)
    assert torch.equal(out, torch.tensor([1.0, 2.0, 3.0])), out


def test_what_crosses_are_the_bytes_of_the_tensor_and_not_its_floats():
    """The far side is handed a tensor and not a list, which is the whole argument of `.at()`."""
    torch = pytest.importorskip("torch")
    import somatize.torch  # noqa: F401

    what, w = WhatAmIGiven(), generic()
    g = Graph.somatize(what.named("what").at("w1"))

    assert g.forward(Opaque(torch.ones(2)), broker=w) == "Tensor"


def test_a_runtime_the_worker_does_not_accept_is_rejected_on_connect():
    # A refusal with both versions in front of you; the client is faked.
    a = Add(1)
    g = Graph.somatize(a.named("a").at("w1"))
    w = generic()
    # By hand, since `Graph.forward` would put the right artifact on it.
    w.provision(
        "w1",
        "pickle",
        "sha256:whatever",
        cloudpickle.dumps({"a": a}),
        "cpython-2.7/cloudpickle-0.1",
    )

    with pytest.raises(ValueError) as e:
        super(Graph, g).forward(0, broker=w)

    said = str(e.value)
    assert "cpython-2.7" in said, said
    assert "cpython-3" in said, said


def test_a_kind_of_artifact_it_does_not_know_is_rejected_by_name():
    a = Add(1)
    g = Graph.somatize(a.named("a").at("w1"))
    w = generic()
    w.provision(
        "w1",
        "package",
        "whatever",
        b"does not matter",
        __import__("somatize.remote.worker", fromlist=["runtime"]).runtime(),
    )

    with pytest.raises(ValueError, match="package"):
        super(Graph, g).forward(0, broker=w)


def test_a_worker_is_declared_with_an_address_or_a_command():
    # A `Worker` carries no artifact: the graph packs it and the broker hands it.
    with pytest.raises(ValueError, match="argv"):
        Worker(7)
    with pytest.raises(ValueError, match="at least a program"):
        Worker([])


def test_a_broker_takes_a_dict_from_host_to_worker():
    a = Add(1)
    g = Graph.somatize(a.named("a").at("w1"))

    with pytest.raises(ValueError, match="w1"):
        g.forward(0, broker=Broker.embedded({"w1": "I am not a worker"}))


# cloudpickle sends an importable module by reference, which the worker lacks.


def test_a_node_from_a_module_the_worker_does_not_have_says_what_to_do():
    from sample_net import Greet

    greet = Greet()
    g = Graph.somatize(greet.named("greet").at("w1"))
    w = generic()

    with pytest.raises(ValueError) as e:
        g.forward("world", broker=w)

    said = str(e.value)
    assert "sample_net" in said, said
    assert "send=" in said, f"the message has to say what to do: {said}"


def test_with_send_the_module_travels_inside_the_artifact():
    from sample_net import Greet

    greet = Greet()
    g = Graph.somatize(greet.named("greet").at("w1"))
    w = generic(send=["sample_net"])

    assert g.forward("world", broker=w) == "hello, world"


def test_send_does_not_leave_cloudpickles_global_registry_touched():
    # `register_pickle_by_value` is process-global; leaving it set changes everything.
    import sample_net

    before = cloudpickle.dumps(sample_net.Greet)
    generic(send=["sample_net"])

    assert cloudpickle.dumps(sample_net.Greet) == before


def test_the_artifact_does_not_depend_on_the_order_the_nodes_came_in():
    # A dict pickles in insertion order: another order was another artifact.
    from somatize.remote._client import _pack

    one, other = Add(1), Add(2)
    for mode in ("network", "project"):
        assert _pack({"a": one, "b": other}, mode, ()) == _pack({"b": other, "a": one}, mode, ()), f"`{mode}` still depends on the order"


def test_two_graphs_over_the_same_nodes_are_one_artifact():
    # What lets a transposed graph reach a worker without swapping its catalog.
    from somatize.remote._client import _pack

    # The same two objects in both, as a transpose is the same graph reversed.
    one, other = Add(1), Add(2)
    forward = Graph.somatize(one.named("n") >> other.named("m"))
    backward = Graph.somatize(other.named("m") >> one.named("n"))

    def artifact(graph):
        nodes = {i: graph.implementation(i) for i in graph.nodes()}
        return _pack(nodes, "network", ())

    assert artifact(forward) == artifact(backward)


def test_provision_says_out_loud_what_forward_says_on_its_own():
    # Saying it first must not make the artifact travel twice.
    how_many = HowManyTimes()
    g = Graph.somatize(how_many.named("how_many").at("w1"))
    w = generic()

    g.provision(w)
    assert [g.forward(None, broker=w) for _ in range(2)] == [1.0, 2.0]


def test_a_worker_that_gets_nothing_is_told_nothing():
    # An empty artifact is a catalog too: a stage with nothing on that host.
    w = generic()
    Graph.somatize(Add(1).named("there").at("w1")).forward(0, broker=w)

    nothing_of_its_own = Graph.somatize(Add(2).named("here"))
    assert nothing_of_its_own.forward(0, broker=w) == 2.0


def test_a_graph_run_in_pieces_keeps_the_worker_it_had():
    # Each stage provisions the whole graph, so the objects over there survive.
    from somatize._graph.stage import stages

    how_many = HowManyTimes()
    g = Graph.somatize(
        how_many.named("how_many").at("w1")
        >> Add(1).named("here")
        >> Add(10).named("back_there").at("w1")
    )
    w = generic()

    def pass_over():
        produced = {}
        for stage in stages(g):
            stage.fill(produced)
            out = stage.graph.forward(
                None if stage.level else 0.0, broker=w
            )
            produced.update(stage.read(out))
        return produced["back_there"]

    assert [pass_over(), pass_over()] == [12.0, 13.0]


def test_a_cached_tensor_is_kept_by_the_worker_too(tmp_path):
    """CU13's hole: with nothing in front of its store a worker keeps only numbers, so
    the same `.cached()` node hit here and missed there.
    """
    torch = pytest.importorskip("torch")
    import somatize.torch

    counts = CountsATensor()
    g = Graph.somatize(counts.named("counts").frozen().cached().at("w1"))
    # Without the digest of its weights, two checkpoints share one name.
    somatize.torch.freeze(g)
    w = Broker.embedded(
        {
            "w1": Worker.spawn(
                [sys.executable, "-m", "somatize.remote.worker", "--store", str(tmp_path)],
                mode="network",
            )
        }
    )

    first = g.forward(None, broker=w)
    second = g.forward(None, broker=w)

    assert torch.equal(first, torch.tensor([1.0])), first
    assert torch.equal(second, torch.tensor([1.0])), "the worker ran it again"


# A worker has one catalog, so provisioning it twice replaces what was live.


class Recording(Broker):
    """A broker that writes down what it handed over. A subclass, so only that is faked."""

    def provision(self, host, kind, ident, blob, runtime):
        self.told.append((host, ident))


def recording(workers):
    broker = Recording.embedded(workers)
    broker.told = []
    return broker


def two_nodes_apart():
    """One node on `w1`, one on `w2`; whether those are one machine is what varies."""
    return Graph.somatize(Add(1).named("a").at("w1") >> Add(2).named("b").at("w2"))


def artifact_of(graph, *ids, mode="network"):
    """The id the artifact of exactly these nodes would have."""
    nodes = {one: graph.implementation(one) for one in ids}
    _, ident, _ = Worker.at("wherever:7000", mode=mode).packed(nodes)
    return ident


def test_two_names_for_one_place_are_told_once_each_about_one_catalog():
    g = two_nodes_apart()
    one_box = recording(
        {
            "w1": Worker.at("box:7000", mode="network"),
            "w2": Worker.at("box:7000", mode="network"),
        }
    )

    g.provision(one_box)

    assert [host for host, _ in one_box.told] == ["w1", "w2"], "both names are told"
    assert {ident for _, ident in one_box.told} == {artifact_of(g, "a", "b")}, (
        "and what they are told about is the artifact holding **both** nodes"
    )


def test_while_two_addresses_are_two_catalogs_with_half_each():
    # Without this, the one above passes even if grouping collapses everything.
    g = two_nodes_apart()
    apart = recording(
        {
            "w1": Worker.at("box:7000", mode="network"),
            "w2": Worker.at("other:7000", mode="network"),
        }
    )

    g.provision(apart)

    assert apart.told == [("w1", artifact_of(g, "a")), ("w2", artifact_of(g, "b"))]


def test_two_names_for_one_place_packed_differently_is_refused_by_name():
    # One catalog cannot be both, so it names the two hosts and what each asked.
    g = two_nodes_apart()
    both_ways = Broker.embedded(
        {
            "w1": Worker.at("box:7000", mode="network"),
            "w2": Worker.at("box:7000", mode="project"),
        }
    )

    with pytest.raises(ValueError, match="same place") as why:
        g.provision(both_ways)

    assert "w1" in str(why.value) and "w2" in str(why.value)


def test_a_host_the_broker_never_heard_of_is_left_out_and_not_raised_over():
    # Not this step's failure to report: the run says so with the slice in hand.
    g = two_nodes_apart()
    half_known = recording({"w1": Worker.at("box:7000", mode="network")})

    g.provision(half_known)

    assert half_known.told == [("w1", artifact_of(g, "a"))]
