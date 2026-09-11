"""A cluster that is not a metaphor: four containers, each its own machine.

Each is an image with the wheel and nothing else, so *cannot import your module*
stops being a trick with `sys.path`. Opt-in with `SOMA_CLUSTER=1`.
"""

from __future__ import annotations

import os
import time

import pytest

from somatize import Broker, Graph

from . import nodes  # the module the containers cannot see  # noqa: E402

pipeline = pytest.importorskip("pipeline")  # the one they have mounted


def hostnames(*answers):
    """Which machine each of these came from."""
    return {answer["host"] for answer in answers}


def test_a_worker_with_none_of_your_code_runs_your_nodes(sends_the_code):
    # `Shout` is in a file no image has: if it ran over there, it travelled.
    g = Graph.somatize(nodes.Shout().at("a"))

    out = g.forward("hello", broker=Broker.embedded({"a": sends_the_code("a")}))

    assert out["text"] == "HELLO"
    assert out["host"] != os.uname().nodename, "it ran here"


def test_a_worker_that_has_not_got_your_code_says_so(has_the_code):
    # Sending an unresolvable name has to fail saying which, not inside a `loads`.
    g = Graph.somatize(nodes.Shout().at("a"))

    with pytest.raises(ValueError) as raised:
        g.forward("hello", broker=Broker.embedded({"a": has_the_code("a")}))

    assert "nodes" in str(raised.value), raised.value


def test_two_hosts_are_two_machines(sends_the_code):
    g = Graph.somatize(nodes.Shout().at("a") >> nodes.Wrap().at("b"))

    out = g.forward("hello", broker=Broker.embedded({"a": sends_the_code("a"), "b": sends_the_code("b")}))

    assert out["text"] == "[HELLO]"
    assert out["before"] != out["host"], "both slices ran in the same container"


def test_what_one_produces_reaches_the_other(sends_the_code):
    # Up to the client and down again: only what a slice does not produce travels.
    g = Graph.somatize(nodes.Shout().at("a") >> nodes.Wrap().at("b"))

    out = g.forward("crossing", broker=Broker.embedded({"a": sends_the_code("a"), "b": sends_the_code("b")}))

    assert out["text"] == "[CROSSING]"


def test_two_branches_on_two_machines_really_overlap(sends_the_code):
    # One node per container: in one process the GIL would make it twice as long.
    g = Graph.somatize(nodes.Slow().named("left").at("a") | nodes.Slow().named("right").at("b"))

    started = time.monotonic()
    out = g.forward(None, broker=Broker.embedded({"a": sends_the_code("a"), "b": sends_the_code("b")}))
    took = time.monotonic() - started

    assert len(hostnames(out["left"], out["right"])) == 2
    assert took < nodes.Slow.SECONDS * 1.9, f"they queued up: {took:.2f}s"


def test_names_and_state_are_enough_when_the_worker_has_the_code(has_the_code):
    # `pipeline` is mounted over there, so only its name travels: forty bytes.
    g = Graph.somatize(pipeline.Scale().at("a"))

    assert g.forward(21.0, broker=Broker.embedded({"a": has_the_code("a")})) == 42.0


def test_another_version_of_the_code_stops_the_run(has_the_code):
    # `worker-old` is the same module one version behind: another mount entirely.
    g = Graph.somatize(pipeline.Scale().at("old"))

    with pytest.raises(ValueError) as raised:
        g.forward(21.0, broker=Broker.embedded({"old": has_the_code("old")}))

    said = str(raised.value)
    assert "Scale" in said, said


def test_with_lucky_it_runs_its_own_version_and_says_so(has_the_code, worker_logs):
    # Reported, since a different version in silence is found three days later.
    g = Graph.somatize(pipeline.Scale().at("lucky"))

    assert g.forward(21.0, broker=Broker.embedded({"lucky": has_the_code("lucky")})) == 63.0
    assert "Scale" in worker_logs("worker-lucky")


def test_what_one_worker_kept_another_one_reads(sends_the_code):
    # `a`'s clock reading coming back from `b` proves `b` read and did not compute.
    def stamped(where):
        graph = Graph.somatize(nodes.Stamp().frozen().cached().at(where))
        return graph.forward("one input", broker=Broker.embedded({where: sends_the_code(where)}))

    first = stamped("a")
    second = stamped("b")

    assert second == first, "b answered with what a produced, down to the clock"


def test_a_different_input_is_not_the_same_answer(sends_the_code):
    # Or the test above would pass with a cache that answers the same for all.
    def stamped(text):
        graph = Graph.somatize(nodes.Stamp().frozen().cached().at("a"))
        return graph.forward(text, broker=Broker.embedded({"a": sends_the_code("a")}))

    assert stamped("one thing") != stamped("another thing")


def test_the_artifact_is_kept_where_both_of_them_can_see_it(sends_the_code, in_container):
    # What `a` was sent is in the volume `b` mounts: the shelf is really shared.
    Graph.somatize(nodes.Shout().at("a")).forward(
        "provisioning", broker=Broker.embedded({"a": sends_the_code("a")})
    )

    seen_from_b = in_container(
        "worker-b", "sh", "-c", "cat /store/names/*/* | grep -o 'artifact:[^\"]*'"
    )

    assert "artifact:pickle:" in seen_from_b, seen_from_b


def test_a_node_sent_to_the_gpu_lands_on_the_gpu(gpu, sends_the_code):
    # The core says where and the node moves itself, on two different machines.
    g = Graph.somatize(nodes.OnTheDevice().at("gpu").on("cuda:0"))

    out = g.forward(None, broker=Broker.embedded({"gpu": sends_the_code("gpu")}))

    assert out["cuda"] == 1.0, "that container has no GPU"
    assert out["said"] == "cuda:0"
    assert out["landed"].startswith("cuda"), out["landed"]


def test_the_same_node_on_a_machine_without_one_is_told_nothing(gpu, sends_the_code):
    # A node with no device is unplaced, which is not the same as on the cpu.
    g = Graph.somatize(nodes.OnTheDevice().at("gpu"))

    out = g.forward(None, broker=Broker.embedded({"gpu": sends_the_code("gpu")}))

    assert out["said"] == ""
    assert out["landed"] == "cpu"


def test_training_a_node_on_another_machine_stops_instead_of_half_learning(gpu, sends_the_code):
    # The graph that made the value does not cross back, so these weights never move.
    torch = pytest.importorskip("torch")
    from somatize.torch import NoGradient, Trainer, parameters

    # On `gpu`: the CPU images carry no torch, and a worker says so.
    graph = Graph.somatize(nodes.Trainable().at("gpu") >> nodes.Head())
    trainer = Trainer(
        graph,
        objective=torch.nn.functional.cross_entropy,
        optimizer=torch.optim.SGD(parameters(graph), lr=0.1),
        broker=Broker.embedded({"gpu": sends_the_code("gpu")}),
    )

    with pytest.raises(NoGradient) as raised:
        trainer.step((torch.randn(4, 8).tolist(), torch.tensor([0, 1, 2, 0])))

    assert "`trainable`" in str(raised.value)
    assert "another host" in str(raised.value)


def test_split_learning_trains_the_far_half_over_the_wire(gpu, sends_the_code):
    # Split learning by hand: the far side keeps its activation and gets `dL/da`.
    torch = pytest.importorskip("torch")

    graph = Graph.somatize(nodes.ByHand().at("gpu"))
    broker = Broker.embedded({"gpu": sends_the_code("gpu")})
    torch.manual_seed(0)
    head = torch.nn.Linear(6, 3)
    head_opt = torch.optim.SGD(head.parameters(), lr=0.1)
    x, y = torch.randn(16, 8), torch.randint(0, 3, (16,))

    losses, weights = [], []
    for _ in range(20):
        sent = graph.forward({"kind": "forward", "value": x.tolist()}, broker=broker)
        seam = torch.tensor(sent["value"], dtype=torch.float32, requires_grad=True)
        loss = torch.nn.functional.cross_entropy(head(seam), y)
        head_opt.zero_grad()
        loss.backward()
        head_opt.step()
        back = graph.forward(
            {"kind": "backward", "value": seam.grad.tolist()}, broker=broker
        )
        losses.append(loss.item())
        weights.append(back["weights"])

    assert losses[-1] < losses[0], "the loss did not come down"
    assert weights[-1] != weights[0], "the far half never moved: the gradient did not arrive"
    assert back["host"] != os.uname().nodename, "it all happened here"


def test_the_trainer_writes_that_same_loop(gpu, sends_the_code):
    # The loop above against `Trainer.step`, equal step for step.
    torch = pytest.importorskip("torch")

    from somatize.torch import Split, Trainer, parameters

    def by_hand():
        torch.manual_seed(0)
        far = nodes.ByHand(8, 6, lr=0.1)
        torch.manual_seed(1)
        head = torch.nn.Linear(6, 3)
        graph = Graph.somatize(far.named("far").at("gpu"))
        broker = Broker.embedded({"gpu": sends_the_code("gpu")})
        optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
        losses = []
        for x, y in batches():
            sent = graph.forward(
                {"kind": "forward", "value": x.tolist()}, broker=broker
            )
            seam = torch.tensor(sent["value"], requires_grad=True)
            loss = torch.nn.functional.cross_entropy(head(seam), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            graph.forward(
                {"kind": "backward", "value": seam.grad.tolist()}, broker=broker
            )
            losses.append(loss.item())
        return losses

    def driven():
        torch.manual_seed(0)
        far = nodes.Slab(8, 6)
        torch.manual_seed(1)
        graph = Graph.somatize(far.named("far").at("gpu") >> nodes.Head(6, 3))
        trains = {"far": Split(torch.optim.SGD, lr=0.1)}
        trainer = Trainer(
            graph,
            objective=torch.nn.functional.cross_entropy,
            optimizer=torch.optim.SGD(parameters(graph, without=trains), lr=0.1),
            trains=trains,
            broker=Broker.embedded({"gpu": sends_the_code("gpu")}),
        )
        return [trainer.step(batch) for batch in batches()]

    def batches(how_many=10):
        torch.manual_seed(2)
        x, y = torch.randn(16, 8), torch.randint(0, 3, (16,))
        return [(x, y)] * how_many

    written_here, written_there = by_hand(), driven()
    assert written_there[-1] < written_there[0], "neither of them learnt anything"
    assert written_here == written_there


def test_the_transpose_reaches_the_catalog_the_worker_has_live(sends_the_code):
    # A dict pickles in insertion order, so the transpose moved the id.
    one, other = nodes.Counts("first"), nodes.Counts("second")

    forward = Graph.somatize((one.named("a1") >> other.named("a2")).at("a"))
    assert forward.forward(None, broker=Broker.embedded({"a": sends_the_code("a")}))["times"] == 1.0

    transpose = Graph.somatize((other.named("a2") >> one.named("a1")).at("a"))
    landed = transpose.forward(None, broker=Broker.embedded({"a": sends_the_code("a")}))
    assert landed["called"] == "first", "the ids moved: another object answered"
    assert landed["times"] == 2.0, (
        "the worker started over: the transpose provisioned it again"
    )
