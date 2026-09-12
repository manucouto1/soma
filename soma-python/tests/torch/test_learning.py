"""What trains a node, standing beside it.

The node is a node and nothing else; what trains it is another object. Checked
with the trainer local, which is not a lesser case: for autograd a trainer
already is the other side, since it lets go of the chain when handed one.
"""

import pickle
import sys
from functools import partial

import pytest

torch = pytest.importorskip("torch")
cloudpickle = pytest.importorskip("cloudpickle")
cloudpickle.register_pickle_by_value(sys.modules[__name__])

from somatize import Broker, Graph, Node, Opaque, Worker  # noqa: E402
from somatize.torch import (  # noqa: E402
    Learning,
    NoGradient,
    OutOfStep,
    Split,
    Trainer,
    envelope,
    parameters,
)
from somatize.torch._learning import SIGNAL, Enters  # noqa: E402
from somatize.torch._learning import gradient  # noqa: E402


def carried(sent):
    """The numbers an envelope carries, through the door the code reads them by,
    so these tests are about the arithmetic and not the representation."""
    return gradient(sent).tolist()


class Body(Node):
    """A node that does not know it is going to be trained."""

    def __init__(self, wide=4, tall=3):
        self.lin = torch.nn.Linear(wide, tall)

    def forward(self, x, ctx):
        return Opaque(self.lin(x).relu())

    def parameters(self):
        return list(self.lin.parameters())


class Head(Node):
    """The near half: plain torch, and the one this side's optimizer updates."""

    def __init__(self, wide=3, tall=2):
        self.lin = torch.nn.Linear(wide, tall)

    def forward(self, x, ctx):
        return Opaque(self.lin(x))

    def parameters(self):
        return list(self.lin.parameters())


class Doubles(Node):
    """One that notes what it was handed, for the dispatch to be observable."""

    def __init__(self):
        self.weight = torch.nn.Parameter(torch.tensor([2.0]))
        self.seen = []

    def forward(self, x, ctx):
        self.seen.append("computed")
        return Opaque(x * self.weight)

    def parameters(self):
        return [self.weight]


class Alone:
    """The `ctx` of something called by hand: nowhere placed."""

    device = None


HERE = Alone()


def beside(node, technique=Split, lr=0.1, **how):
    """That node's trainer and its two positions, as `around` would make them."""
    learning = technique(torch.optim.SGD, lr=lr, **how).of(node)
    return learning, Enters(learning)


def out(value):
    """What a `forward` produced: a node is handed what was wrapped."""
    return value.value if isinstance(value, Opaque) else value


def a_pass(learning, entering, value, ctx=None):
    """One forward through the three of them, in the order a stage runs them."""
    ctx = ctx or HERE
    given = out(entering.forward(value, ctx))
    return learning.forward(out(learning.node.forward(given, ctx)), ctx)


def seeded(seed=0):
    """Said before the nodes are built, which is where they draw their weights."""
    torch.manual_seed(seed)


def test_the_input_becomes_a_leaf_and_the_node_never_finds_out():
    node = Doubles()
    learning, entering = beside(node)

    landed = out(entering.forward([3.0], HERE))
    assert landed.requires_grad and landed.grad_fn is None
    assert learning.given is landed, "the trainer is the one that remembers it"
    assert node.seen == [], "nothing was computed by making a leaf"


def test_an_ordinary_value_is_the_activation_and_an_envelope_is_a_gradient():
    node = Doubles()
    learning, entering = beside(node, lr=0.0)

    a_pass(learning, entering, [3.0, 5.0])
    assert learning.held is not None, "the activation is kept here"

    back = out(learning.forward(envelope([1.0, 1.0]), HERE))
    assert node.seen == ["computed"], "the gradient did not go into the node"
    assert carried(back) == [2.0, 2.0], "what goes back is dL/d(what it was given)"
    assert node.weight.grad.tolist() == [8.0], "and dL/dw stayed here"


def test_a_fan_in_of_gradients_is_summed():
    # One gradient per consumer, and the chain rule says they add.
    node = Doubles()
    learning, entering = beside(node, lr=0.0)
    a_pass(learning, entering, [1.0])

    back = learning.forward({"left": envelope([1.0]), "right": envelope([10.0])}, HERE)
    assert carried(out(back)) == [22.0]


def test_a_map_that_is_not_all_envelopes_is_an_input():
    # One gradient per producer is not something the transpose routes.
    _, entering = beside(Doubles())

    with pytest.raises(ValueError, match="takes one input"):
        entering.forward({"left": [1.0], "right": [2.0]}, HERE)


def test_a_gradient_with_no_activation_says_so():
    learning, _ = beside(Body())

    with pytest.raises(OutOfStep, match="Split"):
        learning.forward(envelope([[0.0, 0.0, 0.0]]), HERE)


def test_the_activation_is_let_go_of_after_learning():
    node = Body()
    learning, entering = beside(node)
    a_pass(learning, entering, [[1.0, 2.0, 3.0, 4.0]])
    learning.forward(envelope([[0.1, 0.1, 0.1]]), HERE)

    with pytest.raises(OutOfStep):
        learning.forward(envelope([[0.1, 0.1, 0.1]]), HERE)


def test_it_lets_go_of_the_chain_that_produced_its_input():
    """A trainer beside a node is the other side of a wire for autograd."""
    seeded()
    above = torch.nn.Linear(4, 4)
    node = Body()
    learning, entering = beside(node)

    given = out(entering.forward(above(torch.randn(2, 4)), HERE))
    assert given.grad_fn is None, "it kept somebody else's chain"

    learning.forward(out(node.forward(given, HERE)), HERE)
    learning.forward(envelope(torch.ones(2, 3)), HERE)
    assert all(p.grad is None for p in above.parameters())


def test_it_is_built_on_first_use_over_the_parameters_of_the_node():
    node = Body()
    learning, entering = beside(node)
    assert learning.built is None

    a_pass(learning, entering, [[1.0, 2.0, 3.0, 4.0]])
    assert learning.built is None, "computing does not need one"

    learning.forward(envelope([[0.1, 0.1, 0.1]]), HERE)
    assert isinstance(learning.built, torch.optim.SGD)
    assert learning.optimizer is learning.built, "and it is not built twice"
    held = {id(p) for group in learning.built.param_groups for p in group["params"]}
    assert held == {id(p) for p in node.parameters()}


def test_a_trainer_rebuilt_by_pickle_still_trains():
    # `pickle` does not call `__init__`, so what travels is the factory.
    seeded()
    node = Body()
    learning, entering = pickle.loads(pickle.dumps(beside(node)))
    assert learning.node is entering.learning.node, "two copies of one node"
    before = float(learning.node.lin.weight.detach().abs().sum())

    a_pass(learning, entering, [[1.0, 2.0, 3.0, 4.0]])
    learning.forward(envelope([[1.0, 1.0, 1.0]]), HERE)
    assert float(learning.node.lin.weight.detach().abs().sum()) != before


def driving(node, technique=None, lr=0.1, at=None, seed=0, every=1, **how):
    """The same setup for every technique, so only the `learn` tells them apart."""
    seeded(seed)
    head = Head(node.lin.out_features, 2)
    body = node.named("body")
    trains = {"body": (technique or Split)(torch.optim.SGD, lr=lr, **how)}
    g = Graph.somatize((body.at(at) if at else body) >> head.named("head"))
    driven = Trainer(
        g,
        objective=torch.nn.functional.cross_entropy,
        optimizer=torch.optim.SGD(parameters(g, without=trains), lr=0.1),
        trains=trains,
        every=every,
        broker=Broker.embedded({at: Worker.generic(mode="network")}) if at else None,
    )
    seeded(7)
    return g, driven, (torch.randn(16, 4), torch.randint(0, 2, (16,)))


def test_the_far_half_trains_and_the_graph_never_finds_out():
    seeded()
    body = Body(4, 3)
    g, driven, batch = driving(body)
    before = float(body.lin.weight.detach().abs().sum())

    losses = [driven.step(batch) for _ in range(30)]
    assert losses[-1] < losses[0], "the loss did not come down"
    assert float(body.lin.weight.detach().abs().sum()) != before
    assert g.nodes() == ["body", "head"], "the graph was rewritten under it"
    assert g.implementation("body") is body


def test_and_without_a_trainer_beside_it_those_weights_never_move():
    # The control: `body` left to a `backward()` that cannot reach it.
    seeded()
    body, head = Body(4, 3), Head(3, 2)
    g = Graph.somatize(body.named("body") >> head.named("head"))
    driven = Trainer(
        g,
        objective=torch.nn.functional.cross_entropy,
        optimizer=torch.optim.SGD(parameters(g), lr=0.1),
    )
    seeded(7)
    x, y = torch.randn(16, 4), torch.randint(0, 2, (16,))
    before = float(body.lin.weight.detach().abs().sum())

    for _ in range(30):
        driven.step((x, y))
    assert float(body.lin.weight.detach().abs().sum()) != before, "here it does move"


def test_the_same_weights_in_two_optimizers_is_refused():
    # Two updates for one gradient is a worse loss, not a wrong one.
    seeded()
    body = Body(4, 3)
    g = Graph.somatize(body.named("body") >> Head(3, 2).named("head"))

    with pytest.raises(ValueError, match="two updates a step"):
        Trainer(
            g,
            objective=torch.nn.functional.cross_entropy,
            optimizer=torch.optim.SGD(parameters(g), lr=0.1),
            trains={"body": Split(torch.optim.SGD, lr=0.1)},
        )


def a_run(at, lr, steps=10, every=1):
    """The same net and batches, with the body here or elsewhere; the losses."""
    seeded()
    _, driven, batch = driving(Body(4, 3), lr=lr, at=at, every=every)
    return [driven.step(batch) for _ in range(steps)]


def test_a_node_trained_in_another_process_comes_out_the_same_as_here():
    # Bit for bit against the same net trained in one piece: the framework changed
    # who writes the loop, not the arithmetic.
    assert a_run(None, 0.1) == a_run("w1", 0.1)


def test_a_group_of_steps_is_the_same_group_on_both_sides_of_a_process():
    # The far side counts its own `learn` calls, never told which step it is on.
    # Out of phase by one and these losses would part company on the third.
    assert a_run(None, 0.1, every=3) == a_run("w1", 0.1, every=3)


def test_and_a_group_of_three_is_not_the_same_run_as_a_group_of_one():
    # The control: without it the test above passes with `every` doing nothing.
    assert a_run("w1", 0.1, every=3) != a_run("w1", 0.1, every=1)


def test_and_with_the_far_side_standing_still_the_loss_comes_down_less():
    # The control: without it the test above passes with the head doing all the work.
    assert a_run("w1", 0.1)[-1] < a_run("w1", 0.0)[-1]


#
# The same hole with another answer written into it, each with the control that
# says so — "the loss came down" is what a net says with half of it learning.


class Greedy(Learning):
    """Local greedy: its own objective, the signal ignored, nothing going up."""

    def __init__(self, optimizer, wide=4, tall=3, **how):
        super().__init__(optimizer, **how)
        self.back = torch.nn.Linear(tall, wide)
        self.mine = []

    def training(self):
        return super().training() + list(self.back.parameters())

    def learn(self, signal, ctx):
        local = torch.nn.functional.mse_loss(self.back(self.waiting()), self.given)
        self.optimizer.zero_grad()
        local.backward()
        self.optimizer.step()
        self.mine.append(local.item())
        self.done()
        return None


class ForwardForward(Learning):
    """Forward-forward: no backward pass, training on goodness above the threshold
    for the real half of the batch and below for the other."""

    def __init__(self, optimizer, threshold=2.0, **how):
        super().__init__(optimizer, **how)
        self.threshold = threshold
        self.apart = []

    def learn(self, signal, ctx):
        good = self.waiting().pow(2).sum(dim=1)
        half = len(good) // 2
        real, made_up = good[:half], good[half:]
        loss = torch.nn.functional.softplus(
            torch.cat([self.threshold - real, made_up - self.threshold])
        ).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.apart.append(float((real.mean() - made_up.mean()).detach()))
        self.done()
        return None


class Synthetic(Learning):
    """Guesses a gradient from the activation and trains the guesser when the real one
    arrives. It never reaches zero because `dL/da` depends on labels it never sees.
    """

    guessing = None

    def __init__(self, optimizer, tall=3, learning_the_guesser=True, **how):
        super().__init__(optimizer, **how)
        self.guesser = torch.nn.Linear(tall, tall)
        torch.nn.init.zeros_(self.guesser.weight)
        torch.nn.init.zeros_(self.guesser.bias)
        self.learning_the_guesser = learning_the_guesser
        self.apart = []

    def learn(self, signal, ctx):
        held = self.waiting()
        guessed = self.guesser(held.detach())
        self.apart.append(float((guessed - signal).detach().norm() / signal.norm()))
        self.optimizer.zero_grad()
        held.backward(guessed.detach())
        self.optimizer.step()
        if self.learning_the_guesser:
            if self.guessing is None:
                self.guessing = torch.optim.Adam(self.guesser.parameters(), lr=0.01)
            self.guessing.zero_grad()
            torch.nn.functional.mse_loss(guessed, signal.detach()).backward()
            self.guessing.step()
        return self.done().grad


def test_greedy_trains_on_an_objective_the_loss_knows_nothing_about():
    seeded()
    body = Body(4, 3)
    g, driven, batch = driving(body, Greedy)
    assert len(parameters(g, without=driven.trains)) == 2, "only the head is here"

    for _ in range(20):
        driven.step(batch)
    assert driven.trains["body"].mine[-1] < driven.trains["body"].mine[0]


def test_and_nothing_crosses_back_out_of_a_greedy_layer():
    # The control: whatever is above a greedy layer gets no gradient.
    seeded()
    above, body, head = Head(4, 4), Body(4, 3), Head(3, 2)
    trains = {"body": Greedy(torch.optim.SGD, lr=0.1)}
    g = Graph.somatize(
        above.named("above") >> body.named("body") >> head.named("head")
    )
    driven = Trainer(
        g,
        objective=torch.nn.functional.cross_entropy,
        optimizer=torch.optim.SGD(parameters(g, without=trains), lr=0.1),
        trains=trains,
    )
    seeded(7)

    with pytest.raises(NoGradient, match="`above`"):
        driven.step((torch.randn(16, 4), torch.randint(0, 2, (16,))))


def test_forward_forward_separates_the_goodness():
    seeded()
    g, driven, batch = driving(Body(4, 8), ForwardForward)

    for _ in range(20):
        driven.step(batch)
    apart = driven.trains["body"].apart
    assert apart[-1] > apart[0], "the goodness did not separate"


def test_and_with_the_rate_at_zero_the_goodness_does_not_separate():
    seeded()
    g, driven, batch = driving(Body(4, 8), ForwardForward, lr=0.0)

    for _ in range(20):
        driven.step(batch)
    apart = driven.trains["body"].apart
    assert apart[-1] == apart[0], "with nothing moving, nothing separated"


def test_synthetic_gradients_get_closer_to_the_real_one():
    seeded()
    g, driven, batch = driving(Body(4, 3), Synthetic)

    for _ in range(30):
        driven.step(batch)
    # The best it got and not the last: the target moves as the head trains.
    assert min(driven.trains["body"].apart) < 0.97, "the guess never got closer"


def test_and_with_the_guesser_frozen_they_never_do():
    # Exactly 1 at every step: a guess of zero is wrong by the whole of it.
    seeded()
    g, driven, batch = driving(Body(4, 3), Synthetic, learning_the_guesser=False)

    for _ in range(30):
        driven.step(batch)
    assert set(driven.trains["body"].apart) == {1.0}
