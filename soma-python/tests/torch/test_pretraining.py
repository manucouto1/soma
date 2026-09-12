"""Pretraining a body, settling it, and keeping what it produces.

The case the cache was written for, with real gradients: a body trained once, a
head that changes twenty times an afternoon, and a tokenizer with no gradients.
All three are nodes, and only what is *said* about them differs.
"""

import json

import pytest

from somatize import Graph, Node, Opaque

torch = pytest.importorskip("torch")
nn = torch.nn

from somatize.torch import NoGradient, Trainer, freeze, parameters  # noqa: E402

VOCAB, DIM, HID, CLASSES, LENGTH = 32, 8, 6, 3, 4
TEXTS = ["the dog runs", "a cat sleeps", "birds fly high", "the fish swims"]


class Tokenize(Node):
    """Text to ids, deterministic: `hash()` of a str is salted per process."""

    def __init__(self):
        self.calls = 0

    def forward(self, texts, ctx):
        self.calls += 1
        ids = []
        for text in texts:
            words = [sum(map(ord, w)) % VOCAB for w in text.split()][:LENGTH]
            ids.append(words + [0] * (LENGTH - len(words)))
        # A plain list: it crosses, and it is kept, without a codec.
        return ids


class Embed(Node):
    def __init__(self):
        self.table = nn.Embedding(VOCAB, DIM)
        self.calls = 0

    def forward(self, ids, ctx):
        self.calls += 1
        return Opaque(self.table(torch.tensor(ids).long()).mean(dim=1))

    def parameters(self):
        return list(self.table.parameters())

    def state_dict(self):
        return self.table.state_dict()


class Block(Node):
    def __init__(self, wide, tall):
        self.layers = nn.Sequential(nn.Linear(wide, tall), nn.ReLU())
        self.calls = 0

    def forward(self, x, ctx):
        self.calls += 1
        return Opaque(self.layers(x))

    def parameters(self):
        return list(self.layers.parameters())

    def state_dict(self):
        return self.layers.state_dict()


class Decoder(Block):
    """Only for pretraining. It never reaches the graph that gets trained."""


class Head(Node):
    """The classifier: logits, and no activation on them."""

    def __init__(self, wide=HID, tall=CLASSES):
        self.layers = nn.Linear(wide, tall)
        self.calls = 0

    def forward(self, x, ctx):
        self.calls += 1
        return Opaque(self.layers(x))

    def parameters(self):
        return list(self.layers.parameters())

    def state_dict(self):
        return self.layers.state_dict()


@pytest.fixture
def body():
    """Declared once: the same objects in every graph, hence the same weights."""
    torch.manual_seed(0)
    tokenize, embed, block = Tokenize(), Embed(), Block(DIM, HID)
    # An id nobody gives comes from the class, suffixed if it is taken.
    return tokenize >> embed >> block, (tokenize, embed, block)


@pytest.fixture
def batches():
    return [([TEXTS[i], TEXTS[(i + 1) % 4]], torch.tensor([i % CLASSES, 0])) for i in range(4)]


def pretrained(expression, batches):
    """Phase one: train the body against a decoder, and throw the decoder away."""
    graph = Graph.somatize(expression >> Decoder(HID, DIM))
    return Trainer(
        graph,
        objective=torch.nn.functional.mse_loss,
        optimizer=torch.optim.Adam(parameters(graph), lr=1e-2),
    ).fit([(texts, torch.zeros(2, DIM)) for texts, _ in batches], epochs=3)


def settled(expression, head, store, lr=1e-2):
    """Phase two: the same pieces, settled and kept, under a head that trains."""
    graph = Graph.somatize(expression.frozen().cached() >> head)
    return graph, Trainer(
        graph,
        objective=torch.nn.functional.cross_entropy,
        optimizer=torch.optim.Adam(
            [p for p in parameters(graph) if p.requires_grad], lr=lr
        ),
        store=store,
    )


def test_the_body_runs_once_per_batch_and_the_head_once_per_step(body, batches, tmp_path):
    expression, (tokenize, embed, block) = body
    pretrained(expression, batches)
    ran_before = (tokenize.calls, embed.calls, block.calls)

    graph, trainer = settled(expression, Head(HID, CLASSES), str(tmp_path))
    report = trainer.fit(batches, epochs=6)

    head = graph.implementation("head")
    assert head.calls == 24, "six epochs over four batches"
    assert tokenize.calls - ran_before[0] == 4, "one per batch, and never again"
    assert embed.calls - ran_before[1] == 4
    assert block.calls - ran_before[2] == 4
    assert report.loss < report.history[0], "and the head did train"


def test_another_head_over_the_same_body_runs_none_of_it(body, batches, tmp_path):
    # The head changes, and what is underneath was named before it existed.
    expression, (tokenize, embed, block) = body
    pretrained(expression, batches)
    _, first = settled(expression, Head(HID, CLASSES), str(tmp_path))
    first.fit(batches, epochs=2)
    ran = (tokenize.calls, embed.calls, block.calls)

    _, second = settled(expression, Head(HID, CLASSES), str(tmp_path), lr=5e-3)
    report = second.fit(batches, epochs=6)

    assert (tokenize.calls, embed.calls, block.calls) == ran, "not one of them ran"
    assert report.loss < report.history[0]


def test_training_the_head_does_not_move_the_body(body, batches, tmp_path):
    expression, (_, embed, block) = body
    pretrained(expression, batches)
    before = [p.clone() for p in embed.parameters() + block.parameters()]

    graph, trainer = settled(expression, Head(HID, CLASSES), str(tmp_path))
    trainer.fit(batches, epochs=3)

    assert all(
        torch.equal(was, now)
        for was, now in zip(before, embed.parameters() + block.parameters())
    ), "a settled body that moves would make every key kept under it a lie"


def test_the_gradient_reaches_the_head_and_stops_there(body, batches, tmp_path):
    expression, (_, embed, block) = body
    pretrained(expression, batches)
    graph, trainer = settled(expression, Head(HID, CLASSES), str(tmp_path))

    trainer.step(batches[0])

    head = graph.implementation("head")
    assert all(p.grad is not None for p in head.parameters())
    assert all(not p.requires_grad for p in embed.parameters() + block.parameters())


def test_what_is_settled_and_what_is_kept_is_what_was_said(body, batches, tmp_path):
    expression, _ = body
    pretrained(expression, batches)
    graph, _ = settled(expression, Head(HID, CLASSES), str(tmp_path))

    assert list(graph.frozen()) == ["tokenize", "embed", "block"]
    assert list(graph.cached()) == ["tokenize", "embed", "block"]
    assert graph.frozen()["tokenize"] is None, "nothing to hash, and it is settled"
    assert graph.frozen()["embed"].startswith("sha256:")
    assert graph.identities() == {
        "tokenize": "Tokenize",
        "embed": "Embed",
        "block": "Block",
        "head": "Head",
    }


def test_there_is_one_kept_value_per_node_and_batch(body, batches, tmp_path):
    expression, _ = body
    pretrained(expression, batches)
    _, trainer = settled(expression, Head(HID, CLASSES), str(tmp_path))
    trainer.fit(batches, epochs=3)

    # The values and not the records, which count the environment readings too.
    kept = [
        json.loads(record.read_text())["name"]
        for record in (tmp_path / "names").rglob("sha256*")
    ]
    values = [name for name in kept if name.startswith("value:")]
    assert len(values) == 12, f"three kept nodes over four batches: {kept}"


def test_a_tokenizer_is_kept_without_anybody_registering_a_codec(body, batches, tmp_path):
    # A list of ints crosses and is kept as data; `Opaque` is for what cannot.
    expression, (tokenize, _, _) = body
    graph = Graph.somatize(tokenize.frozen().cached())

    first = graph.forward(TEXTS[:2], store=str(tmp_path))
    second = graph.forward(TEXTS[:2], store=str(tmp_path))

    assert tokenize.calls == 1
    assert first == second


def test_it_needs_no_freeze_call_because_it_has_no_state(body, tmp_path):
    # With no gradients and no weights, saying so is all there is to settling.
    expression, (tokenize, _, _) = body
    graph = Graph.somatize(tokenize.frozen().cached())

    assert graph.forward(TEXTS[:2], store=str(tmp_path)) is not None


def test_it_still_has_to_be_declared_settled(body, batches, tmp_path):
    # A tokenizer with an adaptive vocabulary is what this refuses.
    expression, (tokenize, embed, block) = body
    graph = Graph.somatize(tokenize >> (embed >> block).frozen().cached())
    # Obedience is a different complaint, so settle the body out of the way.
    freeze(graph)

    with pytest.raises(ValueError, match="tokenize"):
        graph.forward(TEXTS[:2], store=str(tmp_path))


def test_a_head_that_still_trains_cannot_be_kept(body, batches, tmp_path):
    expression, (tokenize, embed, block) = body
    graph = Graph.somatize(
        expression.frozen() >> Head(HID, CLASSES).frozen().cached()
    )
    freeze(graph, "tokenize", "embed", "block")

    with pytest.raises(ValueError, match="head"):
        graph.forward(TEXTS[:2], store=str(tmp_path))


def test_a_body_declared_settled_and_never_settled_refuses_to_run(body, tmp_path):
    # Without the digest, two checkpoints are kept under one name.
    expression, _ = body
    graph = Graph.somatize(expression.frozen().cached() >> Head(HID, CLASSES))

    with pytest.raises(ValueError, match="under one name"):
        graph.forward(TEXTS[:2], store=str(tmp_path))


def test_the_trainer_settles_what_was_declared_on_its_own(body, batches, tmp_path):
    # Why the tests above never call `freeze`: `Trainer` does it before step one.
    expression, (_, embed, _) = body
    graph, _ = settled(expression, Head(HID, CLASSES), str(tmp_path))

    assert graph.frozen()["embed"].startswith("sha256:")
    assert not any(p.requires_grad for p in embed.parameters())


class Cut(Node):
    """Weights, and an output the backward pass cannot cross: what a node on
    another host looks like from here, and what a cache hit looks like too."""

    def __init__(self):
        self.layers = nn.Linear(DIM, HID)
        self.calls = 0

    def forward(self, x, ctx):
        self.calls += 1
        return Opaque(self.layers(x).detach())

    def parameters(self):
        return list(self.layers.parameters())


@pytest.fixture
def tensors():
    """A batch that goes straight into a `Linear`, without the tokenizer."""
    torch.manual_seed(0)
    return Opaque(torch.randn(2, DIM)), torch.tensor([0, 1])


def test_training_something_the_gradient_never_reaches_stops(tensors):
    # Otherwise the loss comes down on the head while the body never moves.
    cut = Cut()
    graph = Graph.somatize(cut >> Head())
    trainer = Trainer(
        graph,
        objective=torch.nn.functional.cross_entropy,
        optimizer=torch.optim.Adam(parameters(graph), lr=1e-2),
    )

    with pytest.raises(NoGradient) as raised:
        trainer.step(tensors)

    said = str(raised.value)
    assert "`cut`" in said, said
    assert "another host" in said, said


def test_leaving_them_out_of_the_optimizer_is_how_you_say_it_is_deliberate(tensors):
    # Split learning is this: the far side runs its own backward and optimizer.
    cut = Cut()
    graph = Graph.somatize(cut >> Head())
    head = graph.implementation("head")
    trainer = Trainer(
        graph,
        objective=torch.nn.functional.cross_entropy,
        optimizer=torch.optim.Adam(head.parameters(), lr=1e-2),
    )

    assert trainer.step(tensors) > 0.0


def test_a_settled_body_is_not_an_orphan(body, batches, tmp_path):
    # `freeze` leaves `requires_grad` off, so those are done and not waiting.
    expression, _ = body
    _, trainer = settled(expression, Head(HID, CLASSES), str(tmp_path))

    assert trainer.step(batches[0]) > 0.0


def test_it_is_asked_once_and_not_on_every_step(body, batches, tmp_path):
    expression, _ = body
    _, trainer = settled(expression, Head(HID, CLASSES), str(tmp_path))
    trainer.step(batches[0])

    assert trainer._checked, "the second step onwards pays nothing"
