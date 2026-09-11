"""The nodes the cluster runs, and the containers cannot see this file.

Mounted nowhere and in no image, so whatever a worker executes out of here
travelled.
"""

from __future__ import annotations

import os
import time

from somatize import Node


def whereabouts():
    """Which machine and which process; a container's hostname is its id."""
    return {"host": os.uname().nodename, "pid": float(os.getpid())}


class Shout(Node):
    """Text in, text out. Nothing to install."""

    def forward(self, text, ctx):
        return {"text": text.upper(), **whereabouts()}


class Wrap(Node):
    """Reads what the one before it produced, so something really crosses."""

    def forward(self, got, ctx):
        return {"text": f"[{got['text']}]", "before": got["host"], **whereabouts()}


class Slow(Node):
    """Takes its time: across containers the clock is the honest way to see two overlap."""

    SECONDS = 0.6

    def forward(self, x, ctx):
        time.sleep(self.SECONDS)
        return whereabouts()


class Sized(Node):
    """Produces a list and not a tensor, so a worker with no torch can keep it."""

    def __init__(self, how_many=1000):
        self.how_many = how_many

    def forward(self, seed, ctx):
        base = int(seed)
        return {"data": [float(base + i) for i in range(self.how_many)], **whereabouts()}


class OnTheDevice(Node):
    """Says where torch put its tensor, obeying `ctx.device` like any placed node."""

    def forward(self, x, ctx):
        import torch

        tensor = torch.ones(4)
        if ctx.device:
            tensor = tensor.to(ctx.device)
        return {
            "said": ctx.device or "",
            "landed": str(tensor.device),
            "cuda": float(torch.cuda.is_available()),
            **whereabouts(),
        }
        


class Stamp(Node):
    """A clock reading, unanswerable twice the same: a second run coming back with the
    first one's hostname read the store they share instead of computing.
    """

    def forward(self, x, ctx):
        return {"when": time.monotonic(), **whereabouts()}


class Trainable(Node):
    """Weights on the far side with nothing to receive their gradient here: the loss
    falls because what is downstream learns, and these never move.
    """

    def __init__(self, wide=8, tall=6):
        import torch

        self.lin = torch.nn.Linear(wide, tall)

    def forward(self, x, ctx):
        import torch

        return self.lin(torch.tensor(x, dtype=torch.float32)).tolist()

    def parameters(self):
        return list(self.lin.parameters())


class ByHand(Node):
    """**The control, and nobody should ever write this.** [`Slab`] is the API.

    Split learning by hand, so `test_the_trainer_writes_that_same_loop` can put it
    beside a `Trainer` and show the two give the same losses, step for step.
    """

    def __init__(self, wide=8, tall=6, lr=0.1):
        import torch

        self.lin = torch.nn.Linear(wide, tall)
        self.opt = torch.optim.SGD(self.lin.parameters(), lr=lr)
        self.held = None

    def forward(self, msg, ctx):
        import torch

        value = torch.tensor(msg["value"], dtype=torch.float32)
        if msg["kind"] == "forward":
            self.held = self.lin(value).relu()
            return {"value": self.held.detach().tolist(), **whereabouts()}
        self.opt.zero_grad()
        self.held.backward(value)
        self.opt.step()
        return {"weights": float(self.lin.weight.abs().sum()), **whereabouts()}

    def parameters(self):
        return list(self.lin.parameters())


class Head(Node):
    """The near half: plain torch, and it is the one that gets a gradient."""

    def __init__(self, wide=6, tall=3):
        import torch

        self.lin = torch.nn.Linear(wide, tall)

    def forward(self, x, ctx):
        import torch
        from somatize import Opaque

        # Building a tensor out of a tensor detaches it from the seam.
        landed = x if torch.is_tensor(x) else torch.tensor(x, dtype=torch.float32)
        return Opaque(self.lin(landed))

    def parameters(self):
        return list(self.lin.parameters())


class Slab(Node):
    """A layer and nothing else: no optimizer, no state between calls, no idea anybody
    will train it. What split learning looks like to a user, against [`ByHand`].
    """

    def __init__(self, wide=8, tall=6):
        import torch

        self.lin = torch.nn.Linear(wide, tall)

    def forward(self, x, ctx):
        import torch
        from somatize import Opaque

        landed = x if torch.is_tensor(x) else torch.tensor(x, dtype=torch.float32)
        return Opaque(self.lin(landed).relu())

    def parameters(self):
        return list(self.lin.parameters())


class Counts(Node):
    """How many times this object was asked over there, which shows a second graph
    reaching the live catalog. It restarts if the artifact id changes, and it did.
    """

    def __init__(self, called="one"):
        # A name, or two with the same state are the same bytes.
        self.called = called
        self.times = 0

    def forward(self, x, ctx):
        self.times += 1
        return {"times": float(self.times), "called": self.called, **whereabouts()}
