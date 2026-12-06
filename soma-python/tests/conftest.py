"""Fake nodes, shared by every test. None of them declares what kind it is."""

import importlib.util
import sys

import pytest

from somatize import Graph, Node

# Without torch, `import torch` finds `tests/torch/` as a namespace: make it fail so importorskip skips.
_torch = importlib.util.find_spec("torch")
if _torch is not None and _torch.origin is None:
    sys.modules["torch"] = None


class Add(Node):
    def __init__(self, how_much):
        self.how_much = how_much

    def forward(self, x, ctx):
        return x + self.how_much


class Identity(Node):
    def forward(self, x, ctx):
        return x


class Mean(Node):
    """An aggregator is a node that reads a map. There is no type behind it."""

    def forward(self, inputs, ctx):
        return sum(inputs.values()) / len(inputs)


@pytest.fixture
def g():
    return Graph()
