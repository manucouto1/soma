"""The example's nodes, imported by both sides.

An `Arc<dyn Node>` does not cross a wire, so either the code is there or it
arrives inside an artifact somebody knows how to open.
"""

import os

from somatize import Node


class Clean(Node):
    def forward(self, text, ctx):
        return text.strip().lower()


class Tokenize(Node):
    def forward(self, text, ctx):
        return text.split()


class Count(Node):
    def forward(self, words, ctx):
        return {"how_many": float(len(words)), "pid": float(os.getpid())}


class Oddities(Node):
    def forward(self, words, ctx):
        return {"long_ones": [w for w in words if len(w) > 5], "pid": float(os.getpid())}


class Join(Node):
    """A fan-in: receives a map keyed by each branch."""

    def forward(self, inputs, ctx):
        return {
            "how_many": inputs["count"]["how_many"],
            "long_ones": inputs["oddities"]["long_ones"],
            "pids": sorted({inputs["count"]["pid"], inputs["oddities"]["pid"]}),
        }


def nodes():
    return {
        "clean": Clean(),
        "tokenize": Tokenize(),
        "count": Count(),
        "oddities": Oddities(),
        "join": Join(),
    }


def graph(Graph, n, distributed=True):
    """The same network, distributed or whole. That it is one expression with and
    without `.at()` is the guarantee: distributing decides where, not what.
    """
    away = (lambda node, host: node.at(host)) if distributed else (lambda node, _: node)
    return Graph.somatize(
        n["clean"].named("clean")
        >> away(n["tokenize"].named("tokenize"), "w1")
        >> (
            away(n["count"].named("count"), "w1")
            | away(n["oddities"].named("oddities"), "w2")
        )
        >> n["join"].named("join")
    )
