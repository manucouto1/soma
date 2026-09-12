"""The client against a worker that was already running: the use case.

The address arrives as an argument. `sys.path` and not `PYTHONPATH`, since the
worker is somebody else's process and `net` is out of its reach by any means.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from net import graph, nodes  # noqa: E402

from somatize import Broker, Graph, Worker  # noqa: E402

addr = sys.argv[1]
n = nodes()
g = graph(Graph, n)

w1 = Worker.at(addr, mode="network", send=["net"])
w2 = Worker.at(addr, mode="network", send=["net"])

output = g.forward(
    "  The Dog Runs Quickly  ", broker=Broker.embedded({"w1": w1, "w2": w2})
)
print("OUTPUT", output)
print("HERE", float(os.getpid()))
