"""The client against a worker that has the project.

No code goes over the wire: names, expected versions and state, with the worker
supplying the code. `--lucky-expected` runs anyway when the versions differ.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from net import graph, nodes  # noqa: E402

from somatize import Broker, Graph, Worker  # noqa: E402

addr = sys.argv[1]
n = nodes()
g = graph(Graph, n)

w1 = Worker.at(addr)          # `project` is the default
w2 = Worker.at(addr)

output = g.forward(
    "  The Dog Runs Quickly  ", broker=Broker.embedded({"w1": w1, "w2": w2})
)
print("OUTPUT", output)
print("HERE", float(os.getpid()))
from somatize.remote._client import _pack  # noqa: E402

print("SIZE", len(_pack(n, "project", ())[1]))
