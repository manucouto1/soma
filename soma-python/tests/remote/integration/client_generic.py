"""The client, without writing any worker.

`python -m somatize.remote.worker` runs on the other side and starts empty; `--no-send`
leaves out what has to travel, to see what it says. `sys.path` and not
`PYTHONPATH`, which the worker would inherit and then import `net` by itself.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from net import graph, nodes  # noqa: E402

from somatize import Broker, Graph, Worker  # noqa: E402

n = nodes()
g = graph(Graph, n)

send = [] if "--no-send" in sys.argv else ["net"]
w1 = Worker.generic(mode="network", send=send)
w2 = Worker.generic(mode="network", send=send)

output = g.forward(
    "  The Dog Runs Quickly  ", broker=Broker.embedded({"w1": w1, "w2": w2})
)
print("OUTPUT", output)
print("HERE", float(os.getpid()))
