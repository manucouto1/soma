"""The client, starting the workers itself as child processes.

For testing and not the use case — a worker the client starts is no independent
worker — but it shows the plan's shape and that distributing changes no result.
"""

import os

from net import graph, nodes

from somatize import Broker, Graph, Worker

n = nodes()
g = graph(Graph, n)

print("HOSTS", g.hosts())
print("PLAN", g.plan())

w1 = Worker.generic()
w2 = Worker.generic()

output = g.forward(
    "  The Dog Runs Quickly  ", broker=Broker.embedded({"w1": w1, "w2": w2})
)
print("OUTPUT", output)
print("HERE", float(os.getpid()))
