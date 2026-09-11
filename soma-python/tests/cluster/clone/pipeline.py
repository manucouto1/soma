"""The version of the code a worker with the project already has.

Mounted read-only into `worker-a` and `worker-b`, and imported by the client, so
both sides are at one version and `mode="project"` sends forty bytes.
"""

from somatize import Node

FACTOR = 2


class Scale(Node):
    """Multiplies. The version here is the one the graph is written against."""

    def forward(self, x, ctx):
        return x * FACTOR
