"""The same module one version behind, mounted into `worker-old`.

Another file in another container's mount, so the fingerprint differs because
the code does. The worker compares and decides: `--strict` stops, `--lucky` runs.
"""

from somatize import Node

FACTOR = 3


class Scale(Node):
    """Multiplies. An older version: it multiplies by something else."""

    def forward(self, x, ctx):
        return x * FACTOR
