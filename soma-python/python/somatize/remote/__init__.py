"""Where a slice goes, who knows where that is, and what runs on the other side.

    from somatize import Broker, Worker

    g = Graph.somatize(Clean() >> Heavy().at("w1"))
    g.forward(x, broker=Broker.embedded({"w1": Worker.at("node3:7000")}))

`Worker` and `Broker` are the client's half: a declaration of an address or a
command, and who resolves it. `worker.py` is the other half — the generic worker
a machine runs, `python -m somatize.remote.worker` — and `_manifest.py` is what
travels between them when the other side already has the project.
"""

from somatize.remote._client import Broker, Worker

__all__ = ["Broker", "Worker"]
