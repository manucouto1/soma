"""The study, written the way somebody would write it — meant to be read.

    python searching.py <store> <me> <a> <gpu>

Run `n` times against one `<store>` and that is a distributed study. Two
distributions at once and not the same one: the **graph** is cut by `.at()`, the
**study** by `claim`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from cluster import spam  # noqa: E402
from somatize import Broker, Graph, Store, Worker  # noqa: E402
from somatize.data import Parquet  # noqa: E402
from somatize.study import (  # noqa: E402
    DONE,
    PRUNED,
    Pruner,
    Sampler,
    Space,
    curves,
    finished,
    in_flight,
    report,
    take,
)
from somatize.torch import Split, Trainer, parameters  # noqa: E402

STUDY = "spam"
TRIALS = 8
EPOCHS = 3

#: Which way is better, into every record so a reader knows which end is good.
GOAL = "min"

#: Three knobs. `lr` is logarithmic or four fifths of the range sits above 0.06.
space = (
    Space()
    .real("lr", 1e-3, 3e-1, log=True)
    .int("dim", 8, 48)
    .choice("opt", ["adam", "sgd"])
)

#: Even for every prefix, so two machines cannot land on neighbours.
sampler = Sampler.sobol(seed=0)

#: Judged against what finished elsewhere. It stops nothing; the loop does.
pruner = Pruner.median(goal=GOAL, warmup=1, startup=2)

OPTIMIZERS = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}


def search(store, me, at):
    """Take whichever trials nobody has taken, and run them: `n` of these against
    one `store`, with no server and no protocol. Each batch carries a coordinate."""
    batches = spam.batches(store)
    mine = []

    for trial in range(TRIALS):
        # Also what the others hold, or two machines spend two trials on one thing.
        point = sampler.ask(
            space,
            trial,
            finished(store, space, study=STUDY) + in_flight(store, space, study=STUDY),
        )
        if not take(store, point, study=STUDY, trial=trial, me=me, goal=GOAL):
            continue  # somebody else got that number; on to the next

        # A `Point` is a mapping, so it goes straight in without unpacking.
        trainer = training(**point, at=at, store=store)

        drawn, why = [], None
        for left in reversed(range(EPOCHS)):
            epoch = trainer.fit(batches)
            drawn.append(sum(epoch.history) / len(epoch.history))
            report(store, point, drawn, study=STUDY, trial=trial, me=me, goal=GOAL)
            # Asked after the last epoch, a pruner would label a finished trial pruned.
            if left and (why := pruner.verdict(drawn, curves(store, study=STUDY))):
                break

        state = PRUNED if why else DONE
        report(
            store, point, drawn, study=STUDY, trial=trial, me=me,
            state=state, because=why, goal=GOAL,
        )
        mine.append(
            {"trial": trial, "point": str(point), "state": state, "reports": drawn}
        )
    return mine


def training(lr, dim, opt, *, at, store):
    """One configuration, as a graph on two machines and a trainer over it.

    `at` is which port each host name reaches, which is this machine's business.
    The dataset is the first node and stays here: rows are read where the store is.
    """
    graph = Graph.somatize(
        Parquet(store, spam.IN_STORE).named("sms")
        >> spam.Clean().named("clean").at("a")
        >> spam.Embed(dim).named("embed").at("gpu")
        >> spam.Classify(dim, 2).named("head")
    )
    # The trainer travels and stands beside it; no weights ever do.
    trains = {"embed": Split(OPTIMIZERS[opt], lr=lr)}
    return Trainer(
        graph,
        objective=torch.nn.functional.cross_entropy,
        optimizer=OPTIMIZERS[opt](parameters(graph, without=trains), lr=lr),
        trains=trains,
        # Per configuration: a worker handle carries the catalog it provisioned.
        broker=Broker.embedded(
            {
                name: Worker.at(
                    f"127.0.0.1:{port}", mode="network", send=["cluster.spam"]
                )
                for name, port in at.items()
            }
        ),
    )


if __name__ == "__main__":
    store, me, cheap, with_torch = sys.argv[1:5]
    print(
        json.dumps(
            search(Store(store), me, {"a": int(cheap), "gpu": int(with_torch)})
        )
    )
