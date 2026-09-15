"""What happened, read back.

The tests that matter are about what each call costs: the summary is in the
record and the detail in the blob, so a progress view scans and only the
per-node breakdown fetches.
"""

import sys

import pytest

from somatize import Broker, Graph, Node, Recorder, Store
from somatize.record import curve, curve_costs, details, facts, forwards, nodes, runs


class Add(Node):
    def __init__(self, how_much):
        self.how_much = how_much

    def forward(self, x, ctx):
        return x + self.how_much


class Boom(Node):
    def forward(self, x, ctx):
        raise ValueError("I broke")


@pytest.fixture
def g():
    return Graph.somatize(Add(1).named("a") >> Add(10).named("b"))


@pytest.fixture
def store(tmp_path):
    return Store(str(tmp_path))


def trained(g, store, steps=3, **how):
    """A run of `steps` forwards with a loss said after each, like a trainer's."""
    recorder = Recorder(store, run="tuesday", **how)
    for step in range(steps):
        g.forward(0.0, watching=recorder)
        recorder({"fact": "loss", "value": 1.0 / (step + 1)})
    return recorder


def test_a_store_says_which_runs_it_holds(g, store):
    trained(g, store)

    (run,) = runs(store)
    assert run["run"] == "tuesday"
    assert run["forwards"] == 3
    assert run["broke"] == 0
    assert run["took_us"] > 0


def test_what_is_not_a_run_is_not_read_as_one(g, store):
    # A store holds caches and studies too, so belonging is asked, not assumed.
    store.bind("run/not-a-forward", store.put(b"x"))
    store.bind("spam/trial/0/0", store.put(b"y"))
    trained(g, store, steps=1)

    assert [run["run"] for run in runs(store)] == ["tuesday"]


def test_a_store_nobody_recorded_into_says_so_rather_than_failing(store):
    assert runs(store) == []
    assert forwards(store, run="never") == []


def test_every_forward_comes_back_in_order_with_its_numbers_as_numbers(g, store):
    trained(g, store)

    rows = forwards(store, run="tuesday")
    assert [row["forward"] for row in rows] == [0, 1, 2]
    assert all(isinstance(row["took_us"], int) for row in rows)
    assert all(row["nodes"] == 2 for row in rows)


def test_a_forward_that_broke_is_visible_without_reading_its_blob(store):
    g = Graph.somatize(Add(1).named("a") >> Boom().named("boom"))
    recorder = Recorder(store, run="tuesday")
    with pytest.raises(Exception):
        g.forward(0.0, watching=recorder)

    (row,) = forwards(store, run="tuesday")
    assert row["state"] == "broke"
    assert row["nodes"] == 1, "only the one that got to run"


def test_a_summarised_loss_is_read_with_one_scan(g, store):
    trained(g, store, summarising=["loss"])

    assert curve_costs(store, run="tuesday") == "scan"
    assert curve(store, run="tuesday") == [(0, 1.0), (1, 0.5), (2, 1 / 3)]


def test_and_without_summarising_it_is_still_read_and_says_it_cost_more(g, store):
    # A reader quietly a thousand times slower is worse than one that says so.
    trained(g, store)

    assert curve_costs(store, run="tuesday") == "fetch"
    assert curve(store, run="tuesday") == [(0, 1.0), (1, 0.5), (2, 1 / 3)]


def test_anything_a_fact_carries_can_be_a_curve(g, store):
    # `took_us` is in the record already, so how long each step took is free.
    trained(g, store)

    drawn = curve(store, run="tuesday", of="took_us")
    assert [forward for forward, _ in drawn] == [0, 1, 2]
    assert all(took > 0 for _, took in drawn)


def test_the_facts_of_one_forward_are_what_was_seen_live(g, store):
    # The same dicts a watcher was handed: live and read back are one shape.
    seen = []
    recorder = Recorder(store, run="tuesday")
    g.forward(0.0, watching=[recorder, seen.append])

    assert facts(store, run="tuesday", forward=0) == seen


def test_a_forward_that_is_not_there_is_nothing_and_not_a_failure(g, store):
    # A run that is still going has not written the next one yet.
    trained(g, store, steps=1)

    assert facts(store, run="tuesday", forward=9) is None


def test_who_spent_the_time_is_added_up_across_the_forwards(g, store):
    trained(g, store)

    (first, second) = nodes(store, run="tuesday")
    assert {first["node"], second["node"]} == {"a", "b"}
    assert first["ran"] == 3
    assert first["took_us"] >= second["took_us"], "the slowest first"
    assert first["mean_us"] == first["took_us"] / 3


def test_only_the_last_forwards_can_be_asked_for_because_each_costs_a_fetch(g, store):
    trained(g, store, steps=5)

    assert nodes(store, run="tuesday", last=2)[0]["ran"] == 2


def test_a_node_that_was_read_back_is_not_averaged_as_a_fast_one(tmp_path):
    # Averaging over a hit would say a cache makes a node fast.
    g = Graph.somatize(Add(1).named("a").frozen().cached())
    store, kept = Store(str(tmp_path / "runs")), str(tmp_path / "cache")
    recorder = Recorder(store, run="tuesday")

    for _ in range(2):
        g.forward(0.0, store=kept, watching=recorder)

    (a,) = nodes(store, run="tuesday")
    assert a["ran"] == 1, "the second one was read back"
    assert a["recalled"] == 1
    assert a["mean_us"] == a["took_us"], "over the one time it really ran"


def test_a_run_says_what_each_machine_did(tmp_path):
    # The record is written run → forward → node; `fleet` turns it the other way.
    from somatize import Broker, Worker
    from somatize.record import fleet

    g = Graph.somatize(
        Add(1).named("a") >> Add(10).named("b").at("w1") >> Add(100).named("c").at("w2")
    )
    workers = Broker.embedded(
        {
            name: Worker.spawn(
                [sys.executable, "-m", "somatize.remote.worker"], mode="network", send=["test_record"]
            )
            for name in ("w1", "w2")
        }
    )
    store = Store(str(tmp_path))
    recorder = Recorder(store, run="fleet")
    for _ in range(3):
        g.forward(0.0, broker=workers, watching=recorder)

    said = {one["host"]: one for one in fleet(store, run="fleet")}

    assert set(said) == {"here", "w1", "w2"}
    assert said["here"]["nodes"] == ["a"], "a fact with no host ran here"
    assert said["here"]["slices"] == 0, "nothing was sent to this machine"
    assert said["w1"]["nodes"] == ["b"]
    assert said["w1"]["slices"] == 3, "one slice per forward"
    assert said["w2"]["ran"] == 3


def test_and_what_it_was_waited_on_for(tmp_path):
    # The round trip minus what ran over there: neither half belongs to a node.
    from somatize import Broker, Worker
    from somatize.record import fleet

    g = Graph.somatize(Add(1).named("a") >> Add(10).named("b").at("w1"))
    worker = Broker.embedded(
        {
            "w1": Worker.spawn(
            [sys.executable, "-m", "somatize.remote.worker"], mode="network", send=["test_record"]
            ),
        }
    )
    store = Store(str(tmp_path))
    for _ in range(2):
        g.forward(0.0, broker=worker, watching=Recorder(store, run="fleet"))

    away = next(one for one in fleet(store, run="fleet") if one["host"] == "w1")

    assert away["trip_us"] > away["took_us"], "a round trip is more than the work"
    assert away["waiting_us"] == away["trip_us"] - away["took_us"]


def test_a_machine_nobody_sent_anything_to_is_not_in_it(tmp_path):
    # No registry: a machine is in a fleet because it did something.
    from somatize.record import fleet

    g = Graph.somatize(Add(1).named("a"))
    store = Store(str(tmp_path))
    g.forward(0.0, watching=Recorder(store, run="alone"))

    said = fleet(store, run="alone")

    assert [one["host"] for one in said] == ["here"]


def test_the_fleet_is_drawn_working_against_waited_on(tmp_path):
    pytest.importorskip("plotly")
    from somatize import Broker, Worker
    from somatize.record import machines

    g = Graph.somatize(Add(1).named("a") >> Add(10).named("b").at("w1"))
    worker = Broker.embedded(
        {
            "w1": Worker.spawn(
            [sys.executable, "-m", "somatize.remote.worker"], mode="network", send=["test_record"]
            ),
        }
    )
    store = Store(str(tmp_path))
    g.forward(0.0, broker=worker, watching=Recorder(store, run="fleet"))

    figure = machines(store, run="fleet")

    assert [one.name for one in figure.data if one.name] == ["working", "waited on"]
    assert set(figure.data[0].y) == {"here", "w1"}


def test_a_machine_says_what_only_it_can_say(tmp_path):
    # How loaded a machine is cannot be derived from what the client wrote.
    from somatize import Broker, Worker
    from somatize.record import fleet

    g = Graph.somatize(Add(1).named("a") >> Add(10).named("b").at("w1"))
    worker = Broker.embedded(
        {
            "w1": Worker.spawn(
            [sys.executable, "-m", "somatize.remote.worker"], mode="network", send=["test_record"]
            ),
        }
    )
    store = Store(str(tmp_path))
    recorder = Recorder(store, run="m")
    for _ in range(2):
        g.forward(0.0, broker=worker, watching=recorder)

    away = next(one for one in fleet(store, run="m") if one["host"] == "w1")

    assert away["served"] == 2, "it counts what it ran, and says so itself"
    assert away["up_us"] is not None
    assert away["cores"] is None or away["cores"] >= 1


def test_and_it_arrives_saying_which_host_without_anybody_attributing_it(tmp_path):
    # `Answer::Saw` already carries a `Fact`, so a flat carrier rides for free.
    from somatize import Broker, Worker

    g = Graph.somatize(Add(1).named("a") >> Add(10).named("b").at("w1"))
    worker = Broker.embedded(
        {
            "w1": Worker.spawn(
            [sys.executable, "-m", "somatize.remote.worker"], mode="network", send=["test_record"]
            ),
        }
    )
    seen = []

    g.forward(0.0, broker=worker, watching=seen.append)

    said = next(one for one in seen if one["fact"] == "machine")
    assert said["host"] == "w1", "a worker does not know its own name; we do"
    assert "node" not in said, "a machine is not a node"


def test_a_run_with_nobody_else_in_it_says_nothing_about_machines(tmp_path):
    # This machine does not measure itself: it is the one you can run `top` on.
    from somatize.record import fleet

    g = Graph.somatize(Add(1).named("a"))
    store = Store(str(tmp_path))
    g.forward(0.0, watching=Recorder(store, run="alone"))

    here = fleet(store, run="alone")[0]

    assert here["host"] == "here"
    assert here["busy"] is None and here["served"] is None


def _standing(store, port, seconds="0.3"):
    """A worker on a port, writing readings on a clock, that nobody is using."""
    import subprocess
    import time

    said = subprocess.Popen(
        [
            sys.executable, "-m", "somatize.remote.worker",
            "--listen", f"127.0.0.1:{port}", "--store", str(store), "--reporting", seconds,
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    said.stdout.readline()
    time.sleep(float(seconds) * 3)
    return said


def test_a_worker_nobody_is_using_still_says_it_is_there(tmp_path):
    # A worker only speaks when given work, so an idle one needs the clock.
    from somatize.record import standing

    store = Store(str(tmp_path))
    worker = _standing(tmp_path, 7741)
    try:
        said = standing(store)
    finally:
        worker.terminate()

    assert len(said) == 1, said
    one = next(iter(said.values()))
    assert one["served"] == "0", "it has done nothing, and says so"
    assert one["fact"] == "machine"


def test_and_the_name_the_graph_gave_it_is_joined_on(tmp_path):
    # A worker files under what it calls itself; a wired reading is the join.
    from somatize import Broker, Worker
    from somatize.record import fleet

    store = Store(str(tmp_path))
    worker = _standing(tmp_path, 7742)
    try:
        g = Graph.somatize(Add(1).named("a") >> Add(10).named("b").at("w1"))
        away = Broker.embedded(
            {"w1": Worker.at("127.0.0.1:7742", mode="network", send=["test_record"])}
        )
        g.forward(0.0, broker=away, watching=Recorder(store, run="m"))

        said = {one["host"]: one for one in fleet(store, run="m")}
    finally:
        worker.terminate()

    assert set(said) == {"here", "w1"}, "and not one row per name for one machine"
    assert said["w1"]["quiet_s"] == 0, "it wrote, and it is the newest writer"
    assert said["w1"]["busy"] is not None


def test_a_machine_that_wrote_and_was_never_asked_is_there_under_its_own_name(tmp_path):
    # A machine writing that the graph never named, because it placed nothing.
    from somatize.record import fleet

    store = Store(str(tmp_path))
    worker = _standing(tmp_path, 7743)
    try:
        g = Graph.somatize(Add(1).named("a"))
        g.forward(0.0, watching=Recorder(store, run="m"))
        said = {one["host"]: one for one in fleet(store, run="m")}
    finally:
        worker.terminate()

    idle = next(one for host, one in said.items() if host != "here")
    assert idle["slices"] == 0 and idle["ran"] == 0
    assert idle["busy"] is not None, "it said what it is even though nobody asked"


def test_how_quiet_a_machine_is_is_measured_against_the_other_writers(tmp_path):
    # Two clocks on a shared folder: writer against writer makes drift cancel.
    from somatize.record import standing

    store = Store(str(tmp_path))
    digest = store.put(b"")
    store.bind("machine/old", digest, {"fact": "machine", "served": "1"})
    store.bind("machine/new", digest, {"fact": "machine", "served": "2"})

    said = standing(store)

    assert said["new"]["quiet_s"] == 0, "the newest writer is the reference"
    assert said["old"]["quiet_s"] >= 0
    assert said["old"]["quiet_s"] >= said["new"]["quiet_s"]


def test_a_segmented_run_reads_back_like_one_record_per_forward(g, store):
    # `every=2` writes two files a segment instead of four a step, and the readers
    # answer the same questions: the rows are in the blob instead of the meta.
    recorder = trained(g, store, steps=5, every=2, summarising=["loss"])
    recorder.flush()

    assert sorted(b.name for b in store.bound()) == ["run/tuesday/0", "run/tuesday/2", "run/tuesday/4"]
    (run,) = runs(store)
    assert run["forwards"] == 5
    assert run["broke"] == 0
    rows = forwards(store, run="tuesday")
    assert [row["forward"] for row in rows] == [0, 1, 2, 3, 4]
    assert [row["loss.value"] for row in rows] == ["1.0", "0.5", "0.3333333333333333", "0.25", "0.2"]
    assert all("facts" not in row and "forwards" not in row for row in rows[:4])
    assert [fact["fact"] for fact in facts(store, run="tuesday", forward=3)] == ["ran", "ran", "finished", "loss"]
    assert facts(store, run="tuesday", forward=9) is None
    assert curve(store, run="tuesday") == [(n, 1.0 / (n + 1)) for n in range(5)]
    assert curve_costs(store, run="tuesday") == "scan"
    assert nodes(store, run="tuesday")[0]["node"] in ("a", "b")


def test_what_is_said_after_a_flush_still_lands_in_its_forward(g, store):
    recorder = trained(g, store, steps=3, every=10)
    recorder.flush()
    recorder({"fact": "validation", "score": "0.9"})

    said = facts(store, run="tuesday", forward=2)
    assert said[-1] == {"fact": "validation", "score": "0.9"}
    assert len(store.bound()) == 1, "rewritten, not another record"


def test_details_walk_a_run_once_segmented_or_not(g, store):
    # `nodes`, `fleet` and the health readers walk this: a fetch per record, so a
    # segment is read once and not once per forward it holds.
    recorder = trained(g, store, steps=5, every=2)
    recorder.flush()
    plain = Recorder(store, run="plain")
    for _ in range(2):
        g.forward(0.0, watching=plain)

    told = details(store, run="tuesday")
    assert [forward for forward, _ in told] == [0, 1, 2, 3, 4]
    assert [fact["fact"] for fact in told[4][1]] == ["ran", "ran", "finished", "loss"]
    assert [forward for forward, _ in details(store, run="tuesday", last=2)] == [3, 4]
    assert [forward for forward, _ in details(store, run="plain")] == [0, 1]
    assert nodes(store, run="tuesday", last=3)[0]["ran"] == 3
