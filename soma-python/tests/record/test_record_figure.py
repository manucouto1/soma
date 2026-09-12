"""A run, drawn while it happens and after it is over.

Those two are one figure: a fact read back is the very dict a watcher was
handed, so `Live` and `progress` cannot slowly stop agreeing.
"""

import math

import pytest

from somatize import Graph, Node, Recorder, Store, _theme
from somatize._graph import figure as graph_figure
from somatize.record import Live, progress, spent
from somatize.record import _figure as drawn

pytest.importorskip("plotly")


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


def series(figure, named):
    (trace,) = [one for one in figure.data if one.name == named]
    return list(trace.y)


def run(g, store, live=None, steps=20):
    """A run written down and, if there is one, watched live at the same time."""
    recorder = Recorder(store, run="tuesday", summarising=["loss"])
    for step in range(steps):
        g.forward(0.0, watching=[recorder, live] if live else recorder)
        loss = {"fact": "loss", "value": math.exp(-step / 6)}
        recorder(loss)
        if live:
            live(loss)
    return recorder


def test_live_and_read_back_draw_the_same_thing(g, tmp_path):
    store, live = Store(str(tmp_path)), Live(title="tuesday")
    run(g, store, live)

    there = progress(store, run="tuesday")
    here = live.figure()
    for named in ("loss", "loss, smoothed", "took"):
        assert series(here, named) == pytest.approx(series(there, named))


def test_live_keeps_one_row_per_forward_and_not_one_per_fact(g, tmp_path):
    # It grows with the steps and not the facts: a hundred nodes is one row.
    live = Live()
    run(g, Store(str(tmp_path)), live, steps=12)

    assert len(live.rows) == 12


def test_the_smoothed_line_stays_inside_what_was_measured():
    # A spline could dip below a minimum that never happened; a mean cannot.
    raw = [2.0, 0.1, 1.7, 0.3, 1.5, 0.2, 1.1]

    smoothed = drawn._smoothed(raw, window=3)

    assert min(smoothed) >= min(raw)
    assert max(smoothed) <= max(raw)


def test_the_mean_is_centred_and_not_trailing():
    # A trailing mean is the same curve shifted right, which reads as disagreement.
    raw = [0.0] * 5 + [1.0] * 5

    smoothed = drawn._smoothed(raw, window=5)

    assert smoothed[4] == pytest.approx(0.4), "two of the five ahead are ones"
    assert smoothed[5] == pytest.approx(0.6), "and symmetric across the step"


def test_asking_for_no_smoothing_gives_back_what_was_measured():
    raw = [3.0, 1.0, 2.0]

    assert drawn._smoothed(raw, window=0) == raw


def test_a_forward_with_no_loss_is_a_gap_and_not_a_zero(g, tmp_path):
    # `None` breaks the line; zero would read as the best result of the run.
    store = Store(str(tmp_path))
    recorder = Recorder(store, run="tuesday", summarising=["loss"])
    g.forward(0.0, watching=recorder)
    recorder({"fact": "loss", "value": 0.5})
    g.forward(0.0, watching=recorder)

    assert series(progress(store, run="tuesday"), "loss") == [0.5, None]


def test_a_forward_that_broke_is_marked_and_only_then_is_it_in_the_legend(tmp_path):
    fine, store = Graph.somatize(Add(1).named("a")), Store(str(tmp_path))
    run(fine, store, steps=2)
    (quiet,) = [one for one in progress(store, run="tuesday").data if one.name == "broke"]
    assert quiet.showlegend is False, "nothing broke, so it is not in the legend"

    broken = Graph.somatize(Add(1).named("a") >> Boom().named("boom"))
    with pytest.raises(Exception):
        broken.forward(0.0, watching=Recorder(store, run="wednesday"))

    (marked,) = [one for one in progress(store, run="wednesday").data if one.name == "broke"]
    assert list(marked.x) == [0]
    assert marked.showlegend is True


def test_the_title_says_what_the_figure_is_showing(g, tmp_path):
    store = Store(str(tmp_path))
    run(g, store, steps=3)

    assert "3 forwards" in progress(store, run="tuesday").layout.title.text


def test_a_node_is_coloured_by_where_it_ran_and_by_nothing_else(tmp_path):
    # Hue says where, never good-or-bad, out of the same table as the graph.
    on_device = Graph.somatize(Add(1).named("a").on("cuda:0") >> Add(2).named("b"))
    store = Store(str(tmp_path))
    on_device.forward(0.0, watching=Recorder(store, run="tuesday"))

    bars = spent(store, run="tuesday").data[0]
    where = dict(zip(bars.y, bars.marker.color))
    assert where["a"] == _theme.PALETTE["cuda"][0]
    assert where["b"] == _theme.PALETTE["cpu"][0]


def test_the_graph_and_the_run_are_drawn_from_the_same_table():
    # A library whose graph is light and whose curves are dark is two libraries.
    assert graph_figure.PALETTE is _theme.PALETTE


def test_without_plotly_drawing_says_how_to_get_it(g, tmp_path, monkeypatch):
    store = Store(str(tmp_path))
    run(g, store, steps=1)

    def no_plotly():
        raise RuntimeError("drawing needs plotly")

    monkeypatch.setattr(_theme, "plotly", no_plotly)
    with pytest.raises(RuntimeError, match="needs plotly"):
        progress(store, run="tuesday")


def test_a_live_view_outside_a_notebook_reads_as_nothing(g, tmp_path):
    # Plotly answers `{}` with no renderer, and an empty bundle must become `None`.
    live = Live()
    run(g, Store(str(tmp_path)), live, steps=2)

    assert live._repr_mimebundle_() is None
