//! The engine, against Rust nodes: no Python in the way.

use crate::doubles::{
    Add, Anything, Cable, EachOne, Fail, Immediate, Journal, Ledger, Mean, MeetingPoint, Mirror,
    Miscounts, Notebook, Opaquely, Panics, Rendezvous, Told, Ubiquitous, Witness,
};
use somatize_core::{
    Cached, Checked, Ctx, Device, Executor, Frozen, Graph, Host, Key, Keys, Node, NodeError,
    NodeId, Outcome, Plan, RunError, Value, compile, distribute, node,
};
use std::sync::Arc;

fn number(v: &Value) -> f64 {
    let Value::Number(x) = v else {
        panic!("expected a number, found {}", v.type_name());
    };
    *x
}

#[test]
fn an_empty_plan_returns_its_input() {
    let out = Executor::new(&Graph::new())
        .run(&Plan::Empty, Value::text("intact"))
        .unwrap();
    assert_eq!(out, Value::text("intact"));
}

#[test]
fn a_chain_chains_the_outputs() {
    let mut g = Graph::new();
    for (id, how_much) in [("a", 1.0), ("b", 10.0), ("c", 100.0)] {
        g.add(id, Arc::new(Add(how_much)), "Add").unwrap();
    }
    g.add_edge("a", "b").unwrap();
    g.add_edge("b", "c").unwrap();

    let plan = compile(&g).unwrap();
    let out = Executor::new(&g).run(&plan, Value::number(0.0)).unwrap();
    assert_eq!(number(&out), 111.0);
}

#[test]
fn several_leaves_come_out_as_a_map_keyed_by_name() {
    let mut g = Graph::new();
    for (id, how_much) in [("source", 1.0), ("left", 10.0), ("right", 100.0)] {
        g.add(id, Arc::new(Add(how_much)), "Add").unwrap();
    }
    g.add_edge("source", "left").unwrap();
    g.add_edge("source", "right").unwrap();

    let plan = compile(&g).unwrap();
    let out = Executor::new(&g).run(&plan, Value::number(0.0)).unwrap();

    // source leaves 1.0, and each branch starts from there.
    assert_eq!(
        out,
        Value::map(vec![
            ("left".to_string(), Value::number(11.0)),
            ("right".to_string(), Value::number(101.0)),
        ])
    );
    assert_eq!(out.get("right"), Some(&Value::number(101.0)));
}

#[test]
fn a_node_with_two_inputs_receives_a_map() {
    let mut g = Graph::new();
    for (id, how_much) in [("left", 10.0), ("right", 100.0)] {
        g.add(id, Arc::new(Add(how_much)), "Add").unwrap();
    }
    g.add("join", Arc::new(Mean), "Mean").unwrap();
    g.add_edge("left", "join").unwrap();
    g.add_edge("right", "join").unwrap();

    let plan = compile(&g).unwrap();
    let out = Executor::new(&g).run(&plan, Value::number(0.0)).unwrap();
    assert_eq!(number(&out), 55.0);
}

#[test]
fn a_diamond_comes_back_round() {
    let mut g = Graph::new();
    for (id, how_much) in [("source", 1.0), ("left", 10.0), ("right", 100.0)] {
        g.add(id, Arc::new(Add(how_much)), "Add").unwrap();
    }
    g.add("join", Arc::new(Mean), "Mean").unwrap();
    for (a, b) in [
        ("source", "left"),
        ("source", "right"),
        ("left", "join"),
        ("right", "join"),
    ] {
        g.add_edge(a, b).unwrap();
    }

    let plan = compile(&g).unwrap();
    let out = Executor::new(&g).run(&plan, Value::number(0.0)).unwrap();
    // source leaves 1.0; branches 11.0 and 101.0; mean 56.0.
    assert_eq!(number(&out), 56.0);
}

#[test]
fn a_filters_failure_says_which_node_it_was() {
    let mut g = Graph::new();
    g.add("bomb", Arc::new(Fail), "Fail").unwrap();

    let plan = compile(&g).unwrap();
    let err = Executor::new(&g).run(&plan, Value::Null).unwrap_err();
    assert!(matches!(err, RunError::Node { ref node, .. } if node.as_str() == "bomb"));
    assert!(err.to_string().contains("I broke"));
}

#[test]
fn what_a_node_kept_is_still_there_the_next_time_the_graph_runs() {
    // The catalog holds **the node**, not a copy per run, so its state outlives
    // a `forward`. That is not incidental — a worker keeping its catalog is what
    // lets an activation stay alive on the far side of a cut, and CU14 rests on
    // it.
    //
    // The other face of it is a trap, and this is where it is written down: a
    // node that counts answers a second run differently from the first, and
    // nothing warns. The engine promises the same **plan**, not that a node
    // without memory is the only kind there is — and now that a node runs to the
    // end on its own, whatever it keeps is entirely its own business.
    struct Counts(std::sync::Mutex<f64>);
    // Nothing declared: what it holds is the count, and a count that goes into
    // a key is the bug CU27 paid for.
    somatize_core::somatize!(Counts);
    impl Node for Counts {
        fn forward(&self, _input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
            let mut times = self.0.lock().expect("nobody poisons this mutex");
            *times += 1.0;
            Ok(Value::number(*times))
        }
    }

    let mut g = Graph::new();
    g.add(
        "counts",
        Arc::new(Counts(std::sync::Mutex::new(0.0))),
        "Counts",
    )
    .unwrap();
    let plan = compile(&g).unwrap();

    let once = Executor::new(&g).run(&plan, Value::Null).unwrap();
    let twice = Executor::new(&g).run(&plan, Value::Null).unwrap();

    assert_eq!(once, Value::number(1.0));
    assert_eq!(
        twice,
        Value::number(2.0),
        "the second run started from scratch"
    );
}

/// Builds the graph, compiles it and runs it with nodes that note where they
/// went. Returns the journal and what came out.
fn run_noting(
    nodes: &[&'static str],
    edges: &[(&str, &str)],
) -> (Arc<Journal>, Result<Value, RunError>) {
    let journal = Journal::new();
    let mut g = Graph::new();
    for id in nodes {
        g.add(*id, Arc::new(Witness(id, Arc::clone(&journal))), "Witness")
            .unwrap();
    }
    for (from, to) in edges {
        g.add_edge(*from, *to).unwrap();
    }
    let plan = compile(&g).unwrap();
    let output = Executor::new(&g).run(&plan, Value::Null);
    (journal, output)
}

#[test]
fn the_real_execution_order_respects_the_edges() {
    // The plan states an order; this checks the one that **actually** happens,
    // with threads in the way. A node cannot have executed before any of its
    // predecessors.
    let edges = [
        ("a", "b"),
        ("b", "b2"),
        ("b2", "b3"),
        ("a", "c"),
        ("c", "c2"),
        ("b3", "d"),
        ("c2", "d"),
    ];
    let (journal, output) = run_noting(&["a", "b", "b2", "b3", "c", "c2", "d"], &edges);
    output.unwrap();

    let order = journal.order();
    assert_eq!(
        order.len(),
        7,
        "they all executed, and exactly once: {order:?}"
    );
    let when = |who: &str| order.iter().position(|n| n == who).unwrap();
    for (from, to) in edges {
        assert!(
            when(from) < when(to),
            "{to} executed before {from}: {order:?}"
        );
    }
}

#[test]
fn a_whole_branch_runs_on_the_same_thread() {
    // It is what decomposing by branch rather than by topological level buys:
    // the branch is pinned to a thread, and the day a node has a device — which
    // in torch is *thread-local* — it is set once and not at every step.
    let (journal, output) = run_noting(
        &["a", "b", "b2", "b3", "c", "c2", "d"],
        &[
            ("a", "b"),
            ("b", "b2"),
            ("b2", "b3"),
            ("a", "c"),
            ("c", "c2"),
            ("b3", "d"),
            ("c2", "d"),
        ],
    );
    output.unwrap();

    assert_eq!(journal.thread_of("b"), journal.thread_of("b2"));
    assert_eq!(journal.thread_of("b2"), journal.thread_of("b3"));
    assert_eq!(journal.thread_of("c"), journal.thread_of("c2"));
    assert_ne!(
        journal.thread_of("b"),
        journal.thread_of("c"),
        "the two branches cannot share a thread, or they are not running at once"
    );
    assert_eq!(
        journal.thread_of("a"),
        journal.thread_of("d"),
        "what is outside the wave runs on the executing thread"
    );
}

#[test]
fn the_branches_of_a_wave_really_do_run_at_the_same_time() {
    // Without sleeping for a millisecond: the two nodes agree to meet, and were
    // they executed one after the other the first would wait for the second
    // until the deadline ran out.
    let point = MeetingPoint::new();
    let mut g = Graph::new();
    for id in ["left", "right"] {
        g.add(
            id,
            Arc::new(Rendezvous {
                point: Arc::clone(&point),
                how_many: 2,
                fails: None,
            }),
            "Rendezvous",
        )
        .unwrap();
    }
    let plan = compile(&g).unwrap();
    assert!(
        matches!(plan, Plan::Wave(_)),
        "two unrelated nodes are a wave"
    );

    Executor::new(&g).run(&plan, Value::Null).unwrap();
}

#[test]
fn three_branches_also_go_at_once() {
    let point = MeetingPoint::new();
    let mut g = Graph::new();
    g.add("source", Arc::new(Immediate), "Immediate").unwrap();
    for id in ["x", "y", "z"] {
        g.add(
            id,
            Arc::new(Rendezvous {
                point: Arc::clone(&point),
                how_many: 3,
                fails: None,
            }),
            "Rendezvous",
        )
        .unwrap();
        g.add_edge("source", id).unwrap();
    }
    let plan = compile(&g).unwrap();
    Executor::new(&g).run(&plan, Value::Null).unwrap();
}

#[test]
fn the_diamond_gives_the_same_result_with_a_wave_as_without_one() {
    // The result cannot depend on whether the branches get spread out or not.
    let mut g = Graph::new();
    for (id, how_much) in [("source", 1.0), ("left", 10.0), ("right", 100.0)] {
        g.add(id, Arc::new(Add(how_much)), "Add").unwrap();
    }
    g.add("join", Arc::new(Mean), "Mean").unwrap();
    g.add_edge("source", "left").unwrap();
    g.add_edge("source", "right").unwrap();
    g.add_edge("left", "join").unwrap();
    g.add_edge("right", "join").unwrap();

    let plan = compile(&g).unwrap();
    let out = Executor::new(&g).run(&plan, Value::number(0.0)).unwrap();
    // 0 → 1 → {11, 101} → mean 56
    assert_eq!(number(&out), 56.0);
}

#[test]
fn what_each_branch_produces_reaches_whoever_reads_it() {
    // Branches work on a copy of what was produced and are merged on rejoining;
    // the join node has to see what both produced, including what happened
    // inside each branch.
    let mut g = Graph::new();
    for (id, how_much) in [
        ("a", 1.0),
        ("b", 10.0),
        ("b2", 20.0),
        ("c", 100.0),
        ("c2", 200.0),
    ] {
        g.add(id, Arc::new(Add(how_much)), "Add").unwrap();
    }
    g.add("d", Arc::new(Mean), "Mean").unwrap();
    for (from, to) in [
        ("a", "b"),
        ("b", "b2"),
        ("a", "c"),
        ("c", "c2"),
        ("b2", "d"),
        ("c2", "d"),
    ] {
        g.add_edge(from, to).unwrap();
    }

    let plan = compile(&g).unwrap();
    let out = Executor::new(&g).run(&plan, Value::number(0.0)).unwrap();
    // 0 → 1 → branch b: 11, 31 · branch c: 101, 301 → mean 166
    assert_eq!(number(&out), 166.0);
}

#[test]
fn two_failing_branches_always_give_the_first_ones_error() {
    // Both genuinely fail at the same time — they agree to meet before breaking
    // — so which one fails first on the clock is a race. The error that counts
    // cannot depend on it: it is the first declared branch's.
    let point = MeetingPoint::new();
    let mut g = Graph::new();
    for (id, message) in [
        ("left", "the left one broke"),
        ("right", "the right one broke"),
    ] {
        g.add(
            id,
            Arc::new(Rendezvous {
                point: Arc::clone(&point),
                how_many: 2,
                fails: Some(message),
            }),
            "Rendezvous",
        )
        .unwrap();
    }
    let plan = compile(&g).unwrap();

    let RunError::Node { node, source } = Executor::new(&g).run(&plan, Value::Null).unwrap_err()
    else {
        panic!("expected a node failure");
    };
    assert_eq!(node.as_str(), "left");
    assert_eq!(source.message(), "the left one broke");
}

#[test]
fn one_branchs_failure_does_not_hide_the_others_if_that_one_comes_first() {
    // The same graph with the branches the other way round gives the other
    // error: it is not that "left" always wins, it is that declaration order
    // wins.
    let mut g = Graph::new();
    g.add("right", Arc::new(Fail), "Fail").unwrap();
    g.add("left", Arc::new(Fail), "Fail").unwrap();

    let plan = compile(&g).unwrap();
    let RunError::Node { node, .. } = Executor::new(&g).run(&plan, Value::Null).unwrap_err() else {
        panic!("expected a node failure");
    };
    assert_eq!(node.as_str(), "right", "`right` was declared first");
}

#[test]
#[should_panic(expected = "I blew up")]
fn a_panic_inside_a_branch_is_not_swallowed() {
    let mut g = Graph::new();
    g.add("healthy", Arc::new(Immediate), "Immediate").unwrap();
    g.add("bad", Arc::new(Panics), "Panics").unwrap();

    let plan = compile(&g).unwrap();
    let _ = Executor::new(&g).run(&plan, Value::Null);
}

#[test]
fn a_wave_that_is_the_whole_plan_returns_the_map_of_its_leaves() {
    let mut g = Graph::new();
    for (id, how_much) in [("one", 1.0), ("other", 2.0)] {
        g.add(id, Arc::new(Add(how_much)), "Add").unwrap();
    }
    let plan = compile(&g).unwrap();
    let out = Executor::new(&g).run(&plan, Value::number(10.0)).unwrap();

    assert_eq!(
        out,
        Value::map(vec![
            ("one".to_string(), Value::number(11.0)),
            ("other".to_string(), Value::number(12.0)),
        ])
    );
}

#[test]
fn a_graph_that_is_not_series_parallel_still_executes_correctly() {
    // The N: not a single wave, but the result is right and `d` sees both
    // inputs.
    let mut g = Graph::new();
    for (id, how_much) in [("a", 1.0), ("b", 2.0), ("c", 100.0)] {
        g.add(id, Arc::new(Add(how_much)), "Add").unwrap();
    }
    g.add("d", Arc::new(Mean), "Mean").unwrap();
    for (from, to) in [("a", "c"), ("a", "d"), ("b", "d")] {
        g.add_edge(from, to).unwrap();
    }

    let plan = compile(&g).unwrap();
    assert!(
        !format!("{plan:?}").contains("Wave"),
        "the N has no series-parallel tree"
    );
    let out = Executor::new(&g).run(&plan, Value::number(0.0)).unwrap();
    // leaves: c = 1+100 = 101, d = mean(a=1, b=2) = 1.5
    assert_eq!(
        out,
        Value::map(vec![
            ("c".to_string(), Value::number(101.0)),
            ("d".to_string(), Value::number(1.5)),
        ])
    );
}

/// A graph of witnesses that note where they were told to run.
fn witnesses(ids: &[&'static str], ledger: &Arc<Ledger>) -> Graph<Checked> {
    let mut g = Graph::new();
    for id in ids {
        g.add(*id, Arc::new(Ubiquitous(id, ledger.clone())), "Ubiquitous")
            .unwrap();
    }
    g
}

#[test]
fn without_a_placement_the_node_sees_no_device() {
    let ledger = Ledger::new();
    let g = witnesses(&["a"], &ledger);

    let plan = compile(&g).unwrap();
    Executor::new(&g).run(&plan, Value::Null).unwrap();

    assert_eq!(ledger.of("a"), None);
}

#[test]
fn the_node_sees_where_it_was_told_to_run() {
    let ledger = Ledger::new();
    let mut g = witnesses(&["a"], &ledger);
    g.entry_mut(&NodeId::from("a")).unwrap().device = Some(Device::Cuda(1));

    let plan = compile(&g).unwrap();
    Executor::new(&g).run(&plan, Value::Null).unwrap();

    assert_eq!(ledger.of("a"), Some(Device::Cuda(1)));
}

#[test]
fn each_node_sees_its_own_and_only_its_own() {
    let ledger = Ledger::new();
    let mut g = witnesses(&["a", "b", "c"], &ledger);
    g.add_edge("a", "b").unwrap();
    g.add_edge("b", "c").unwrap();

    g.entry_mut(&NodeId::from("a")).unwrap().device = Some(Device::Cpu);
    g.entry_mut(&NodeId::from("c")).unwrap().device = Some(Device::Meta);

    let plan = compile(&g).unwrap();
    Executor::new(&g).run(&plan, Value::Null).unwrap();

    assert_eq!(ledger.of("a"), Some(Device::Cpu));
    assert_eq!(ledger.of("b"), None, "nobody catches the neighbour's");
    assert_eq!(ledger.of("c"), Some(Device::Meta));
}

#[test]
fn the_branches_of_a_wave_see_different_devices_each_on_its_own_thread() {
    // It is the reason CU9 came before this: a whole branch runs on one thread,
    // so it can set its device once and have it hold.
    let ledger = Ledger::new();
    let mut g = witnesses(&["source", "left", "right"], &ledger);
    g.add_edge("source", "left").unwrap();
    g.add_edge("source", "right").unwrap();

    g.entry_mut(&NodeId::from("left")).unwrap().device = Some(Device::Cuda(0));
    g.entry_mut(&NodeId::from("right")).unwrap().device = Some(Device::Cuda(1));

    let plan = compile(&g).unwrap();
    assert!(format!("{plan:?}").contains("Wave"));
    Executor::new(&g).run(&plan, Value::Null).unwrap();

    assert_eq!(ledger.of("left"), Some(Device::Cuda(0)));
    assert_eq!(ledger.of("right"), Some(Device::Cuda(1)));
}

#[test]
fn a_place_cannot_be_given_to_someone_who_is_not_there() {
    // This used to say that a bare `Placement` cannot check its ids, and that
    // checking happens where there is a graph in front of you. There is always
    // a graph in front of you now — a device is a field of a node — so naming a
    // stranger is not harmless, it is **unrepresentable**, which is the
    // stronger half of what the old test was protecting. That no node swallows
    // a neighbour's device is `each_node_sees_its_own_and_only_its_own`.
    let ledger = Ledger::new();
    let mut g = witnesses(&["a"], &ledger);

    assert!(g.entry_mut(&NodeId::from("other")).is_none());

    let plan = compile(&g).unwrap();
    Executor::new(&g).run(&plan, Value::Null).unwrap();

    assert_eq!(ledger.of("a"), None);
}

#[test]
fn placing_does_not_change_what_the_graph_produces() {
    let mut g = Graph::new();
    for (id, how_much) in [("a", 1.0), ("b", 10.0)] {
        g.add(id, Arc::new(Add(how_much)), "Add").unwrap();
    }
    g.add_edge("a", "b").unwrap();
    g.entry_mut(&NodeId::from("a")).unwrap().device = Some(Device::Meta);
    g.entry_mut(&NodeId::from("b")).unwrap().device = Some(Device::Cuda(3));

    let plan = compile(&g).unwrap();
    let without = Executor::new(&g).run(&plan, Value::number(0.0)).unwrap();
    let with = Executor::new(&g).run(&plan, Value::number(0.0)).unwrap();

    assert_eq!(number(&without), 11.0);
    assert_eq!(without, with);
}

#[test]
fn a_slice_on_another_host_without_a_transport_stops_saying_which() {
    let g = (node("a", Add(1.0)) >> node("b", Add(1.0)).at("worker1"))
        .checked()
        .unwrap();
    let plan = distribute(&compile(&g).unwrap(), &g);

    let err = Executor::new(&g)
        .run(&plan, Value::number(0.0))
        .unwrap_err();

    assert_eq!(err, RunError::NoTransport(Host::new("worker1")));
    assert!(
        err.to_string().contains("worker1"),
        "the name has to appear in the message: {err}"
    );
}

#[test]
fn without_distributing_the_same_graph_runs_as_always() {
    // The other half of the test above: what stops the execution is the
    // distribution, not the placement. The same graph, said to run on the same
    // host, and a plan that has not been through `distribute` runs in full.
    let g = (node("a", Add(1.0)) >> node("b", Add(1.0)).at("worker1"))
        .checked()
        .unwrap();
    let plan = compile(&g).unwrap();

    assert_eq!(
        number(&Executor::new(&g).run(&plan, Value::number(0.0)).unwrap()),
        2.0
    );
}

#[test]
fn what_runs_away_still_counts_as_a_leaf() {
    // `terminals` goes through a `Remote`: distributing does not change what the
    // graph produces, only where. If it did not go through, the output of a
    // distributed plan would stop being a map and nobody would find out until
    // there was a transport.
    let g = (node("a", Add(1.0)).at("w1") | node("b", Add(2.0)))
        .checked()
        .unwrap();
    let plan = distribute(&compile(&g).unwrap(), &g);

    // Both branches are leaves; the first is away and fails first.
    assert_eq!(
        Executor::new(&g)
            .run(&plan, Value::number(0.0))
            .unwrap_err(),
        RunError::NoTransport(Host::new("w1"))
    );
}

/// A chain of `Add`s. It used to be built twice — one catalog for here, one for
/// "there" — and there is one graph now: what the far side needs travels inside
/// the slice, and the double that plays it reads it from there.
fn both_sides(nodes: &[(&str, f64)], edges: &[(&str, &str)]) -> Graph<Checked> {
    let mut g = Graph::new();
    for (id, how_much) in nodes {
        g.add(*id, Arc::new(Add(*how_much)), "Add").unwrap();
    }
    for (from, to) in edges {
        g.add_edge(*from, *to).unwrap();
    }
    g
}

/// Sends these nodes to `there`.
fn away(mut g: Graph<Checked>, ids: &[&str]) -> Graph<Checked> {
    for id in ids {
        g.entry_mut(&NodeId::from(*id))
            .expect("a node of this graph")
            .host = Some(Host::new("there"));
    }
    g
}

#[test]
fn the_transport_is_sent_only_what_the_slice_needs() {
    // `c` reads from `b`, and `b` ran here. What travels is `b` and nothing
    // else: `a` was also produced here and nobody over there looks at it.
    let g = both_sides(
        &[("a", 1.0), ("b", 10.0), ("c", 100.0)],
        &[("a", "b"), ("b", "c")],
    );
    let g = away(g, &["c"]);
    let mirror = Mirror::new();
    let plan = distribute(&compile(&g).unwrap(), &g);

    let output = Executor::new(&g)
        .reaching("there", &mirror)
        .run(&plan, Value::number(0.0))
        .unwrap();

    assert_eq!(number(&output), 111.0);
    let trips = mirror.trips();
    assert_eq!(trips.len(), 1, "a single trip");
    assert_eq!(
        trips[0].known,
        vec![(NodeId::from("b"), Value::number(11.0))],
        "something is missing from or spare on the wire"
    );
}

#[test]
fn a_slice_that_reads_nothing_from_here_travels_without_cargo() {
    let g = both_sides(&[("a", 1.0)], &[]);
    let g = away(g, &["a"]);
    let mirror = Mirror::new();
    let plan = distribute(&compile(&g).unwrap(), &g);

    Executor::new(&g)
        .reaching("there", &mirror)
        .run(&plan, Value::number(5.0))
        .unwrap();

    let trips = mirror.trips();
    assert!(trips[0].known.is_empty(), "it reads from nobody here");
    assert_eq!(
        trips[0].input,
        Value::number(5.0),
        "but it does need the graph's input"
    );
}

#[test]
fn what_comes_back_is_read_by_whoever_comes_next() {
    let g = both_sides(
        &[("a", 1.0), ("b", 10.0), ("c", 100.0)],
        &[("a", "b"), ("b", "c")],
    );
    let g = away(g, &["b"]);
    let mirror = Mirror::new();
    let plan = distribute(&compile(&g).unwrap(), &g);

    assert_eq!(
        number(
            &Executor::new(&g)
                .reaching("there", &mirror)
                .run(&plan, Value::number(0.0))
                .unwrap()
        ),
        111.0
    );
}

#[test]
fn the_placement_travels_with_the_slice() {
    let g = both_sides(&[("a", 1.0)], &[]);
    let mut g = away(g, &["a"]);
    g.entry_mut(&NodeId::from("a")).unwrap().device = Some(Device::Meta);
    let mirror = Mirror::new();
    let plan = distribute(&compile(&g).unwrap(), &g);

    Executor::new(&g)
        .reaching("there", &mirror)
        .run(&plan, Value::number(0.0))
        .unwrap();

    assert_eq!(
        mirror.trips()[0].slice.entry(&"a".into()).unwrap().device,
        Some(Device::Meta)
    );
}

#[test]
fn whatever_the_transport_says_is_attributed_to_the_host() {
    let g = both_sides(&[("a", 1.0)], &[]);
    let g = away(g, &["a"]);
    let cable = Cable("the network went down");
    let plan = distribute(&compile(&g).unwrap(), &g);

    let err = Executor::new(&g)
        .reaching("there", &cable)
        .run(&plan, Value::number(0.0))
        .unwrap_err();

    assert_eq!(
        err,
        RunError::Transport {
            host: Host::new("there"),
            source: somatize_core::TransportError::new("the network went down"),
        }
    );
    let said = err.to_string();
    assert!(
        said.contains("there") && said.contains("the network went down"),
        "{said}"
    );
}

#[test]
fn distributed_or_not_the_result_is_the_same() {
    // The invariant that makes distributing a decision and not a change of
    // semantics. Over a diamond, which is where most things can go wrong.
    let mut g = Graph::new();
    for id in ["s", "l", "r"] {
        g.add(id, Arc::new(Add(1.0)), "Add").unwrap();
    }
    g.add("j", Arc::new(Mean), "Mean").unwrap();
    for (from, to) in [("s", "l"), ("s", "r"), ("l", "j"), ("r", "j")] {
        g.add_edge(from, to).unwrap();
    }

    let whole = Executor::new(&g)
        .run(&compile(&g).unwrap(), Value::number(0.0))
        .unwrap();

    for sent_away in [
        vec!["l"],
        vec!["l", "r"],
        vec!["j"],
        vec!["s", "l", "r", "j"],
    ] {
        let spread = away(g.clone(), &sent_away);
        let mirror = Mirror::new();
        let plan = distribute(&compile(&spread).unwrap(), &spread);
        let distributed = Executor::new(&spread)
            .reaching("there", &mirror)
            .run(&plan, Value::number(0.0))
            .unwrap();

        assert_eq!(
            distributed, whole,
            "sending {sent_away:?} away gives something else"
        );
    }
}

#[test]
fn resume_feeds_in_what_it_was_given_as_if_it_had_produced_it() {
    let mut g = Graph::new();
    g.add("b", Arc::new(Add(10.0)), "Add").unwrap();
    let plan = Plan::Execute {
        node: "b".into(),
        from: vec!["a".into()],
    };

    let outcome = Executor::new(&g)
        .resume(
            &plan,
            Value::Null,
            vec![(NodeId::from("a"), Value::number(1.0))],
            Vec::new(),
        )
        .unwrap();

    assert_eq!(number(&outcome.last), 11.0);
}

#[test]
fn resume_does_not_return_what_arrived() {
    // Whoever sent it already has it; returning it would pay for the wire twice.
    let mut g = Graph::new();
    g.add("b", Arc::new(Add(10.0)), "Add").unwrap();
    let plan = Plan::Execute {
        node: "b".into(),
        from: vec!["a".into()],
    };

    let outcome = Executor::new(&g)
        .resume(
            &plan,
            Value::Null,
            vec![(NodeId::from("a"), Value::number(1.0))],
            Vec::new(),
        )
        .unwrap();

    assert_eq!(
        outcome.produced,
        vec![(NodeId::from("b"), Value::number(11.0))]
    );
}

#[test]
fn resume_returns_what_was_produced_ordered_by_id() {
    // A `HashMap` iterates differently in each process, and this crosses exactly
    // that boundary: without an order, two equal runs would give different bytes.
    let mut g = Graph::new();
    for id in ["z", "a", "m"] {
        g.add(id, Arc::new(Add(1.0)), "Add").unwrap();
    }
    let plan = compile(&g).unwrap();

    let outcome = Executor::new(&g)
        .resume(&plan, Value::number(0.0), Vec::new(), Vec::new())
        .unwrap();

    assert_eq!(
        outcome
            .produced
            .iter()
            .map(|(id, _)| id.as_str())
            .collect::<Vec<_>>(),
        ["a", "m", "z"]
    );
}

#[test]
fn resume_of_an_empty_plan_returns_its_input_and_nothing_produced() {
    assert_eq!(
        Executor::new(&Graph::new())
            .resume(&Plan::Empty, Value::number(7.0), Vec::new(), Vec::new())
            .unwrap(),
        Outcome {
            last: Value::number(7.0),
            produced: Vec::new(),
            keys: Vec::new(),
        }
    );
}

#[test]
fn what_stayed_over_there_names_both_ends_when_somebody_here_reads_it() {
    // The slice answers fine: what it produced in the middle was read where it
    // ran, and its own value travels. What cannot happen is somebody **here**
    // reading that middle — and the walk says which value and which reader,
    // instead of finding a hole where a predecessor should be.
    // `opaque` runs over there and produces something that only exists in the
    // process it ran in, so it cannot come back — the double executes the very
    // slice that crossed, which is where `Opaquely` sits.
    let mut g = Graph::new();
    g.add("opaque", Arc::new(Opaquely), "Opaquely").unwrap();
    g.add("reads", Arc::new(Anything), "Anything").unwrap();
    g.add("c", Arc::new(Add(1.0)), "Add").unwrap();
    g.add_edge("opaque", "reads").unwrap();
    g.add_edge("opaque", "c").unwrap();
    let mirror = Mirror::new();

    let step = |id: &str, from: &[&str]| Plan::Execute {
        node: id.into(),
        from: from.iter().map(|each| NodeId::from(*each)).collect(),
    };
    let plan = Plan::Sequence(vec![
        Plan::Remote {
            host: Host::new("there"),
            inner: Box::new(Plan::Sequence(vec![
                step("opaque", &[]),
                step("reads", &["opaque"]),
            ])),
        },
        step("c", &["opaque"]),
    ]);

    let said = Executor::new(&g)
        .reaching("there", &mirror)
        .run(&plan, Value::Null)
        .unwrap_err()
        .to_string();

    assert!(said.contains("`c`") && said.contains("`opaque`"), "{said}");
    assert!(said.contains("stayed where it ran"), "{said}");
}

#[test]
fn an_outcome_leaves_behind_what_cannot_travel_and_keeps_what_it_answers_with() {
    // `last` has a reader on the other side by definition, so it is not
    // filtered; what is, is the middle of the slice, read where it ran.
    let outcome = Outcome {
        last: Value::number(1.0),
        produced: vec![
            (NodeId::from("live"), Value::opaque(7u32)),
            (NodeId::from("plain"), Value::number(2.0)),
        ],
        keys: Vec::new(),
    };

    assert_eq!(
        outcome.travelling().produced,
        vec![(NodeId::from("plain"), Value::number(2.0))]
    );
}

/// A graph of one node that writes itself down when it runs.
fn watched(who: &'static str) -> (Graph<Checked>, Arc<Journal>) {
    let journal = Journal::new();
    let graph = node(who, Witness(who, journal.clone()))
        .frozen()
        .cached()
        .checked()
        .unwrap();
    (graph, journal)
}

#[test]
fn the_graph_input_is_weighed_once_and_not_once_more_for_the_root() {
    // A toll, and the only one naming cannot argue away: everything but the
    // input is already a name, so a cache has to look at all of the input, on
    // every step, hit or miss. CU24 measured 121 ms for a 19 MB batch.
    //
    // `run` weighs it for the record before the walk begins and a root's name
    // is built on that very digest, so weighing it again pays the toll twice —
    // which is exactly what asking early saves. It came back once already, and
    // silently: every other test in this file passes either way.
    let (g, _journal) = watched("encoder");
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    let once = || {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, Value::number(7.0))
            .unwrap()
    };

    once();
    assert_eq!(notebook.weighings(), 1, "a miss weighs it once");
    once();
    assert_eq!(notebook.weighings(), 2, "and a hit does not weigh it twice");
}

#[test]
fn what_is_kept_is_not_computed_again() {
    let (g, journal) = watched("encoder");
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    let first = Executor::new(&g)
        .keeping(&notebook)
        .run(&plan, Value::number(7.0))
        .unwrap();
    let second = Executor::new(&g)
        .keeping(&notebook)
        .run(&plan, Value::number(7.0))
        .unwrap();

    assert_eq!(number(&first), 7.0);
    assert_eq!(number(&second), 7.0);
    assert_eq!(
        notebook.under(&notebook.names()[0]),
        Some(Value::number(7.0)),
        "and what is kept under that name is what it produced"
    );
    assert_eq!(
        journal.order(),
        ["encoder"],
        "the second run had the answer already: the node must not have been asked"
    );
}

#[test]
fn a_different_input_is_a_different_name_and_the_node_runs() {
    // Why the root is the one place content is hashed: a cache that answers the
    // same for two inputs is not a cache.
    let (g, journal) = watched("encoder");
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    for input in [1.0, 2.0] {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, Value::number(input))
            .unwrap();
    }

    assert_eq!(journal.order(), ["encoder", "encoder"]);
    assert_eq!(notebook.names().len(), 2);
}

#[test]
fn what_is_above_names_what_is_below() {
    // The Merkle rule, seen from outside: the same node, the same code, and a
    // predecessor settled at another state — another name, and no hit.
    let name_of_head = |state: &str| {
        let mut g = (node("encoder", Add(1.0)).frozen().cached()
            >> node("head", Add(1.0)).frozen().cached())
        .checked()
        .unwrap();
        g.entry_mut(&NodeId::from("encoder")).unwrap().frozen = Some(Frozen {
            state: Some(state.to_string()),
        });
        let plan = compile(&g).unwrap();
        let notebook = Notebook::new();
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, Value::number(0.0))
            .unwrap();
        notebook.names().last().cloned().expect("head was kept")
    };

    assert_ne!(
        name_of_head("weights-of-monday"),
        name_of_head("weights-of-tuesday")
    );
}

#[test]
fn the_fingerprint_of_the_code_is_not_part_of_the_name() {
    // Deliberate: the fingerprint is beside the value and not in the key, so a
    // cosmetic refactor does not invalidate half the store in silence.
    let (g, journal) = watched("encoder");
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    let mut written_yesterday = g.clone();
    written_yesterday
        .entry_mut(&NodeId::from("encoder"))
        .unwrap()
        .fingerprint = Some("v1".into());
    let mut written_today = g.clone();
    written_today
        .entry_mut(&NodeId::from("encoder"))
        .unwrap()
        .fingerprint = Some("v2".into());

    Executor::new(&written_yesterday)
        .keeping(&notebook)
        .run(&plan, Value::number(7.0))
        .unwrap();
    Executor::new(&written_today)
        .keeping(&notebook)
        .run(&plan, Value::number(7.0))
        .unwrap();

    assert_eq!(notebook.names().len(), 1, "one name, not two");
    assert_eq!(
        journal.order(),
        ["encoder"],
        "and the second run used what was kept by the first"
    );
    assert_eq!(
        notebook.said_of(&notebook.names()[0]),
        [
            ("node".to_string(), "encoder".to_string()),
            ("fingerprint".to_string(), "v1".to_string()),
            ("input".to_string(), "Number(7)".to_string())
        ],
        "what is written beside it is what produced it, not what asked for it"
    );
}

#[test]
fn a_node_that_keeps_nothing_still_passes_its_name_on() {
    // `.cached()` is opt-in; not declaring it must not break the chain, or
    // declaring it node by node would declare it for the whole graph.
    let journal = Journal::new();
    let g = (node("encoder", Witness("encoder", journal.clone())).frozen()
        >> node("head", Witness("head", journal.clone()))
            .frozen()
            .cached())
    .checked()
    .unwrap();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    for _ in 0..2 {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, Value::number(7.0))
            .unwrap();
    }

    assert_eq!(
        notebook.names().len(),
        1,
        "only what asked to be kept is kept"
    );
    assert_eq!(
        notebook.said_of(&notebook.names()[0])[0].1,
        "head",
        "and it is the one that asked"
    );
    assert_eq!(
        journal.order(),
        ["encoder", "head"],
        "the head was named out of a name nobody kept — and the second time round \
         nothing needed the encoder, because the head's answer was already there"
    );
}

#[test]
fn what_cannot_be_named_is_not_kept_and_is_not_an_error() {
    // An `Opaque` root: there is nothing to hash, so nothing below it has a
    // name. The run goes on exactly as it did before any of this existed.
    let journal = Journal::new();
    let g = node("encoder", Witness("encoder", journal.clone()))
        .frozen()
        .cached()
        .checked()
        .unwrap();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    for _ in 0..2 {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, Value::opaque(7u32))
            .unwrap();
    }

    assert!(notebook.names().is_empty());
    assert_eq!(journal.order(), ["encoder", "encoder"]);
}

#[test]
fn nothing_is_named_without_somebody_to_hash_it() {
    // The whole thing is behind `keeping`: a graph that declares a cache and an
    // executor that was given no keeper runs as it always did.
    let (g, journal) = watched("encoder");
    let plan = compile(&g).unwrap();

    for _ in 0..2 {
        Executor::new(&g).run(&plan, Value::number(7.0)).unwrap();
    }
    assert_eq!(journal.order(), ["encoder", "encoder"]);
}

#[test]
fn the_names_a_slice_brings_are_not_the_names_it_gives() {
    // What a worker answers with. The same retention as `produced`: what came in
    // does not come back, or every hop would grow the answer.
    let g = (node("encoder", Add(1.0)).frozen().cached()
        >> node("head", Add(1.0)).frozen().cached())
    .checked()
    .unwrap();
    let notebook = Notebook::new();

    // As if `encoder` had run at home and only `head` were sent away.
    let brought = Key::new("what-the-encoder-was-called");
    let outcome = Executor::new(&g)
        .keeping(&notebook)
        .resume(
            &Plan::Execute {
                node: "head".into(),
                from: vec!["encoder".into()],
            },
            Value::Null,
            vec![(NodeId::from("encoder"), Value::number(1.0))],
            vec![(NodeId::from("encoder"), Keys::One(brought.clone()))],
        )
        .unwrap();

    assert_eq!(
        outcome
            .keys
            .iter()
            .map(|(id, _)| id.as_str())
            .collect::<Vec<_>>(),
        ["head"],
        "what it was given back is what it named itself"
    );
    assert_eq!(outcome.keys[0].1, Keys::One(notebook.names()[0].clone()));
    assert_ne!(outcome.keys[0].1, Keys::One(brought.clone()));
}

#[test]
fn the_names_and_what_is_remembered_cross_to_the_other_side() {
    // A slice that leaves has to name what it produces, so it needs the keys of
    // what it reads and the table that says what any of it is. Both travel in
    // the `Cargo`, like the placement: they are data.
    let g = (node("encoder", Add(1.0)).frozen().cached()
        >> node("head", Add(1.0)).frozen().cached().at("worker1"))
    .checked()
    .unwrap();
    let plan = distribute(&compile(&g).unwrap(), &g);
    let notebook = Notebook::new();
    let mirror = Mirror::new();

    Executor::new(&g)
        .keeping(&notebook)
        .reaching("worker1", &mirror)
        .run(&plan, Value::number(0.0))
        .unwrap();

    let trips = mirror.trips();
    assert_eq!(
        trips[0]
            .keys
            .iter()
            .map(|(id, _)| id.as_str())
            .collect::<Vec<_>>(),
        ["encoder"],
        "the names of what it reads, and only those"
    );
    assert_eq!(trips[0].keys[0].1, Keys::One(notebook.names()[0].clone()));
    assert!(
        trips[0]
            .slice
            .entry(&"head".into())
            .unwrap()
            .cached
            .is_some()
    );
}

#[test]
fn what_is_remembered_travels_with_nobody_here_to_keep_anything() {
    // Not one call, for exactly this: a coordinator that keeps nothing still
    // has to say what the nodes are.
    let g = node("head", Add(1.0))
        .frozen()
        .cached()
        .at("worker1")
        .checked()
        .unwrap();
    let plan = distribute(&compile(&g).unwrap(), &g);
    let mirror = Mirror::new();

    Executor::new(&g)
        .reaching("worker1", &mirror)
        .run(&plan, Value::number(0.0))
        .unwrap();

    let trips = mirror.trips();
    let head = trips[0].slice.entry(&"head".into()).unwrap();
    assert!(head.cached.is_some());
    assert!(head.frozen.is_some());
    assert_eq!(head.identity.as_deref(), Some("Add"));
}

/// A one-node graph whose node maps, cached, with a journal of what it was made
/// to look at.
fn mapping() -> (Graph<Checked>, Arc<Journal>) {
    let journal = Journal::new();
    let graph = node("embed", EachOne(journal.clone()))
        .frozen()
        .cached()
        .mapped()
        .checked()
        .unwrap();
    (graph, journal)
}

fn documents(many: &[f64]) -> Value {
    Value::list(many.iter().copied().map(Value::number).collect::<Vec<_>>())
}

fn tens(many: &[f64]) -> Vec<f64> {
    many.iter().map(|x| x * 10.0).collect()
}

fn each(out: &Value) -> Vec<f64> {
    let Value::List(items) = out else {
        panic!("expected a list, found {}", out.type_name())
    };
    items.iter().map(number).collect()
}

#[test]
fn a_node_that_maps_answers_one_for_each_item() {
    let (g, _) = mapping();
    let plan = compile(&g).unwrap();

    let out = Executor::new(&g)
        .keeping(&Notebook::new())
        .run(&plan, documents(&[1.0, 2.0, 3.0]))
        .unwrap();

    assert_eq!(each(&out), tens(&[1.0, 2.0, 3.0]));
}

#[test]
fn and_it_maps_with_nobody_keeping_anything_at_all() {
    // `.mapped()` is a contract before it is an optimization: hand it a list,
    // get a list as long. That stays true with no keeper in sight.
    let (g, _) = mapping();
    let plan = compile(&g).unwrap();

    let out = Executor::new(&g).run(&plan, documents(&[4.0])).unwrap();

    assert_eq!(each(&out), tens(&[4.0]));
}

#[test]
fn the_second_run_looks_at_nothing() {
    let (g, journal) = mapping();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let run = || {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, documents(&[1.0, 2.0, 3.0]))
            .unwrap()
    };

    run();
    let second = run();

    assert_eq!(each(&second), tens(&[1.0, 2.0, 3.0]));
    assert_eq!(
        journal.order().len(),
        3,
        "it looked at something the second time round"
    );
}

#[test]
fn a_new_item_among_old_ones_is_the_only_one_looked_at() {
    // The whole reason this exists: with one name per node a new document makes
    // all of them miss; with one per item the old ones are read back — and the
    // answer keeps the input's order, not the order things were computed.
    let (g, journal) = mapping();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let run = |input: Value| {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, input)
            .unwrap()
    };

    run(documents(&[1.0, 2.0, 3.0]));
    let again = run(documents(&[9.0, 1.0, 2.0, 3.0]));

    assert_eq!(each(&again), tens(&[9.0, 1.0, 2.0, 3.0]));
    assert_eq!(
        journal.order(),
        ["Number(1)", "Number(2)", "Number(3)", "Number(9)"],
        "the three it already had were looked at again"
    );
}

#[test]
fn an_item_is_named_after_itself_and_not_after_where_it_sits() {
    // The same document in another list is the same item. If a name were built
    // out of a position, this would miss on all four.
    let (g, journal) = mapping();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let run = |input: Value| {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, input)
            .unwrap()
    };

    run(documents(&[1.0, 2.0, 3.0, 4.0]));
    let shuffled = run(documents(&[4.0, 3.0, 2.0, 1.0]));

    assert_eq!(each(&shuffled), tens(&[4.0, 3.0, 2.0, 1.0]));
    assert_eq!(journal.order().len(), 4, "the same four, in another order");
}

#[test]
fn what_is_not_a_list_is_refused_with_the_node_and_what_arrived() {
    let (g, _) = mapping();
    let plan = compile(&g).unwrap();

    let said = Executor::new(&g)
        .keeping(&Notebook::new())
        .run(&plan, Value::number(1.0))
        .unwrap_err()
        .to_string();

    assert!(said.contains("embed"), "{said}");
    assert!(said.contains("number"), "{said}");
}

#[test]
fn and_so_is_an_answer_with_the_wrong_number_of_items() {
    let g = node("miscounts", Miscounts).mapped().checked().unwrap();
    let plan = compile(&g).unwrap();

    let said = Executor::new(&g)
        .run(&plan, documents(&[1.0, 2.0, 3.0]))
        .unwrap_err()
        .to_string();

    assert!(said.contains("3 items"), "{said}");
    assert!(said.contains("1"), "{said}");
}

#[test]
fn what_reads_a_mapped_node_is_named_after_the_whole_list() {
    // A node downstream is not mapped: it reads the list, all of it, so its name
    // has to depend on all of it. Change one item and it has to miss.
    let journal = Journal::new();
    let g = (node("embed", EachOne(journal.clone()))
        .frozen()
        .cached()
        .mapped()
        >> node("head", Witness("head", journal.clone()))
            .frozen()
            .cached())
    .checked()
    .unwrap();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let run = |input: Value| {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, input)
            .unwrap()
    };

    run(documents(&[1.0, 2.0]));
    let heads = journal.order().iter().filter(|who| *who == "head").count();
    run(documents(&[1.0, 2.0]));
    let same = journal.order().iter().filter(|who| *who == "head").count();
    run(documents(&[1.0, 3.0]));
    let changed = journal.order().iter().filter(|who| *who == "head").count();

    assert_eq!(heads, 1);
    assert_eq!(same, 1, "the same list: the head had its answer already");
    assert_eq!(changed, 2, "one item changed and the head has to run again");
}

/// An encoder under a head, both settled and only the head kept.
fn under_a_kept_head() -> (Arc<Journal>, Graph<Checked>) {
    let journal = Journal::new();
    let g = (node("encoder", Witness("encoder", journal.clone())).frozen()
        >> node("head", Witness("head", journal.clone()))
            .frozen()
            .cached())
    .checked()
    .unwrap();
    (journal, g)
}

#[test]
fn what_only_fed_an_answer_that_was_kept_is_not_run() {
    // The expensive half is usually the top: a settled encoder, a dataset. This
    // is what stops it running to have its result dropped a microsecond later.
    let (journal, g) = under_a_kept_head();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    for _ in 0..2 {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, Value::number(7.0))
            .unwrap();
    }

    assert_eq!(journal.order(), ["encoder", "head"]);
}

#[test]
fn and_the_answer_is_still_the_answer() {
    let (_, g) = under_a_kept_head();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let asked = || {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, Value::number(7.0))
            .unwrap()
    };

    assert_eq!(asked(), asked(), "the second run said something else");
}

#[test]
fn and_it_says_so_rather_than_leaving_a_hole_in_the_record() {
    // A node simply absent cannot be told from one never in the graph.
    let (_, g) = under_a_kept_head();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let told = Told::new();
    for _ in 0..2 {
        Executor::new(&g)
            .keeping(&notebook)
            .watching(&told)
            .run(&plan, Value::number(7.0))
            .unwrap();
    }

    assert!(told.kinds().contains(&"spared".to_string()));
    assert!(
        told.all().iter().any(|fact| matches!(
            fact,
            somatize_core::Fact::Spared { node } if node.as_str() == "encoder"
        )),
        "it has to say which one",
    );
}

#[test]
fn but_what_somebody_else_still_reads_is_run() {
    // The rule is about **every** reader: skipping because one of them already
    // has its answer would be wrong output, not a slow run.
    let journal = Journal::new();
    let mut g = Graph::new();
    for id in ["encoder", "head", "other"] {
        g.add(id, Arc::new(Witness(id, journal.clone())), "Witness")
            .unwrap();
        g.entry_mut(&NodeId::from(id)).unwrap().frozen = Some(Frozen {
            state: Some("settled".into()),
        });
    }
    g.add_edge("encoder", "head").unwrap();
    g.add_edge("encoder", "other").unwrap();
    g.entry_mut(&NodeId::from("head")).unwrap().cached = Some(Cached::default());

    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    for _ in 0..2 {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, Value::number(7.0))
            .unwrap();
    }

    assert_eq!(
        journal
            .order()
            .iter()
            .filter(|who| *who == "encoder")
            .count(),
        2,
        "`other` reads it and `other` was never kept",
    );
}

#[test]
fn a_node_that_maps_keeps_everything_above_it() {
    // The one place this gives up, and in the safe direction: a mapped node's
    // names are made out of its items, so they are unknowable until it has
    // them. It counts as a miss and what feeds it stays.
    let journal = Journal::new();
    let mut g = Graph::new();
    g.add(
        "encoder",
        Arc::new(Witness("encoder", journal.clone())),
        "Witness",
    )
    .unwrap();
    g.add("each", Arc::new(EachOne(journal.clone())), "EachOne")
        .unwrap();
    g.add_edge("encoder", "each").unwrap();
    for id in ["encoder", "each"] {
        g.entry_mut(&NodeId::from(id)).unwrap().frozen = Some(Frozen {
            state: Some("settled".into()),
        });
    }
    let each = g.entry_mut(&NodeId::from("each")).unwrap();
    each.mapped = true;
    each.cached = Some(Cached::default());

    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let items = Value::list(vec![Value::number(1.0), Value::number(2.0)]);
    for _ in 0..2 {
        Executor::new(&g)
            .keeping(&notebook)
            .run(&plan, items.clone())
            .unwrap();
    }

    assert_eq!(
        journal
            .order()
            .iter()
            .filter(|who| *who == "encoder")
            .count(),
        2,
        "a mapped node cannot be foreseen, so what feeds it has to run",
    );
}

#[test]
fn and_a_slice_nobody_needs_is_not_sent_at_all() {
    // The saving is the round trip and not the work: nothing reads what comes
    // back, so no message is written at all.
    let g = both_sides(&[("a", 1.0), ("b", 10.0)], &[("a", "b")]);
    let mut g = away(g, &["a"]);
    for id in ["a", "b"] {
        g.entry_mut(&NodeId::from(id)).unwrap().frozen = Some(Frozen {
            state: Some("settled".into()),
        });
    }
    g.entry_mut(&NodeId::from("b")).unwrap().cached = Some(Cached::default());
    let mirror = Mirror::new();
    let plan = distribute(&compile(&g).unwrap(), &g);
    let notebook = Notebook::new();

    for _ in 0..2 {
        Executor::new(&g)
            .reaching("there", &mirror)
            .keeping(&notebook)
            .run(&plan, Value::number(0.0))
            .unwrap();
    }

    assert_eq!(mirror.trips().len(), 1, "the second run went nowhere");
}

/// A chain of three, all named by `somatize`, the middle one kept.
fn a_chain_kept_in_the_middle(salt: Option<&str>) -> Graph<Checked> {
    let mut g = (node("a", Add(1.0)) >> node("b", Add(10.0)) >> node("c", Add(100.0)))
        .checked()
        .unwrap();
    g.entry_mut(&NodeId::from("b")).unwrap().cached = Some(Cached {
        salt: salt.map(str::to_string),
    });
    g
}

/// The one name of a node that maps nothing.
fn only_name(named: &std::collections::HashMap<NodeId, Keys>, id: &str) -> Key {
    match named.get(&NodeId::from(id)) {
        Some(Keys::One(key)) => key.clone(),
        other => panic!("`{id}` should have had one name, and had {other:?}"),
    }
}

#[test]
fn the_names_foreseen_are_the_names_things_are_kept_under() {
    // The whole contract in one assertion: what the cold pass says a node will
    // be called is what the run calls it. Drift here is a diff that lies.
    let g = a_chain_kept_in_the_middle(None);
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let executor = Executor::new(&g).keeping(&notebook);

    let (named, _) = executor.foreseen(&plan, &Value::number(0.0));
    executor.run(&plan, Value::number(0.0)).unwrap();

    assert_eq!(notebook.names(), vec![only_name(&named, "b")]);
}

#[test]
fn nothing_ran_to_find_out() {
    // The recipe is enough, which is what makes the question askable about a
    // graph nobody can execute here — no GPU, no dataset, no weights.
    let mut g = (node("a", Add(1.0)) >> node("b", Panics))
        .checked()
        .unwrap();
    g.entry_mut(&NodeId::from("b")).unwrap().cached = Some(Cached::default());
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    let (named, _) = Executor::new(&g)
        .keeping(&notebook)
        .foreseen(&plan, &Value::number(0.0));

    assert_eq!(named.len(), 2, "both were named and neither was asked");
}

#[test]
fn a_changed_recipe_renames_what_is_under_it_and_nothing_above() {
    // A salt is the smallest change to a recipe there is, and it has to reach
    // every name below and none above: that asymmetry is what tells an edit
    // that invalidated an encoder from one that only touched the head.
    let plain = a_chain_kept_in_the_middle(None);
    let salted = a_chain_kept_in_the_middle(Some("a100-fp16"));
    let plan = compile(&plain).unwrap();
    let notebook = Notebook::new();
    let names = |g: &Graph<Checked>| {
        Executor::new(g)
            .keeping(&notebook)
            .foreseen(&plan, &Value::number(0.0))
            .0
    };

    let (before, after) = (names(&plain), names(&salted));

    assert_eq!(
        only_name(&before, "a"),
        only_name(&after, "a"),
        "what is above the change keeps its name, and so its kept answer",
    );
    assert_ne!(only_name(&before, "b"), only_name(&after, "b"));
    assert_ne!(
        only_name(&before, "c"),
        only_name(&after, "c"),
        "a name is made of names, so the change reaches everything under it",
    );
}

#[test]
fn what_cannot_be_foreseen_is_missing_rather_than_wrong() {
    // A mapped node is named by items nobody has yet, so it and everything
    // under it are left out. Reading that as "unchanged" is the one answer that
    // costs somebody a week.
    let g = (node("a", Add(1.0)).mapped() >> node("b", Mean))
        .checked()
        .unwrap();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    let (named, _) = Executor::new(&g)
        .keeping(&notebook)
        .foreseen(&plan, &Value::list(vec![Value::number(1.0)]));

    assert!(!named.contains_key(&NodeId::from("a")));
    assert!(!named.contains_key(&NodeId::from("b")));
}

#[test]
fn without_a_keeper_nothing_is_named() {
    // The same silence a run gets: the core has no algorithm to hash with, so a
    // caller that forgot the store gets an empty answer and not a wrong one.
    let g = a_chain_kept_in_the_middle(None);
    let plan = compile(&g).unwrap();

    let (named, unneeded) = Executor::new(&g).foreseen(&plan, &Value::number(0.0));

    assert!(named.is_empty() && unneeded.is_empty());
}

#[test]
fn what_a_node_was_built_with_is_in_its_name() {
    // The other half of *what implements this node*: `Embed(512)` and
    // `Embed(64)` are one class and two answers, so without this the second is
    // handed the first one's with no error and no warning.
    let g = a_chain_kept_in_the_middle(None);
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let names = |g: &Graph<Checked>| {
        Executor::new(g)
            .keeping(&notebook)
            .foreseen(&plan, &Value::number(0.0))
            .0
    };
    let mut built = g.clone();
    built.entry_mut(&NodeId::from("b")).unwrap().declaration = Some("Embed(dim=64)".into());

    let (plain, other) = (names(&g), names(&built));

    assert_eq!(only_name(&plain, "a"), only_name(&other, "a"));
    assert_ne!(only_name(&plain, "b"), only_name(&other, "b"));
    assert_ne!(
        only_name(&plain, "c"),
        only_name(&other, "c"),
        "a name is made of names, so it reaches everything under it",
    );
}

#[test]
fn and_nobody_saying_what_built_it_is_not_a_reason_to_refuse_a_name() {
    // A graph built by hand, or one holding something unwritable twice the same
    // way. Refusing is `cacheable`'s side of it; here there is still a name.
    let g = a_chain_kept_in_the_middle(None);
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    let (named, _) = Executor::new(&g)
        .keeping(&notebook)
        .foreseen(&plan, &Value::number(0.0));

    assert_eq!(named.len(), 3);
}

#[test]
fn what_the_graph_was_fed_is_written_beside_what_it_produced() {
    // A store outlives every process that wrote to it and a key does not run
    // backwards, so *which input produced this blob* has no answer left. Only a
    // keeper can hash a value, so the caller could not supply it either.
    let (g, _journal) = watched("encoder");
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    Executor::new(&g)
        .keeping(&notebook)
        .run(&plan, Value::number(7.0))
        .unwrap();

    let said = notebook.said_of(&notebook.names()[0]);
    assert!(
        said.contains(&("input".to_string(), "Number(7)".to_string())),
        "{said:?}",
    );
}

#[test]
fn a_stamp_is_written_beside_everything_the_run_keeps() {
    // The core must not learn what an environment or a commit is: they are
    // facts about the world outside a graph, so they arrive as text the caller
    // chose and pass through untouched.
    let (g, _journal) = watched("encoder");
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    Executor::new(&g)
        .keeping(&notebook)
        .stamping([
            ("env".to_string(), "9f2c1a".to_string()),
            ("run".to_string(), "an-investigation/3847d0c1".to_string()),
        ])
        .run(&plan, Value::number(7.0))
        .unwrap();

    let said = notebook.said_of(&notebook.names()[0]);
    assert!(
        said.contains(&("env".to_string(), "9f2c1a".to_string())),
        "{said:?}"
    );
    assert!(
        said.contains(&("run".to_string(), "an-investigation/3847d0c1".to_string())),
        "{said:?}",
    );
}

#[test]
fn a_stamp_cannot_overwrite_what_the_engine_knows() {
    // Dropped and not merely put last: whether the first or the last of two
    // pairs wins is the reader's convention, and turning a list of pairs into a
    // map takes the last. So the pair is never written.
    let (g, _journal) = watched("encoder");
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    Executor::new(&g)
        .keeping(&notebook)
        .stamping([("node".to_string(), "other".to_string())])
        .run(&plan, Value::number(7.0))
        .unwrap();

    let said = notebook.said_of(&notebook.names()[0]);
    let named: Vec<&String> = said
        .iter()
        .filter(|(what, _)| what == "node")
        .map(|(_, told)| told)
        .collect();

    assert_eq!(
        named,
        ["encoder"],
        "once, and the engine's answer: {said:?}"
    );
}

#[test]
fn a_slice_does_not_claim_to_know_what_the_graph_was_fed() {
    // What arrives at a worker is a slice's input and not a graph's, so
    // stamping it would be a confident lie about the one field nothing can
    // check afterwards.
    let (g, _journal) = watched("encoder");
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();

    Executor::new(&g)
        .keeping(&notebook)
        .resume(&plan, Value::number(7.0), Vec::new(), Vec::new())
        .unwrap();

    let said = notebook.said_of(&notebook.names()[0]);
    assert!(
        !said.iter().any(|(what, _)| what == "input"),
        "a slice says nothing about the graph's input: {said:?}",
    );
}
