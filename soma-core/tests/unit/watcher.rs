//! What the engine says while it works: the other answer a run gives. A value
//! arrives when it is over, a fact when it happens.

use crate::doubles::{Add, Cable, EachOne, Fail, Journal, Mirror, Notebook, Told, Witness};
use somatize_core::{
    Checked, Executor, Fact, Graph, Host, NodeId, Plan, Value, compile, distribute, node,
};
use std::sync::Arc;

/// A chain of `Add`s. One graph: the far side reads it from the slice it is handed.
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
fn a_run_nobody_watches_behaves_exactly_as_it_did() {
    let g = both_sides(&[("a", 1.0), ("b", 10.0)], &[("a", "b")]);
    let plan = compile(&g).unwrap();

    let out = Executor::new(&g).run(&plan, Value::number(0.0)).unwrap();

    assert_eq!(out, Value::number(11.0));
}

#[test]
fn every_node_that_ran_is_said_so_in_the_order_it_ran() {
    let g = both_sides(&[("a", 1.0), ("b", 10.0)], &[("a", "b")]);
    let plan = compile(&g).unwrap();
    let told = Told::new();

    Executor::new(&g)
        .watching(&told)
        .run(&plan, Value::number(0.0))
        .unwrap();

    assert_eq!(told.ran(), ["a", "b"]);
}

#[test]
fn a_run_ends_with_one_fact_that_says_it_is_over() {
    let g = both_sides(&[("a", 1.0)], &[]);
    let plan = compile(&g).unwrap();
    let told = Told::new();

    Executor::new(&g)
        .watching(&told)
        .run(&plan, Value::number(0.0))
        .unwrap();

    assert_eq!(told.kinds(), ["ran", "finished"]);
}

#[test]
fn a_node_that_failed_says_which_one_before_the_run_stops() {
    // A fact and not a line in `RunError`: by then the run is over.
    let mut g = Graph::new();
    g.add("a", Arc::new(Add(1.0)), "Add").unwrap();
    g.add("boom", Arc::new(Fail), "Fail").unwrap();
    g.add_edge("a", "boom").unwrap();
    let plan = compile(&g).unwrap();
    let told = Told::new();

    Executor::new(&g)
        .watching(&told)
        .run(&plan, Value::number(0.0))
        .unwrap_err();

    assert_eq!(told.kinds(), ["ran", "failed", "broke"]);
    let Fact::Failed { node, why } = &told.all()[1] else {
        panic!("expected the node's failure, found {:?}", told.all()[1]);
    };
    assert_eq!(node, &NodeId::from("boom"));
    assert!(
        why.contains("I broke"),
        "it carries what the node said: {why}"
    );
}

#[test]
fn a_run_that_could_not_finish_is_still_closed() {
    // A record ends whichever way the run did, or a writer never learns it is over.
    let g = both_sides(&[("a", 1.0)], &[]);
    let g = away(g, &["a"]);
    let plan = distribute(&compile(&g).unwrap(), &g);
    let told = Told::new();

    Executor::new(&g)
        .reaching("there", &Cable("no route to `there`"))
        .watching(&told)
        .run(&plan, Value::number(0.0))
        .unwrap_err();

    assert_eq!(told.kinds(), ["broke"]);
    assert!(told.all()[0].ends_a_run());
}

#[test]
fn an_empty_plan_still_says_it_finished() {
    let told = Told::new();

    Executor::new(&Graph::new())
        .watching(&told)
        .run(&Plan::Empty, Value::text("intact"))
        .unwrap();

    assert_eq!(told.kinds(), ["finished"]);
}

#[test]
fn a_hit_and_a_miss_are_two_different_facts() {
    let journal = Journal::new();
    let g = node("encoder", Witness("encoder", journal.clone()))
        .frozen()
        .cached()
        .checked()
        .unwrap();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let (first, again) = (Told::new(), Told::new());

    for told in [&first, &again] {
        Executor::new(&g)
            .keeping(&notebook)
            .watching(told)
            .run(&plan, Value::number(7.0))
            .unwrap();
    }

    assert_eq!(first.kinds(), ["ran", "kept", "finished"]);
    assert_eq!(
        again.kinds(),
        ["recalled", "finished"],
        "a hit does not run the node, so there is nothing to say it did"
    );
}

#[test]
fn a_node_that_maps_says_how_many_items_it_did_not_have_to_compute() {
    // One number could not say it: half a mapped node's items being new is normal.
    let journal = Journal::new();
    let g = node("embed", EachOne(journal.clone()))
        .frozen()
        .cached()
        .mapped()
        .checked()
        .unwrap();
    let plan = compile(&g).unwrap();
    let notebook = Notebook::new();
    let documents =
        |many: &[f64]| Value::list(many.iter().copied().map(Value::number).collect::<Vec<_>>());

    let told = Told::new();
    Executor::new(&g)
        .keeping(&notebook)
        .run(&plan, documents(&[1.0, 2.0]))
        .unwrap();
    Executor::new(&g)
        .keeping(&notebook)
        .watching(&told)
        .run(&plan, documents(&[1.0, 2.0, 3.0]))
        .unwrap();

    let Some(Fact::Items { node, of, recalled }) = told.all().into_iter().next() else {
        panic!("expected the items first, found {:?}", told.kinds());
    };
    assert_eq!(node, NodeId::from("embed"));
    assert_eq!(
        (of, recalled),
        (3, 2),
        "two were already there and one is new"
    );
}

#[test]
fn what_ran_over_there_arrives_here_saying_where_it_ran() {
    let g = both_sides(&[("a", 1.0), ("b", 10.0)], &[("a", "b")]);
    let g = away(g, &["b"]);
    let plan = distribute(&compile(&g).unwrap(), &g);
    let told = Told::new();

    Executor::new(&g)
        .reaching("there", &Mirror::new())
        .watching(&told)
        .run(&plan, Value::number(0.0))
        .unwrap();

    // `a` here, `b` over there, the round trip, and the end.
    assert_eq!(told.kinds(), ["ran", "ran", "left", "finished"]);
    let facts = told.all();
    let (kind, fields) = facts[1].flattened();
    let said: std::collections::HashMap<_, _> = fields.into_iter().collect();
    assert_eq!(kind, "ran");
    assert_eq!(said["node"], "b");
    assert_eq!(
        said["host"], "there",
        "the engine over there does not know its own name: this one does"
    );
}

#[test]
fn the_round_trip_is_its_own_fact_and_not_the_sum_of_what_happened_there() {
    // Whether sending it was worth it, and the wire is what no other fact holds.
    let g = both_sides(&[("a", 1.0)], &[]);
    let g = away(g, &["a"]);
    let plan = distribute(&compile(&g).unwrap(), &g);
    let told = Told::new();

    Executor::new(&g)
        .reaching("there", &Mirror::new())
        .watching(&told)
        .run(&plan, Value::number(0.0))
        .unwrap();

    let Some(Fact::Left { host, .. }) = told
        .all()
        .into_iter()
        .find(|fact| matches!(fact, Fact::Left { .. }))
    else {
        panic!("nothing said the slice left: {:?}", told.kinds());
    };
    assert_eq!(host, Host::new("there"));
}

#[test]
fn a_slice_that_went_away_says_nothing_about_finishing() {
    // A slice is not a run: `finished` here would close somebody's forward mid-way.
    let g = both_sides(&[("a", 1.0), ("b", 10.0)], &[("a", "b")]);
    let g = away(g, &["b"]);
    let plan = distribute(&compile(&g).unwrap(), &g);
    let told = Told::new();

    Executor::new(&g)
        .reaching("there", &Mirror::new())
        .watching(&told)
        .run(&plan, Value::number(0.0))
        .unwrap();

    assert_eq!(
        told.kinds().iter().filter(|k| **k == "finished").count(),
        1,
        "exactly one of these ends the record"
    );
}

#[test]
fn every_node_says_where_it_sat_on_the_run_s_own_timeline() {
    // From the run's start, not a wall clock, so it survives another machine.
    let g = both_sides(&[("a", 1.0), ("b", 10.0)], &[("a", "b")]);
    let plan = compile(&g).unwrap();
    let told = Told::new();

    Executor::new(&g)
        .watching(&told)
        .run(&plan, Value::number(0.0))
        .unwrap();

    let began: Vec<_> = told
        .all()
        .into_iter()
        .filter_map(|fact| match fact {
            Fact::Ran { began, .. } => Some(began),
            _ => None,
        })
        .collect();
    assert_eq!(began.len(), 2);
    assert!(began[0] <= began[1], "`a` ran before `b`: {began:?}");
}

#[test]
fn a_slice_counts_from_its_own_start_and_not_from_the_run_s() {
    // A slice's `when` is about the slice; a timeline adds the `Left` it arrived under.
    let g = both_sides(&[("a", 1.0), ("b", 10.0)], &[("a", "b")]);
    let g = away(g, &["b"]);
    let plan = distribute(&compile(&g).unwrap(), &g);
    let told = Told::new();

    Executor::new(&g)
        .reaching("there", &Mirror::new())
        .watching(&told)
        .run(&plan, Value::number(0.0))
        .unwrap();

    let elsewhere = told
        .all()
        .into_iter()
        .find_map(|fact| match fact {
            Fact::Elsewhere { saw, .. } => Some(*saw),
            _ => None,
        })
        .expect("something ran over there");
    let Fact::Ran { began, .. } = elsewhere else {
        panic!("expected a node running over there");
    };
    let Some(Fact::Left { began: left, .. }) = told
        .all()
        .into_iter()
        .find(|fact| matches!(fact, Fact::Left { .. }))
    else {
        panic!("nothing said the slice left");
    };
    assert!(
        began < left || began.as_micros() < 1_000,
        "the slice's own offset is small; it is not the run's clock: {began:?} vs {left:?}"
    );
}
