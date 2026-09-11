//! What is remembered about each node, and what may honestly be kept.
//!
//! This used to test a `Memory`: six maps from id to fact, beside the graph.
//! They are six fields of the node now, so the questions are asked of the
//! graph — and `cacheable` is its own, since there is no second thing to hand it.

use crate::doubles::Add;
use somatize_core::{CacheError, Cached, Checked, Frozen, Graph, NodeEntry, NodeId, node};

/// `a >> b >> c`, which is the shape the prefix rule is about.
fn chain() -> Graph<Checked> {
    (node("a", Add(1.0)) >> node("b", Add(1.0)) >> node("c", Add(1.0)))
        .checked()
        .unwrap()
}

fn said<'g>(graph: &'g Graph<Checked>, id: &str) -> &'g NodeEntry {
    graph
        .entry(&NodeId::from(id))
        .expect("a node of this graph")
}

fn write(graph: &mut Graph<Checked>, id: &str, what: impl FnOnce(&mut NodeEntry)) {
    what(
        graph
            .entry_mut(&NodeId::from(id))
            .expect("a node of this graph"),
    );
}

/// Everything in this graph named, and everything frozen but the ones said to
/// be still training. With none, it is the state a legitimate cache starts from.
fn settled_but(graph: &Graph<Checked>, moving: &[&str]) -> Graph<Checked> {
    let mut settled = graph.clone();
    let ids: Vec<NodeId> = graph.nodes().cloned().collect();
    for id in ids {
        let still_training = moving.contains(&id.as_str());
        let entry = settled.entry_mut(&id).expect("just listed");
        entry.identity = Some("Add".into());
        entry.frozen = (!still_training).then(Frozen::default);
    }
    settled
}

fn settled(graph: &Graph<Checked>) -> Graph<Checked> {
    settled_but(graph, &[])
}

/// A chain with nothing said about any node.
fn blank() -> Graph<Checked> {
    let mut graph = chain();
    let ids: Vec<NodeId> = graph.nodes().cloned().collect();
    for id in ids {
        let entry = graph.entry_mut(&id).expect("just listed");
        entry.identity = None;
        entry.frozen = None;
        entry.cached = None;
    }
    graph
}

#[test]
fn nothing_is_remembered_until_it_is_said() {
    let graph = blank();
    let a = said(&graph, "a");

    assert!(a.frozen.is_none());
    assert!(a.cached.is_none());
    assert_eq!(a.identity, None);
    assert_eq!(a.state(), None);
    assert_eq!(a.salt(), None);
    assert_eq!(a.fingerprint, None);
}

#[test]
fn what_implements_a_node_is_what_names_it() {
    let mut graph = blank();
    write(&mut graph, "a", |e| {
        assert_eq!(e.identity.replace("Encoder".into()), None);
    });
    assert_eq!(said(&graph, "a").identity.as_deref(), Some("Encoder"));
    // Saying it again says what it was called before, so a rename is visible.
    write(&mut graph, "a", |e| {
        assert_eq!(
            e.identity.replace("Embedder".into()),
            Some("Encoder".to_string())
        );
    });
}

#[test]
fn frozen_without_a_state_is_still_frozen() {
    // A tokenizer has nothing to settle and is no less settled for it. What
    // makes the two sayable apart is that `frozen` is an `Option` of a thing
    // that itself holds an `Option`.
    let mut graph = blank();
    write(&mut graph, "a", |e| e.frozen = Some(Frozen::default()));

    assert!(said(&graph, "a").frozen.is_some());
    assert_eq!(said(&graph, "a").state(), None);
}

#[test]
fn freezing_twice_is_how_the_digest_arrives() {
    // `.frozen()` declares it with no digest; whoever knows how to hash the
    // weights says it again with one. Both are the same statement.
    let mut graph = blank();
    write(&mut graph, "a", |e| e.frozen = Some(Frozen::default()));
    write(&mut graph, "a", |e| {
        e.frozen = Some(Frozen {
            state: Some("sha256:w".to_string()),
        })
    });

    assert!(said(&graph, "a").frozen.is_some());
    assert_eq!(said(&graph, "a").state(), Some("sha256:w"));
}

#[test]
fn caching_carries_the_salt_it_was_asked_with() {
    let mut graph = blank();
    write(&mut graph, "a", |e| e.cached = Some(Cached::default()));
    write(&mut graph, "b", |e| {
        e.cached = Some(Cached {
            salt: Some("a100-fp16".to_string()),
        })
    });

    assert!(said(&graph, "a").cached.is_some());
    assert_eq!(said(&graph, "a").salt(), None);
    assert_eq!(said(&graph, "b").salt(), Some("a100-fp16"));
}

#[test]
fn the_fingerprint_is_remembered_and_nothing_else_depends_on_it() {
    // It is metadata: it is compared on a hit and it is not in the key, so a
    // graph without one is perfectly cacheable.
    let mut graph = settled(&chain());
    write(&mut graph, "c", |e| e.cached = Some(Cached::default()));
    assert_eq!(graph.cacheable(), Ok(()));

    write(&mut graph, "c", |e| e.fingerprint = Some("a1b2c3d4".into()));
    assert_eq!(said(&graph, "c").fingerprint.as_deref(), Some("a1b2c3d4"));
    assert_eq!(graph.cacheable(), Ok(()));
}

#[test]
fn everything_said_about_one_node_is_said_about_one_node() {
    // This used to count the keys of six maps, because a map could hold an id
    // the graph did not. It cannot any more — the facts *are* the node — so
    // what is left to check is that saying four things adds no node.
    let mut graph = blank();
    write(&mut graph, "a", |e| {
        e.frozen = Some(Frozen::default());
        e.cached = Some(Cached::default());
        e.identity = Some("Add".into());
        e.fingerprint = Some("a1b2c3d4".into());
    });

    assert_eq!(graph.len(), 3, "four things about one node is one node");
}

#[test]
fn a_graph_that_keeps_nothing_is_always_fine() {
    assert_eq!(blank().cacheable(), Ok(()));
}

#[test]
fn a_settled_prefix_may_be_kept() {
    let mut graph = settled(&chain());
    write(&mut graph, "c", |e| e.cached = Some(Cached::default()));

    assert_eq!(graph.cacheable(), Ok(()));
}

#[test]
fn a_node_that_still_changes_may_not_keep_its_own_output() {
    let mut graph = blank();
    write(&mut graph, "c", |e| {
        e.identity = Some("Add".into());
        e.cached = Some(Cached::default());
    });

    assert_eq!(
        graph.cacheable(),
        Err(CacheError::Unsettled {
            cached: "c".into(),
            moving: "c".into(),
        })
    );
}

#[test]
fn a_node_above_that_still_changes_stops_it_too() {
    // Why the rule is about **prefixes**: freezing the node and leaving what
    // feeds it training restores a leaf, and everything above stops learning.
    let chain = chain();
    let mut graph = settled(&chain);
    write(&mut graph, "c", |e| e.cached = Some(Cached::default()));
    assert_eq!(graph.cacheable(), Ok(()), "all of it settled");

    // The same, with the far end of the chain left training.
    let mut thawed = settled_but(&chain, &["a"]);
    write(&mut thawed, "c", |e| e.cached = Some(Cached::default()));

    assert_eq!(
        thawed.cacheable(),
        Err(CacheError::Unsettled {
            cached: "c".into(),
            moving: "a".into(),
        })
    );
}

#[test]
fn the_nearest_one_is_the_one_named() {
    // Two things wrong above it: what the message points at is the one closest
    // to the problem, not the furthest.
    let mut graph = settled_but(&chain(), &["a", "b"]);
    write(&mut graph, "c", |e| e.cached = Some(Cached::default()));

    assert_eq!(
        graph.cacheable(),
        Err(CacheError::Unsettled {
            cached: "c".into(),
            moving: "b".into(),
        })
    );
}

#[test]
fn something_unnamed_above_it_leaves_nothing_to_key_with() {
    let mut nameless = settled(&chain());
    write(&mut nameless, "a", |e| e.identity = None);
    write(&mut nameless, "c", |e| e.cached = Some(Cached::default()));

    assert_eq!(
        nameless.cacheable(),
        Err(CacheError::Nameless {
            cached: "c".into(),
            nameless: "a".into(),
        })
    );
}

#[test]
fn what_is_below_a_cached_node_is_none_of_its_business() {
    // `a >> b >> c` with `b` cached: that `c` still trains is exactly the case
    // this exists for — a frozen encoder with a head being trained on top.
    let mut graph = settled_but(&chain(), &["c"]);
    write(&mut graph, "b", |e| e.cached = Some(Cached::default()));

    assert_eq!(graph.cacheable(), Ok(()));
}

#[test]
fn the_errors_say_which_two_nodes_and_why() {
    let far = CacheError::Unsettled {
        cached: "c".into(),
        moving: "a".into(),
    };
    let itself = CacheError::Unsettled {
        cached: "c".into(),
        moving: "c".into(),
    };

    assert!(far.to_string().contains('a') && far.to_string().contains('c'));
    assert!(
        !itself.to_string().contains("which it reads"),
        "when it is itself, it should not talk about reading: {itself}"
    );
}
