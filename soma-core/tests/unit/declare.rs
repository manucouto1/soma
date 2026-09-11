//! What a node was built with, written into its declaration.

use somatize_core::{CacheError, Ctx, IntoGraph, Node, NodeError, NodeId, Value, somatize};
use std::collections::{HashMap, HashSet};

struct Embed {
    dim: usize,
    heads: usize,
}

struct Softmax;

/// A node that counts, which is the shape CU27 paid for: `calls` moves while
/// the graph runs and has no business in a key.
struct Counting {
    factor: f64,
    calls: std::sync::atomic::AtomicU32,
}

struct Tagged {
    tags: HashMap<String, u32>,
    seen: HashSet<String>,
}

/// Somatized without braces although its field is what tells one from another.
/// The hole, given a name so it can be asserted on.
struct Sloppy {
    dim: usize,
}

macro_rules! forwards {
    ($($t:ty),*) => { $(
        impl Node for $t {
            fn forward(&self, input: &Value, _: &Ctx<'_>) -> Result<Value, NodeError> {
                Ok(input.clone())
            }
        }
    )* };
}
forwards!(Embed, Softmax, Tagged);

impl Node for Counting {
    fn forward(&self, _input: &Value, _: &Ctx<'_>) -> Result<Value, NodeError> {
        let so_far = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(Value::number(self.factor * so_far as f64))
    }
}

impl Node for Sloppy {
    fn forward(&self, _input: &Value, _: &Ctx<'_>) -> Result<Value, NodeError> {
        Ok(Value::number(self.dim as f64))
    }
}

somatize!(
    Embed { dim, heads },
    Softmax {},
    Counting { factor },
    Tagged { tags, seen },
    Sloppy,
);

fn declaration_of(graph: &somatize_core::Graph<somatize_core::Checked>, id: &str) -> String {
    graph
        .entry(&NodeId::from(id))
        .expect("the node is there")
        .declaration
        .clone()
        .expect("it was declared")
}

#[test]
fn the_fields_it_was_given_are_written_down() {
    let graph = Embed { dim: 512, heads: 8 }.into_graph().checked().unwrap();
    assert_eq!(declaration_of(&graph, "embed"), "Embed(dim=512, heads=8)");
}

#[test]
fn two_of_a_class_built_differently_declare_differently() {
    // The whole reason this exists: without it they share a key and the second
    // is handed the first one's value, with no error and no warning.
    let graph = (Embed { dim: 512, heads: 8 } | Embed { dim: 64, heads: 2 })
        .checked()
        .unwrap();
    assert_ne!(
        declaration_of(&graph, "embed"),
        declaration_of(&graph, "embed_2")
    );
}

#[test]
fn empty_braces_say_there_is_nothing_to_declare() {
    // Which is not the same as saying nothing: `somatize!(Softmax)` leaves no
    // declaration at all, and this states that the class is the whole of it.
    let graph = Softmax.into_graph().checked().unwrap();
    assert_eq!(declaration_of(&graph, "softmax"), "Softmax()");
}

#[test]
fn what_moves_while_the_graph_runs_is_left_out() {
    let counting = Counting {
        factor: 0.5,
        calls: 7.into(),
    };
    let graph = counting.into_graph().checked().unwrap();
    let said = declaration_of(&graph, "counting");
    assert_eq!(said, "Counting(factor=0.5)");
    assert!(!said.contains('7'), "a counter cannot go in a key");
}

#[test]
fn an_unordered_container_is_written_sorted() {
    // Measured before it was designed: a `HashMap`'s `Debug` is its iteration
    // order, which is seeded per process — eight runs gave eight texts. A key
    // is computed on a client and again on a worker, so that is a cache that
    // never hits.
    let one = Tagged {
        tags: HashMap::from([("b".into(), 2), ("a".into(), 1)]),
        seen: HashSet::from(["z".into(), "y".into()]),
    };
    let other = Tagged {
        tags: HashMap::from([("a".into(), 1), ("b".into(), 2)]),
        seen: HashSet::from(["y".into(), "z".into()]),
    };
    let (one, other) = (
        one.into_graph().checked().unwrap(),
        other.into_graph().checked().unwrap(),
    );
    assert_eq!(
        declaration_of(&one, "tagged"),
        declaration_of(&other, "tagged")
    );
    assert_eq!(
        declaration_of(&one, "tagged"),
        "Tagged(tags={\"a\": 1, \"b\": 2}, seen={\"y\", \"z\"})"
    );
}

#[test]
fn a_node_somatized_without_braces_declares_nothing() {
    // The hole the macro cannot close: it is given a name and never sees the
    // fields behind it, so two `Sloppy` of different sizes are one key. What
    // catches it is `cacheable`, where a key is about to be built.
    let graph = Sloppy { dim: 512 }.into_graph().checked().unwrap();
    assert!(
        graph
            .entry(&NodeId::from("sloppy"))
            .expect("it is there")
            .declaration
            .is_none()
    );
}

#[test]
fn two_of_a_class_that_declares_nothing_are_indistinguishable() {
    // The consequence, stated rather than implied: this is the failure CU27
    // exists to prevent, and the macro alone cannot see it coming.
    let graph = (Sloppy { dim: 512 } | Sloppy { dim: 64 })
        .checked()
        .unwrap();
    let said: Vec<Option<&str>> = graph.entries().map(|e| e.declaration.as_deref()).collect();
    assert_eq!(said, [None, None], "nothing tells them apart");
}

#[test]
fn keeping_the_output_of_something_undeclared_is_refused() {
    // Which is where the hole the macro cannot see gets closed: `cacheable`
    // runs before the first node does, and it is the last place that can still
    // tell somebody, rather than handing them the wrong value in silence.
    let broken = (Sloppy { dim: 512 }.frozen().cached()).checked().unwrap();
    assert_eq!(
        broken.cacheable(),
        Err(CacheError::Undeclared {
            cached: NodeId::from("sloppy"),
            undeclared: NodeId::from("sloppy"),
        })
    );
}

#[test]
fn declaring_nothing_on_purpose_is_enough_to_be_kept() {
    // `Softmax {}` states that the class is the whole of it, which is a
    // different thing from never saying — and for a node with no parameters it
    // is the truth.
    let fine = Softmax.frozen().cached().checked().unwrap();
    assert_eq!(fine.cacheable(), Ok(()));
}
