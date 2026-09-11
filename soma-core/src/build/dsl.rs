//! Declaring a graph as an expression, instead of by calls.
//!
//! ```ignore
//! somatize!(Source, Left, Right, Join);
//!
//! let graph = (Source >> (Left.on(Device::Cuda(0)) | Right) >> Join).checked()?;
//! ```
//!
//! `>>` chains and `|` opens branches, the same syntax as the Python DSL, and a
//! node stands in an expression **as itself**: there is no id to invent and no
//! wrapper to open. What names it is its type, `snake_case`d, and two of a class
//! get `encode` and `encode_2` the way Python's `free_id` has always done it.
//! `.named()` is there for when the derived name is not what you meant.
//!
//! The macro is coherence's fault: `impl<L: Node, R: Node> Shr<R> for L` is
//! `E0210`, since `L` is not local, while `impl<R: IntoGraph> Shr<R> for Add`
//! is fine in the crate where `Add` lives. What cannot be written once
//! generically is emitted once per type, where the type is local.
//!
//! A blanket `impl<N: Node> IntoGraph for N` would spare it, and compiles
//! today — until [`Graph`] implements [`Node`], which is how subgraphs would
//! nest. The macro keeps that door open.

use crate::{Device, Graph, Host, Node};
use std::ops::{BitOr, Shr};

/// What can stand at either end of a `>>`. Every modifier is a provided method,
/// so a bare node gets `.on()` and the rest without the macro emitting an
/// inherent `impl` into somebody's type, where it could collide.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has not been somatized, so it cannot go in a graph expression",
    label = "this node is not part of the DSL",
    note = "write `somatize!({Self});` once, beside its `impl Node`",
    note = "a node from another crate has to be wrapped in a struct of your own first"
)]
pub trait IntoGraph: Sized {
    /// This, as a graph of one node.
    fn into_graph(self) -> Graph;

    /// Names this node, instead of letting its type name it.
    fn named(self, id: impl Into<crate::NodeId>) -> Graph {
        self.into_graph().named(id)
    }
    /// Runs it on this device.
    fn on(self, device: Device) -> Graph {
        self.into_graph().on(device)
    }
    /// Runs it in this process.
    fn at(self, host: impl Into<Host>) -> Graph {
        self.into_graph().at(host)
    }
    /// Its state does not change while the graph runs.
    fn frozen(self) -> Graph {
        self.into_graph().frozen()
    }
    /// Its output is worth keeping.
    fn cached(self) -> Graph {
        self.into_graph().cached()
    }
    /// It maps over the items of its input.
    fn mapped(self) -> Graph {
        self.into_graph().mapped()
    }
}

impl IntoGraph for Graph {
    fn into_graph(self) -> Graph {
        self
    }
}

impl<R: IntoGraph> Shr<R> for Graph {
    type Output = Graph;

    /// `a >> b`: everything leaving `a` enters everything starting `b`.
    fn shr(self, next: R) -> Graph {
        self.series(next.into_graph())
    }
}

impl<R: IntoGraph> BitOr<R> for Graph {
    type Output = Graph;

    /// `a | b`: two branches that do not touch.
    fn bitor(self, other: R) -> Graph {
        self.parallel(other.into_graph())
    }
}

/// One node, by hand, when you have an id to give it and no expression to write.
pub fn node<N: Node + 'static>(id: impl Into<crate::NodeId>, implementation: N) -> Graph {
    Graph::of(implementation).named(id)
}

/// Lets these types stand in a graph expression. Write it once beside their
/// `impl Node`: it emits, in your crate where your types are local, the three
/// impls the orphan rule will not let the core write generically.
#[macro_export]
macro_rules! somatize {
    ($($t:ty),* $(,)?) => { $(
        impl $crate::IntoGraph for $t {
            fn into_graph(self) -> $crate::Graph { $crate::Graph::of(self) }
        }

        impl<R: $crate::IntoGraph> ::std::ops::Shr<R> for $t {
            type Output = $crate::Graph;
            fn shr(self, next: R) -> $crate::Graph {
                $crate::IntoGraph::into_graph(self) >> next
            }
        }

        impl<R: $crate::IntoGraph> ::std::ops::BitOr<R> for $t {
            type Output = $crate::Graph;
            fn bitor(self, other: R) -> $crate::Graph {
                $crate::IntoGraph::into_graph(self) | other
            }
        }
    )* };
}
