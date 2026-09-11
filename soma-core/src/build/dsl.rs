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
//! A blanket `impl<N: Node> IntoGraph for N` would spare it, and cannot exist:
//! [`Node`] requires this trait, so the blanket would be its own premise. That
//! requirement is what makes a node nobody somatized fail where it is
//! **declared**, naming itself and the fix, instead of as a missing operator on
//! whichever side of a `>>` it happened to land.

use crate::{Device, Draft, Graph, Host, Node};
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
pub trait IntoGraph {
    /// This, as a graph of one node. `where Self: Sized` keeps it out of a
    /// vtable, which is what lets [`Node`](crate::Node) require this trait
    /// without `dyn Node` ceasing to exist.
    fn into_graph(self) -> Graph<Draft>
    where
        Self: Sized;

    /// Names this node, instead of letting its type name it.
    fn named(self, id: impl Into<crate::NodeId>) -> Graph
    where
        Self: Sized,
    {
        self.into_graph().named(id)
    }
    /// Runs it on this device.
    fn on(self, device: Device) -> Graph
    where
        Self: Sized,
    {
        self.into_graph().on(device)
    }
    /// Runs it in this process.
    fn at(self, host: impl Into<Host>) -> Graph
    where
        Self: Sized,
    {
        self.into_graph().at(host)
    }
    /// Its state does not change while the graph runs.
    fn frozen(self) -> Graph
    where
        Self: Sized,
    {
        self.into_graph().frozen()
    }
    /// Its output is worth keeping.
    fn cached(self) -> Graph
    where
        Self: Sized,
    {
        self.into_graph().cached()
    }
    /// It maps over the items of its input.
    fn mapped(self) -> Graph
    where
        Self: Sized,
    {
        self.into_graph().mapped()
    }
}

/// A graph goes into a bigger expression whatever state it is in, and comes out
/// a draft: fusing can collide two asked-for names, so what was checked has to
/// be checked again.
impl<S> IntoGraph for Graph<S> {
    fn into_graph(self) -> Graph<Draft> {
        self.drafted()
    }
}

impl<S, R: IntoGraph> Shr<R> for Graph<S> {
    type Output = Graph<Draft>;

    /// `a >> b`: everything leaving `a` enters everything starting `b`.
    fn shr(self, next: R) -> Graph<Draft> {
        self.into_graph().series(next.into_graph())
    }
}

impl<S, R: IntoGraph> BitOr<R> for Graph<S> {
    type Output = Graph<Draft>;

    /// `a | b`: two branches that do not touch.
    fn bitor(self, other: R) -> Graph<Draft> {
        self.into_graph().parallel(other.into_graph())
    }
}

/// One node, by hand, when you have an id to give it and no expression to write.
pub fn node<N: Node + 'static>(id: impl Into<crate::NodeId>, implementation: N) -> Graph {
    // Through `into_graph` and not `Graph::of`: giving a node a name of your own
    // must not cost it what it was built with.
    implementation.into_graph().named(id)
}

/// Lets these types stand in a graph expression. Write it once beside their
/// `impl Node`: it emits, in your crate where your types are local, the three
/// impls the orphan rule will not let the core write generically.
#[macro_export]
macro_rules! somatize {
    () => {};

    // With its fields: they go into the key, because `Embed(512)` and
    // `Embed(64)` are one class and two answers. Naming them is the point —
    // reading them all would put a node's counter in a key, which is the bug
    // CU27 paid for. What cannot be written down steadily has no `Declare` and
    // does not compile.
    ($t:ident { $($f:ident),* $(,)? } $($rest:tt)*) => {
        impl $crate::IntoGraph for $t {
            fn into_graph(self) -> $crate::Graph {
                // Annotated: with no fields at all the list is empty, and an
                // empty one has nothing to infer from.
                let declared: ::std::vec::Vec<::std::string::String> =
                    ::std::vec![$($crate::wrote(stringify!($f), &self.$f)),*];
                $crate::Graph::declaring(
                    self,
                    format!("{}({})", stringify!($t), declared.join(", ")),
                )
            }
        }
        $crate::somatize!(@ops $t);
        $crate::somatize!(@more $($rest)*);
    };

    // A tuple struct says its fields by position: `Add(0)` is `self.0`.
    ($t:ident ( $($f:tt),* $(,)? ) $($rest:tt)*) => {
        impl $crate::IntoGraph for $t {
            fn into_graph(self) -> $crate::Graph {
                // Positional, so the position is the name already.
                let declared: ::std::vec::Vec<::std::string::String> =
                    ::std::vec![$($crate::Declare::declared(&self.$f)),*];
                $crate::Graph::declaring(
                    self,
                    format!("{}({})", stringify!($t), declared.join(", ")),
                )
            }
        }
        $crate::somatize!(@ops $t);
        $crate::somatize!(@more $($rest)*);
    };

    // Without: nothing goes into the key beyond the class. Right for a node
    // with no parameters, and `Softmax {}` says so on purpose where this only
    // fails to say it.
    ($t:ident $($rest:tt)*) => {
        impl $crate::IntoGraph for $t {
            fn into_graph(self) -> $crate::Graph { $crate::Graph::of(self) }
        }
        $crate::somatize!(@ops $t);
        $crate::somatize!(@more $($rest)*);
    };

    (@more) => {};
    (@more , $($rest:tt)*) => { $crate::somatize!($($rest)*); };

    (@ops $t:ident) => {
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
    };
}
