//! Declaring a graph as an expression, instead of by calls.
//!
//! ```ignore
//! somatize!(Source, Left, Right, Join);
//!
//! let graph = (Source >> (Left.on(Device::Cuda(0)) | Right) >> Join).checked()?;
//! ```
//!
//! The macro is coherence's fault: `Shr` cannot be implemented for every `Node`
//! from here (`E0210`), only for each type where that type lives.

use crate::{Device, Draft, Graph, Host, Node};
use std::ops::{BitOr, Shr};

/// What can stand at either end of a `>>`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has not been somatized, so it cannot go in a graph expression",
    label = "this node is not part of the DSL",
    note = "write `somatize!({Self});` once, beside its `impl Node`",
    note = "a node from another crate has to be wrapped in a struct of your own first"
)]
pub trait IntoGraph {
    /// This, as a graph of one node. `Sized` keeps it out of a vtable.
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

/// Any state in, a draft out: fusing can collide two asked-for names.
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
    // Not `Graph::of`: naming a node must not cost it its declaration.
    implementation.into_graph().named(id)
}

/// Lets these types stand in a graph expression. Write it beside their `impl Node`.
#[macro_export]
macro_rules! somatize {
    () => {};

    // Named and not read: reading every field is what put a counter in a key.
    ($t:ident { $($f:ident),* $(,)? } $($rest:tt)*) => {
        impl $crate::IntoGraph for $t {
            fn into_graph(self) -> $crate::Graph {
                // Annotated: with no fields the list is empty and infers nothing.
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

    // By position: `Add(0)` is `self.0`.
    ($t:ident ( $($f:tt),* $(,)? ) $($rest:tt)*) => {
        impl $crate::IntoGraph for $t {
            fn into_graph(self) -> $crate::Graph {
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

    // Nothing in the key beyond the class, which `Softmax {}` states instead.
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
