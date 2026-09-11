//! The soma core: the graph structure, the contracts for what gets
//! executed, the shape of an execution, and the engine that walks it.
//!
//! No `#[pyclass]` here. The moment a core type carries one, it can no longer
//! be used without a Python interpreter loaded, and that does not come undone.
//!
//! The pieces and their roles, which are easy to confuse:
//!
//! | piece | role |
//! |---|---|
//! | [`Graph`] | **the** structure: which nodes exist, how they connect, and everything said about each |
//! | [`NodeEntry`] | one node, whole: where it runs, what is remembered of it, and what implements it |
//! | [`Device`] | the place inside a machine: `cpu`, `cuda:0`, `meta` |
//! | [`Host`] | the place that **is** another machine or process, by name |
//! | [`Node`] | the **contract** for what a node executes |
//! | [`Transport`] | who **carries** a slice of plan to another host |
//! | [`Keeper`] | who **hashes** a recipe and **keeps** what it names |
//! | [`Watcher`] | who is **told** what happened, as it happens |
//! | [`Fact`] | one thing that happened, in the engine's vocabulary |
//! | [`Plan`] | the **decided shape** of an execution |
//! | [`Step`], [`Destination`] | the two ways of walking one: what it does, and where |
//! | [`compile`] | from the structure to the shape |
//! | [`distribute`] | and from the placement, which slices travel together |
//! | [`Executor`] | the **engine** |
//! | [`IntoGraph`] | declaring a graph as an expression: `a >> (b \| c) >> d` |
//!
//! One file per type, with its inherent `impl`s and the errors its operations
//! produce. See `CLAUDE.md`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod build;
mod graph;
mod memory;
mod placement;
mod plan;
mod transport;

pub use build::{IntoGraph, node};

/// What it takes to declare a graph: the trait to implement, the trait the DSL
/// hangs its methods off, and the macro that lets your types stand in `>>`.
///
/// ```ignore
/// use somatize_core::prelude::*;
/// ```
pub mod prelude {
    pub use crate::somatize;
    pub use crate::{Ctx, Device, Graph, Host, IntoGraph, Node, NodeError, NodeId, Value, node};
}
pub use graph::{
    CacheError, Cached, Checked, Ctx, Declare, Draft, Edge, Frozen, Graph, GraphError, Node,
    NodeEntry, NodeError, NodeId, wrote,
};
pub use memory::{Keeper, KeeperError, Kept, Key, Keys, Value};
pub use placement::{Device, DeviceError, Host};
pub use plan::{
    CompileError, Destination, Executor, FINGERPRINT, Fact, INPUT, NODE, OURS, Plan, RunError,
    Step, compile, distribute,
};
pub use transport::{
    Cargo, Codec, CodecError, Outcome, Packing, Transport, TransportError, Watcher,
    anything_written, as_written, packed_all, unpacked_all, written_down,
};
