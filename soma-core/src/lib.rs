//! The soma core: what a graph is, the contracts for what gets executed, the
//! shape of an execution, and the engine that walks it.
//!
//! [`Graph`] says what exists and everything about each node, [`Plan`] says when,
//! and [`Executor`] walks it. No `#[pyclass]` here: a core type carrying one
//! could no longer be used without an interpreter loaded.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod build;
mod engine;
mod graph;
mod memory;
mod placement;
mod plan;
mod transport;

pub use build::{IntoGraph, node};

/// What it takes to declare a graph.
///
/// ```ignore
/// use somatize_core::prelude::*;
/// ```
pub mod prelude {
    pub use crate::somatize;
    pub use crate::{Ctx, Device, Graph, Host, IntoGraph, Node, NodeError, NodeId, Value, node};
}
pub use engine::{Executor, FINGERPRINT, Fact, INPUT, NODE, OURS, RunError};
pub use graph::{
    CacheError, Cached, Checked, Ctx, Declare, Draft, Edge, Frozen, Graph, GraphError, Node,
    NodeEntry, NodeError, NodeId, Value, wrote,
};
pub use memory::{Keeper, KeeperError, Kept, Key, Keys, Recipe};
pub use placement::{Device, DeviceError, Host};
pub use plan::{CompileError, Destination, Plan, Step};
pub use transport::{
    Cargo, Codec, CodecError, Outcome, Packing, Transport, TransportError, Watcher,
    anything_written, as_written, packed_all, unpacked_all, written_down,
};
