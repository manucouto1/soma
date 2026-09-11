//! Who carries a slice of plan elsewhere and brings back what it produced.
//!
//! The core does not know what a wire is: a host is a name and a `Transport` is
//! whoever reaches it. Declared by one person, injected by another — which is
//! why a host is a name and not an address.

use crate::{Checked, Graph, Keys, NodeId, Plan, Value, Watcher};
use std::fmt;

/// Knows how to execute a plan elsewhere.
pub trait Transport: Send + Sync {
    /// Executes `plan` over there, telling `seen` what it says; fails on an opaque.
    /// `seen` is of the call because a transport is opened for many runs.
    fn dispatch(
        &self,
        plan: &Plan,
        cargo: &Cargo<'_>,
        seen: Option<&dyn Watcher>,
    ) -> Result<Outcome, TransportError>;
}

/// What a plan needs beyond itself in order to run elsewhere.
pub struct Cargo<'a> {
    /// The graph's input, for the steps over there that read from nobody.
    pub input: &'a Value,
    /// What was produced here that the plan over there reads. Only that.
    pub known: &'a [(NodeId, Value)],
    /// What each of those is called, so the chain of keys crosses the wire.
    pub keys: &'a [(NodeId, Keys)],
    /// The graph this came from; what travels is the [`slice`](Graph::slice) of it.
    pub graph: &'a Graph<Checked>,
}

/// What came back from executing a plan elsewhere.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Outcome {
    /// What the last step returned, which is not "the last one in the map".
    pub last: Value,
    /// What each node produced, to be merged with what is here.
    pub produced: Vec<(NodeId, Value)>,
    /// What each of those is called, so keys carry on below the slice.
    pub keys: Vec<(NodeId, Keys)>,
}

impl Outcome {
    /// The same, without what cannot leave that process. `last` is never dropped,
    /// and reading one that was gives [`RunError::Lost`](crate::RunError::Lost).
    pub fn travelling(mut self) -> Self {
        self.produced.retain(|(_, value)| value.travels());
        self
    }
}

/// What a transport can answer when it cannot carry something.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransportError(String);

impl TransportError {
    /// A failure described by a message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// The message.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TransportError {}
