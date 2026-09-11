//! Everything known about one node, in one place.
//!
//! An implementation is not data, so it is the only field that does not travel.

use crate::{Device, Host, Node, NodeId};
use std::sync::Arc;

/// A node: who it is, what it is joined to, and everything anybody said about it.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NodeEntry {
    pub(crate) id: NodeId,
    /// Indices into the graph's arena, private so a dangling one cannot be written.
    pub(crate) inputs: Vec<usize>,
    pub(crate) outputs: Vec<usize>,

    /// Where inside a machine it runs. `None` is wherever it lands, not `cpu`.
    pub device: Option<Device>,
    /// Which process it runs in. `None` is here.
    pub host: Option<Host>,

    /// Whether the id was asked for, which decides if a collision renumbers.
    pub(crate) given: bool,

    /// What implements it, by name. Half of a key.
    pub identity: Option<String>,
    /// What it was built with: `Embed(512)` and `Embed(64)` are two answers.
    pub declaration: Option<String>,
    /// Settled, if it was said to be.
    pub frozen: Option<Frozen>,
    /// Worth keeping, if it was said to be.
    pub cached: Option<Cached>,
    /// Whether it maps over the items of its input, item `i` out from item `i` in.
    pub mapped: bool,
    /// Which version of the code it was written against. Never in a key.
    pub fingerprint: Option<String>,

    /// Who executes it: the only field that is not data.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) implementation: Option<Arc<dyn Node>>,
}

/// A node whose state does not change while the graph runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Frozen {
    /// The digest of the state, if there is one.
    pub state: Option<String>,
}

/// A node whose output is looked up before being computed and kept after.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cached {
    /// The salt, if one was given.
    pub salt: Option<String>,
}

impl NodeEntry {
    pub(crate) fn new(id: NodeId, identity: Option<String>, given: bool) -> Self {
        Self {
            id,
            inputs: Vec::new(),
            outputs: Vec::new(),
            given,
            device: None,
            host: None,
            identity,
            declaration: None,
            frozen: None,
            cached: None,
            mapped: false,
            fingerprint: None,
            implementation: None,
        }
    }

    /// What this node is called.
    pub fn id(&self) -> &NodeId {
        &self.id
    }

    /// Whether that name was asked for, rather than derived from the type.
    pub fn was_named(&self) -> bool {
        self.given
    }

    /// What executes it. `None` on the far side of a wire.
    pub fn implementation(&self) -> Option<&Arc<dyn Node>> {
        self.implementation.as_ref()
    }

    /// Gives this node what executes it, as a worker does with a slice.
    pub fn implement(&mut self, what: Arc<dyn Node>) -> Option<Arc<dyn Node>> {
        self.implementation.replace(what)
    }

    /// How many nodes feed it.
    pub fn arity(&self) -> usize {
        self.inputs.len()
    }

    /// Whether what it produces was said to be worth keeping.
    pub fn is_cached(&self) -> bool {
        self.cached.is_some()
    }

    /// The digest of the state it is frozen at, if it is frozen and has one.
    pub fn state(&self) -> Option<&str> {
        self.frozen.as_ref()?.state.as_deref()
    }

    /// The salt it is cached under, if it is cached and has one.
    pub fn salt(&self) -> Option<&str> {
        self.cached.as_ref()?.salt.as_deref()
    }
}

/// Everything but the implementation, which has no equality.
impl PartialEq for NodeEntry {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.given == other.given
            && self.inputs == other.inputs
            && self.outputs == other.outputs
            && self.device == other.device
            && self.host == other.host
            && self.identity == other.identity
            && self.declaration == other.declaration
            && self.frozen == other.frozen
            && self.cached == other.cached
            && self.mapped == other.mapped
            && self.fingerprint == other.fingerprint
    }
}

impl Eq for NodeEntry {}

impl std::fmt::Debug for NodeEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeEntry")
            .field("id", &self.id)
            .field("given", &self.given)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("device", &self.device)
            .field("host", &self.host)
            .field("identity", &self.identity)
            .field("declaration", &self.declaration)
            .field("frozen", &self.frozen)
            .field("cached", &self.cached)
            .field("mapped", &self.mapped)
            .field("fingerprint", &self.fingerprint)
            .field("implemented", &self.implementation.is_some())
            .finish()
    }
}
