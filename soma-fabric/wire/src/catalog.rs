//! The store: which implementation belongs to each node.
//!
//! Here and not in the core because here is the one place that needs it: a
//! worker holds implementations and no graph, and is handed a slice carrying
//! everything about its nodes except what runs them. A graph declared beside
//! its implementations has no use for this — its nodes carry their own.

use somatize_core::{Node, NodeId};
use std::collections::HashMap;
use std::sync::Arc;

/// A graph's implementations, by node id.
#[derive(Default, Clone)]
pub struct Catalog {
    nodes: HashMap<NodeId, Arc<dyn Node>>,
}

impl Catalog {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a node's implementation, returning whatever was there before.
    pub fn insert(&mut self, id: impl Into<NodeId>, node: Arc<dyn Node>) -> Option<Arc<dyn Node>> {
        self.nodes.insert(id.into(), node)
    }

    /// The implementation registered for a node.
    pub fn get(&self, id: &NodeId) -> Option<&Arc<dyn Node>> {
        self.nodes.get(id)
    }

    /// Gives every node it knows about what executes it, and answers which ones
    /// it could not. A slice arrives with none.
    pub fn implementing(
        &self,
        graph: &mut somatize_core::Graph<somatize_core::Checked>,
    ) -> Vec<NodeId> {
        let ids: Vec<NodeId> = graph.nodes().cloned().collect();
        let mut missing = Vec::new();
        for id in ids {
            match self.nodes.get(&id) {
                Some(what) => {
                    graph
                        .entry_mut(&id)
                        .expect("the id came from this graph")
                        .implement(what.clone());
                }
                None => missing.push(id),
            }
        }
        missing
    }

    /// How many implementations there are.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

impl std::fmt::Debug for Catalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Catalog")
            .field("nodes", &self.nodes.keys().collect::<Vec<_>>())
            .finish()
    }
}
