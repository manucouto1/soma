//! What executing needs to be given: a graph, and the holes filled in.
//!
//! An executor is configuration and nothing else. One walk's state — what has
//! been produced, what it is called, how long it has been going — belongs to a
//! [`Walk`](super::walk::Walk), which is why an executor can be shared and a
//! walk cannot.

use super::walk::Walk;
use crate::{
    Checked, Device, Fact, Graph, Host, Keeper, Keys, NodeEntry, NodeError, NodeId, Outcome, Plan,
    Transport, TransportError, Value, Watcher,
};
use std::fmt;
use std::time::Instant;

/// What the engine writes beside a kept value. Public: a store outlives a process.
pub const NODE: &str = "node";

/// Which version of the code produced it, beside the value and not in the name.
pub const FINGERPRINT: &str = "fingerprint";

/// What the graph was fed, by content. Written on [`run`](Executor::run) only,
/// since a key does not run backwards and a slice never sees the input.
pub const INPUT: &str = "input";

/// The words the engine writes itself, so a stamp can be refused for clashing.
pub const OURS: [&str; 3] = [NODE, FINGERPRINT, INPUT];

/// Executes plans. A type because executing needs the graph and the transports.
pub struct Executor<'a> {
    /// What exists, where it runs and what is remembered — declared, so it travels.
    pub(super) graph: &'a Graph<Checked>,
    /// Who hashes and where names end up. Injected, so it does not travel.
    pub(super) keeper: Option<&'a dyn Keeper>,
    /// Which host it reaches, and how. A list because there are two or three.
    pub(super) transports: Vec<(Host, &'a dyn Transport)>,
    /// Who is told what happened. Injected, so it does not travel.
    pub(super) watcher: Option<&'a dyn Watcher>,
    /// What else to write beside what this run keeps. See [`stamping`](Self::stamping).
    pub(super) stamp: Vec<(String, String)>,
}

impl<'a> Executor<'a> {
    /// An executor over this graph, with nothing injected yet.
    pub fn new(graph: &'a Graph<Checked>) -> Self {
        Self {
            graph,
            keeper: None,
            transports: Vec::new(),
            watcher: None,
            stamp: Vec::new(),
        }
    }

    /// The same, with somewhere to keep what it names. Without it, no key at all.
    pub fn keeping(mut self, keeper: &'a dyn Keeper) -> Self {
        self.keeper = Some(keeper);
        self
    }

    /// The same, reaching a host. An unresolved name is [`RunError::NoTransport`].
    pub fn reaching(mut self, host: impl Into<Host>, transport: &'a dyn Transport) -> Self {
        self.transports.push((host.into(), transport));
        self
    }

    /// The same, telling this one what it sees, there and back attributed.
    pub fn watching(mut self, watcher: &'a dyn Watcher) -> Self {
        self.watcher = Some(watcher);
        self
    }

    /// The same, writing this beside everything it keeps: opaque text about the
    /// world outside the graph, which travels with a slice.
    pub fn stamping(mut self, stamp: impl IntoIterator<Item = (String, String)>) -> Self {
        self.stamp = stamp.into_iter().collect();
        self
    }

    /// Executes the plan; the first failure stops it. The only place a run ends,
    /// since a slice is not a `forward`.
    pub fn run(&self, plan: &Plan, input: Value) -> Result<Value, RunError> {
        let began = Instant::now();
        let answer = Walk::new(self, began, &input).forward(plan);
        match &answer {
            Ok(_) => self.saw(|| Fact::Finished {
                took: began.elapsed(),
            }),
            Err(why) => self.saw(|| Fact::Broke {
                why: why.to_string(),
            }),
        }
        answer
    }

    /// Executes a slice that knows what came before, as a worker does. `known` and
    /// `named` go in as if produced here, come back in neither, and are id-ordered.
    pub fn resume(
        &self,
        plan: &Plan,
        input: Value,
        known: Vec<(NodeId, Value)>,
        named: Vec<(NodeId, Keys)>,
    ) -> Result<Outcome, RunError> {
        // From its own start: two wall clocks would not have composed.
        let mut walking = Walk::new(self, Instant::now(), &input);
        walking.takes(known, named);
        let brought = walking.holds();

        // Not pruned, and nothing foreseen: only the sender knows what is read,
        // and it already chose.
        let last = walking.walk(plan)?;

        let (produced, keys) = walking.added(&brought);
        Ok(Outcome {
            last,
            produced,
            keys,
        })
    }

    /// One fact, if anybody listens. A closure, so an unwatched run costs a branch.
    pub(super) fn saw(&self, fact: impl FnOnce() -> Fact) {
        if let Some(watcher) = self.watcher {
            watcher.saw(&fact());
        }
    }

    /// Whether this node was declared to map over the items of its input.
    pub(super) fn maps(&self, node: &NodeId) -> bool {
        self.entry(node).is_some_and(|e| e.mapped)
    }

    /// Where this node was said to run. Unsaid means wherever it lands.
    pub(super) fn device(&self, node: &NodeId) -> Option<&'a Device> {
        self.entry(node).and_then(|e| e.device.as_ref())
    }

    /// What implements this node, as the graph has it.
    pub(super) fn implementation(
        &self,
        node: &NodeId,
    ) -> Result<&'a std::sync::Arc<dyn crate::Node>, RunError> {
        self.graph
            .implementation(node)
            .ok_or_else(|| RunError::NoImplementation(node.clone()))
    }

    pub(super) fn entry(&self, node: &NodeId) -> Option<&'a NodeEntry> {
        self.graph.entry(node)
    }

    pub(super) fn is_cached(&self, node: &NodeId) -> bool {
        self.entry(node).is_some_and(NodeEntry::is_cached)
    }

    pub(super) fn fingerprint_of(&self, node: &NodeId) -> Option<&'a str> {
        self.entry(node)?.fingerprint.as_deref()
    }
}

/// Why the execution stopped: the implementations' failures, the structural ones
/// having been ruled out in [`Plan::of`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunError {
    /// The plan names a node nobody said what implements.
    NoImplementation(NodeId),
    /// The node failed.
    Node {
        /// Where it happened.
        node: NodeId,
        /// What it said.
        source: NodeError,
    },
    /// The plan sends a slice to a host nobody knows how to reach.
    NoTransport(Host),
    /// The transport could not carry the slice, or what ran there failed.
    Transport {
        /// Which host it was bound for.
        host: Host,
        /// What the transport said.
        source: TransportError,
    },
    /// A mapped node was handed something that is not a list, or answered one.
    NotItems {
        /// Which node.
        node: NodeId,
        /// And what arrived instead.
        given: String,
    },
    /// A mapped node answered a different number of items than it was handed.
    Uncounted {
        /// Which node.
        node: NodeId,
        /// How many items it was handed.
        asked: usize,
        /// And how many came back.
        answered: usize,
    },
    /// Kept when the store was asked and gone when read, with its inputs skipped.
    Vanished {
        /// The one with nothing left to run.
        node: NodeId,
    },
    /// A step reads what another produced, and it never came back from where it ran.
    Lost {
        /// The one that cannot be assembled.
        node: NodeId,
        /// What it was reading.
        from: NodeId,
    },
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoImplementation(id) => {
                write!(f, "node `{id}` has no registered implementation")
            }
            Self::Node { node, source } => write!(f, "node `{node}` failed: {source}"),
            Self::NotItems { node, given } => write!(
                f,
                "`{node}` maps over the items of its input, so what reaches it and \
                 what it answers with are lists; a `{given}` is one thing and has \
                 no items. Either it does not map, or whoever feeds it should be \
                 handing it a list"
            ),
            Self::Uncounted {
                node,
                asked,
                answered,
            } => write!(
                f,
                "`{node}` was handed {asked} items and answered with {answered}: a \
                 node that maps gives back one for each, in order, or nobody can \
                 tell which answer belongs to which item"
            ),
            Self::NoTransport(host) => write!(
                f,
                "there is a slice placed on `{host}` and this executor cannot reach it"
            ),
            Self::Transport { host, source } => write!(f, "carrying a slice to `{host}`: {source}"),
            Self::Vanished { node } => write!(
                f,
                "what was kept for `{node}` was there when the store was asked and gone when \
                 it was read, and what feeds it was not run because of that answer. Nothing \
                 was lost — run it again"
            ),
            Self::Lost { node, from } => write!(
                f,
                "`{node}` reads what `{from}` produced, and that stayed where it ran: \
                 only what can leave a process comes back from one"
            ),
        }
    }
}

impl std::error::Error for RunError {}
