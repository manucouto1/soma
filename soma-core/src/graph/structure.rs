//! What is connected to what, and everything else about each node.
//!
//! An arena: nodes in a `Vec`, neighbours as indices, and the name — not the
//! index — as what every public method speaks, since only the name survives a
//! cut and a wire.

use super::entry::NodeEntry;
use crate::{Device, Host, Node, NodeId};
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

/// Still being written, so it may be carrying an error.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Draft;

/// Answered [`Graph::checked`], so it can be compiled and run.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Checked;

/// A directed connection between two nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edge {
    /// Where it leaves from.
    pub source: NodeId,
    /// Where it arrives.
    pub target: NodeId,
}

/// A DAG of named nodes, each carrying its own facts, valid as it is built.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(from = "Vec<NodeEntry>", into = "Vec<NodeEntry>", bound = "")
)]
pub struct Graph<S = Draft> {
    entries: Vec<NodeEntry>,
    by_id: HashMap<NodeId, usize>,
    /// The first failure, carried because `>>` cannot answer a `Result`.
    broken: Option<GraphError>,
    state: PhantomData<S>,
}

/// Writing one by expression, where the error is carried until `checked` reads it.
impl Graph<Draft> {
    /// One node that says what it was built with, from [`somatize!`](crate::somatize).
    pub fn declaring<N: Node + 'static>(implementation: N, declaration: String) -> Graph<Draft> {
        let mut graph = Graph::of(implementation);
        graph.entries[0].declaration = Some(declaration);
        graph
    }

    /// One node, named after its type. The start of every expression.
    pub fn of<N: Node + 'static>(implementation: N) -> Graph {
        let identity = short_name(std::any::type_name::<N>());
        let mut graph = Graph::new();
        let at = graph.push(
            NodeId::from(snake_case(identity)),
            Some(identity.to_string()),
            false,
        );
        graph.entries[at].implementation = Some(Arc::new(implementation));
        graph
    }

    /// This graph, or the first failure. The only way to one you can run.
    pub fn checked(self) -> Result<Graph<Checked>, GraphError> {
        match self.broken {
            Some(why) => Err(why),
            None => Ok(Graph {
                entries: self.entries,
                by_id: self.by_id,
                broken: None,
                state: PhantomData,
            }),
        }
    }

    /// `a >> b`: every leaf of `a` feeds every root of `b`, both derived.
    pub fn series(mut self, other: Graph) -> Graph {
        let sinks: Vec<usize> = self.open(|e| e.outputs.is_empty());
        let base = self.absorb(other);
        let sources: Vec<usize> = (base..self.entries.len())
            .filter(|at| self.entries[*at].inputs.is_empty())
            .collect();
        for from in sinks {
            for &to in &sources {
                if self.broken.is_none() && !self.entries[from].outputs.contains(&to) {
                    self.join(from, to);
                }
            }
        }
        self
    }

    /// `a | b`: two branches that do not touch.
    pub fn parallel(mut self, other: Graph) -> Graph {
        self.absorb(other);
        self
    }

    /// Renames this node, refusing on a piece of more than one.
    pub fn named(mut self, id: impl Into<NodeId>) -> Graph {
        match self.entries.len() {
            1 => {
                let fresh = id.into();
                self.by_id.clear();
                self.by_id.insert(fresh.clone(), 0);
                self.entries[0].id = fresh;
                self.entries[0].given = true;
            }
            _ => self.break_with(GraphError::NamedAPiece(self.entries.len())),
        }
        self
    }
}

/// Reading one, and adding by call, which answers where the mistake is made.
impl<S> Graph<S> {
    /// An empty graph in whatever state the use calls for: empty is valid either way.
    pub fn new() -> Self {
        Self::default()
    }

    /// Connects two nodes, unless the edge exists or would close a cycle.
    pub fn add_edge(
        &mut self,
        source: impl Into<NodeId>,
        target: impl Into<NodeId>,
    ) -> Result<(), GraphError> {
        let (source, target) = (source.into(), target.into());
        let from = *self
            .by_id
            .get(&source)
            .ok_or_else(|| GraphError::UnknownNode(source.clone()))?;
        let to = *self
            .by_id
            .get(&target)
            .ok_or_else(|| GraphError::UnknownNode(target.clone()))?;

        if self.entries[from].outputs.contains(&to) {
            return Err(GraphError::DuplicateEdge {
                from: source,
                to: target,
            });
        }
        if from == to || self.reaches(to, from) {
            return Err(GraphError::WouldCycle {
                from: source,
                to: target,
            });
        }
        self.join(from, to);
        Ok(())
    }

    /// Adds a node with what implements it.
    pub fn add(
        &mut self,
        id: impl Into<NodeId>,
        implementation: Arc<dyn Node>,
        identity: impl Into<String>,
    ) -> Result<&NodeId, GraphError> {
        let id = id.into();
        if self.contains(&id) {
            return Err(GraphError::DuplicateNode(id));
        }
        let at = self.push(id, Some(identity.into()), true);
        self.entries[at].implementation = Some(implementation);
        Ok(&self.entries[at].id)
    }

    /// Adds a node, unless the id is taken. For a topology built in a loop.
    pub fn add_node(&mut self, id: impl Into<NodeId>) -> Result<&NodeId, GraphError> {
        let id = id.into();
        if self.contains(&id) {
            return Err(GraphError::DuplicateNode(id));
        }
        let at = self.push(id, None, true);
        Ok(&self.entries[at].id)
    }

    /// How many nodes there are.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// `true` while the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether the id names a node of this graph.
    pub fn contains(&self, id: &NodeId) -> bool {
        self.by_id.contains_key(id)
    }

    /// The nodes, in insertion order.
    pub fn nodes(&self) -> impl Iterator<Item = &NodeId> {
        self.entries.iter().map(NodeEntry::id)
    }

    /// Everything known about one node.
    pub fn entry(&self, id: &NodeId) -> Option<&NodeEntry> {
        self.by_id.get(id).map(|at| &self.entries[*at])
    }

    /// The same, to write on: where `.on()`, `.cached()` and the rest end up.
    pub fn entry_mut(&mut self, id: &NodeId) -> Option<&mut NodeEntry> {
        self.by_id.get(id).copied().map(|at| &mut self.entries[at])
    }

    /// Every node, whole.
    pub fn entries(&self) -> impl Iterator<Item = &NodeEntry> {
        self.entries.iter()
    }

    /// What implements a node, if anybody registered it.
    pub fn implementation(&self, id: &NodeId) -> Option<&Arc<dyn Node>> {
        self.entry(id)?.implementation()
    }

    /// The edges, by source in insertion order.
    pub fn edges(&self) -> impl Iterator<Item = Edge> + '_ {
        self.entries.iter().flat_map(move |e| {
            e.outputs.iter().map(move |to| Edge {
                source: e.id.clone(),
                target: self.entries[*to].id.clone(),
            })
        })
    }

    /// The nodes feeding into `id`, in their edges' insertion order.
    ///
    /// O(1) plus the degree, because a node carries its own neighbours.
    pub fn predecessors(&self, id: &NodeId) -> impl Iterator<Item = &NodeId> {
        self.neighbours(id, |e| &e.inputs)
    }

    /// The nodes `id` feeds into, in their edges' insertion order.
    pub fn successors(&self, id: &NodeId) -> impl Iterator<Item = &NodeId> {
        self.neighbours(id, |e| &e.outputs)
    }

    /// The nodes without predecessors: where execution enters.
    pub fn roots(&self) -> impl Iterator<Item = &NodeId> {
        self.ends(|e| e.inputs.is_empty())
    }

    /// The nodes without successors: where it leaves.
    pub fn leaves(&self) -> impl Iterator<Item = &NodeId> {
        self.ends(|e| e.outputs.is_empty())
    }

    /// This node and everything it reads, transitively, nearest first.
    pub fn upstream(&self, id: &NodeId) -> Vec<&NodeId> {
        self.transitive(id, |e| &e.inputs)
    }

    /// This node and everything that reads it, transitively, nearest first.
    pub fn downstream(&self, id: &NodeId) -> Vec<&NodeId> {
        self.transitive(id, |e| &e.outputs)
    }

    /// Each node after its predecessors, ties by insertion order so it is deterministic.
    pub fn topological_sort(&self) -> Vec<&NodeId> {
        let mut pending: Vec<usize> = self.entries.iter().map(|e| e.inputs.len()).collect();
        let mut order = Vec::with_capacity(self.entries.len());
        let mut placed = vec![false; self.entries.len()];

        while order.len() < self.entries.len() {
            let next = pending
                .iter()
                .enumerate()
                .position(|(at, left)| *left == 0 && !placed[at])
                .expect("a non-empty DAG always has a node with nothing pending");
            placed[next] = true;
            for &after in &self.entries[next].outputs {
                pending[after] -= 1;
            }
            order.push(&self.entries[next].id);
        }
        order
    }

    /// A free id from the one you want, suffixing `_2`, `_3`, … if needed.
    pub fn free_id(&self, wanted: &str) -> NodeId {
        self.vacancy(NodeId::from(wanted))
    }

    /// Just these nodes and their edges, copied whole, as a slice travels.
    pub fn slice<'a>(&self, ids: impl IntoIterator<Item = &'a NodeId>) -> Graph<S> {
        let mut taken: Vec<usize> = ids
            .into_iter()
            .filter_map(|id| self.by_id.get(id).copied())
            .collect();
        taken.sort_unstable();
        taken.dedup();

        let mut cut = Graph::<S>::default();
        for &at in &taken {
            let mut entry = self.entries[at].clone();
            entry.inputs = shifted(&entry.inputs, &taken);
            entry.outputs = shifted(&entry.outputs, &taken);
            cut.by_id.insert(entry.id.clone(), cut.entries.len());
            cut.entries.push(entry);
        }
        cut
    }

    /// The same graph as a draft, **error and all**.
    ///
    /// What a checked graph becomes when it goes back into an expression, since
    /// fusing can collide two asked-for names. Not a trip through
    /// `Vec<NodeEntry>`: that is serde's conversion, and it drops what is
    /// carried beside the entries.
    pub fn drafted(self) -> Graph<Draft> {
        Graph {
            entries: self.entries,
            by_id: self.by_id,
            broken: self.broken,
            state: PhantomData,
        }
    }

    /// No host on any node: this slice arrived where it was going.
    pub fn detached(mut self) -> Graph<S> {
        for entry in &mut self.entries {
            entry.host = None;
        }
        self
    }

    /// Whether nothing was sent away, which is what lets `distribute` be skipped.
    pub fn is_local(&self) -> bool {
        self.entries.iter().all(|e| e.host.is_none())
    }

    /// Every host it names, once each and sorted, so failures order reproducibly.
    pub fn hosts(&self) -> Vec<&Host> {
        let mut named: Vec<&Host> = self
            .entries
            .iter()
            .filter_map(|e| e.host.as_ref())
            .collect();
        named.sort();
        named.dedup();
        named
    }

    /// Whether what it keeps can honestly be kept: nothing upstream may change,
    /// and all of it needs a key.
    pub fn cacheable(&self) -> Result<(), CacheError> {
        for entry in &self.entries {
            if entry.cached.is_none() {
                continue;
            }
            for above in self.upstream(&entry.id) {
                let up = self
                    .entry(above)
                    .expect("upstream names nodes of this graph");
                if up.frozen.is_none() {
                    return Err(CacheError::Unsettled {
                        cached: entry.id.clone(),
                        moving: up.id.clone(),
                    });
                }
                if up.identity.is_none() {
                    return Err(CacheError::Nameless {
                        cached: entry.id.clone(),
                        nameless: up.id.clone(),
                    });
                }
                if up.declaration.is_none() {
                    return Err(CacheError::Undeclared {
                        cached: entry.id.clone(),
                        undeclared: up.id.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    /// This piece on one device, innermost winning.
    pub fn on(self, device: Device) -> Graph<S> {
        self.fill(|e| {
            e.device.get_or_insert_with(|| device.clone());
        })
    }

    /// This piece in one process, independent of the device.
    pub fn at(self, host: impl Into<Host>) -> Graph<S> {
        let host = host.into();
        self.fill(|e| {
            e.host.get_or_insert_with(|| host.clone());
        })
    }

    /// This piece settled: its state does not change while the graph runs.
    pub fn frozen(self) -> Graph<S> {
        self.fill(|e| {
            e.frozen.get_or_insert_with(Default::default);
        })
    }

    /// This piece worth keeping: looked up before computing, kept after.
    pub fn cached(self) -> Graph<S> {
        self.fill(|e| {
            e.cached.get_or_insert_with(Default::default);
        })
    }

    /// This piece maps over its input's items, giving a cache the grain of one.
    pub fn mapped(self) -> Graph<S> {
        self.fill(|e| e.mapped = true)
    }

    fn push(&mut self, wanted: NodeId, identity: Option<String>, given: bool) -> usize {
        let at = self.entries.len();
        self.by_id.insert(wanted.clone(), at);
        self.entries.push(NodeEntry::new(wanted, identity, given));
        at
    }

    fn join(&mut self, from: usize, to: usize) {
        self.entries[from].outputs.push(to);
        self.entries[to].inputs.push(from);
    }

    fn break_with(&mut self, why: GraphError) {
        if self.broken.is_none() {
            self.broken = Some(why);
        }
    }

    /// Takes another's nodes, renaming collisions; its indices shift by `base`.
    fn absorb(&mut self, other: Graph) -> usize {
        if let Some(why) = other.broken {
            self.break_with(why);
        }
        let base = self.entries.len();
        for mut entry in other.entries {
            for at in entry.inputs.iter_mut().chain(entry.outputs.iter_mut()) {
                *at += base;
            }
            entry.id = self.free_for(entry.id, entry.given);
            self.by_id.insert(entry.id.clone(), self.entries.len());
            self.entries.push(entry);
        }
        base
    }

    /// The id it wants when free, and the first `_n` that is not taken otherwise.
    /// Where an arriving node lands: a derived name renumbers, an asked-for one
    /// is refused. Both take a free id, so what is left is coherent.
    fn free_for(&mut self, wanted: NodeId, given: bool) -> NodeId {
        if given && self.by_id.contains_key(&wanted) {
            self.break_with(GraphError::DuplicateNode(wanted.clone()));
        }
        self.vacancy(wanted)
    }

    fn vacancy(&self, wanted: NodeId) -> NodeId {
        if !self.by_id.contains_key(&wanted) {
            return wanted;
        }
        let mut n = 1;
        loop {
            n += 1;
            let candidate = NodeId::from(format!("{}_{n}", wanted.as_str()));
            if !self.by_id.contains_key(&candidate) {
                return candidate;
            }
        }
    }

    fn fill(mut self, mut what: impl FnMut(&mut NodeEntry)) -> Graph<S> {
        for entry in &mut self.entries {
            what(entry);
        }
        self
    }

    fn open(&self, free: fn(&NodeEntry) -> bool) -> Vec<usize> {
        (0..self.entries.len())
            .filter(|at| free(&self.entries[*at]))
            .collect()
    }

    fn neighbours<'g>(
        &'g self,
        id: &NodeId,
        side: fn(&'g NodeEntry) -> &'g [usize],
    ) -> impl Iterator<Item = &'g NodeId> {
        self.by_id
            .get(id)
            .map(|at| side(&self.entries[*at]))
            .unwrap_or(&[])
            .iter()
            .map(move |at| &self.entries[*at].id)
    }

    fn ends(&self, open: fn(&NodeEntry) -> bool) -> impl Iterator<Item = &NodeId> {
        self.entries
            .iter()
            .filter(move |e| open(e))
            .map(NodeEntry::id)
    }

    fn transitive<'g>(
        &'g self,
        id: &NodeId,
        side: fn(&'g NodeEntry) -> &'g [usize],
    ) -> Vec<&'g NodeId> {
        let Some(start) = self.by_id.get(id) else {
            return Vec::new();
        };
        let mut seen = vec![false; self.entries.len()];
        let (mut out, mut next) = (vec![*start], 0);
        seen[*start] = true;
        while next < out.len() {
            for &at in side(&self.entries[out[next]]) {
                if !seen[at] {
                    seen[at] = true;
                    out.push(at);
                }
            }
            next += 1;
        }
        out.into_iter().map(|at| &self.entries[at].id).collect()
    }

    /// Whether `from` reaches `to` by following edges. This is the cycle check.
    fn reaches(&self, from: usize, to: usize) -> bool {
        let mut seen = vec![false; self.entries.len()];
        let mut frontier = vec![from];
        while let Some(at) = frontier.pop() {
            if at == to {
                return true;
            }
            if !seen[at] {
                seen[at] = true;
                frontier.extend(self.entries[at].outputs.iter().copied());
            }
        }
        false
    }
}

/// By hand: `derive` would ask `S` for bounds a `PhantomData` never needs.
impl<S> Clone for Graph<S> {
    fn clone(&self) -> Self {
        Graph {
            entries: self.entries.clone(),
            by_id: self.by_id.clone(),
            broken: self.broken.clone(),
            state: PhantomData,
        }
    }
}

impl<S> Default for Graph<S> {
    fn default() -> Self {
        Graph {
            entries: Vec::new(),
            by_id: HashMap::new(),
            broken: None,
            state: PhantomData,
        }
    }
}

impl<S> PartialEq for Graph<S> {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries && self.broken == other.broken
    }
}

impl<S> Eq for Graph<S> {}

impl<S> fmt::Debug for Graph<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graph")
            .field("entries", &self.entries)
            .field("broken", &self.broken)
            .finish()
    }
}

/// What travels is the entries; the index is rebuilt.
impl<S> From<Vec<NodeEntry>> for Graph<S> {
    fn from(entries: Vec<NodeEntry>) -> Self {
        let by_id = entries
            .iter()
            .enumerate()
            .map(|(at, e)| (e.id.clone(), at))
            .collect();
        Graph {
            entries,
            by_id,
            broken: None,
            state: PhantomData,
        }
    }
}

impl<S> From<Graph<S>> for Vec<NodeEntry> {
    fn from(graph: Graph<S>) -> Self {
        graph.entries
    }
}

/// The neighbours that are inside the cut, renumbered to their place in it.
fn shifted(side: &[usize], taken: &[usize]) -> Vec<usize> {
    side.iter()
        .filter_map(|at| taken.binary_search(at).ok())
        .collect()
}

/// The last segment of what `type_name` gave.
fn short_name(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

fn snake_case(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (at, c) in name.chars().enumerate() {
        if c.is_uppercase() && at > 0 {
            out.push('_');
        }
        out.extend(c.to_lowercase());
    }
    out
}

/// An attempt to build a graph that cannot exist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    /// There is already a node with that id.
    DuplicateNode(NodeId),
    /// The id names no node of this graph.
    UnknownNode(NodeId),
    /// That edge is already there.
    DuplicateEdge {
        /// Source.
        from: NodeId,
        /// Target.
        to: NodeId,
    },
    /// Adding that edge would close a cycle.
    WouldCycle {
        /// Source.
        from: NodeId,
        /// Target, which already reaches the source.
        to: NodeId,
    },
    /// `.named()` on something that is not one node.
    NamedAPiece(usize),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateNode(id) => write!(f, "there is already a node called `{id}`"),
            Self::UnknownNode(id) => write!(f, "`{id}` names no node of this graph"),
            Self::DuplicateEdge { from, to } => {
                write!(f, "the edge `{from}` → `{to}` already exists")
            }
            Self::WouldCycle { from, to } => write!(
                f,
                "the edge `{from}` → `{to}` would close a cycle: `{to}` already reaches `{from}`"
            ),
            Self::NamedAPiece(n) => write!(
                f,
                "`.named()` was given a piece of {n} nodes: a name belongs to one node, \
                 so name them where they are declared"
            ),
        }
    }
}

impl std::error::Error for GraphError {}

/// Why what this graph says to keep could not honestly be kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    /// Something a cached node depends on can still change.
    Unsettled {
        /// The one that says to keep its output.
        cached: NodeId,
        /// The one that can still change. The same node when it is itself.
        moving: NodeId,
    },
    /// Something a cached node depends on has no identity, so no key.
    Nameless {
        /// The one that says to keep its output.
        cached: NodeId,
        /// The one nobody said what it is.
        nameless: NodeId,
    },
    /// Something under a cached node never said what it was built with.
    Undeclared {
        /// The one that says to keep its output.
        cached: NodeId,
        /// The one nobody said what it was built with.
        undeclared: NodeId,
    },
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsettled { cached, moving } if cached == moving => write!(
                f,
                "`{cached}` keeps its output and is not frozen: what is worth keeping \
                 is what does not change, and a node that still trains gets a new key \
                 every run"
            ),
            Self::Unsettled { cached, moving } => write!(
                f,
                "`{cached}` keeps its output and `{moving}`, which it reads, is not \
                 frozen: an output is only reusable if nothing above it can change"
            ),
            Self::Nameless { cached, nameless } if cached == nameless => write!(
                f,
                "`{cached}` keeps its output and nobody said what implements it, so \
                 there is nothing to build its key out of"
            ),
            Self::Nameless { cached, nameless } => write!(
                f,
                "`{cached}` keeps its output and nobody said what implements `{nameless}`, \
                 which it reads: a chain of keys with a hole in it reaches nothing below"
            ),
            Self::Undeclared { cached, undeclared } if cached == undeclared => write!(
                f,
                "`{cached}` keeps its output and nobody said what it was built with, so \
                 two of its class would share a key and the second would be handed the \
                 first one's value: say `somatize!({undeclared} {{ .. }})` with the fields \
                 that tell them apart, or with none if there are none"
            ),
            Self::Undeclared { cached, undeclared } => write!(
                f,
                "`{cached}` keeps its output and nobody said what `{undeclared}`, which it \
                 reads, was built with: two of that class would share a key, and what is \
                 kept below them would be the wrong value"
            ),
        }
    }
}

impl std::error::Error for CacheError {}
