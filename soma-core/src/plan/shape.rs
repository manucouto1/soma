//! The decided shape of an execution: a [`Graph`] says which nodes exist, a
//! `Plan` how they are walked. Every step carries where its input comes from,
//! so executing never looks at the graph again.
//!
//! A plan answers about itself — what it reads, what it produces, what nobody
//! needs — so the engine never rebuilds any of it out of a walk.

use crate::{Checked, Graph, Host, NodeId};
use std::collections::HashSet;
use std::fmt;

/// How a graph is walked. Not `non_exhaustive`: each variant is a decision.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Plan {
    /// Nothing to do.
    Empty,
    /// Advance one node until it finishes.
    Execute {
        /// Which one.
        node: NodeId,
        /// Where its input comes from. Empty = the graph's input.
        from: Vec<NodeId>,
    },
    /// One after another, each reading what has already been produced.
    Sequence(Vec<Plan>),
    /// Launched at once, one per component, so they are disjoint.
    Wave(Vec<Plan>),
    /// This slice runs elsewhere — a whole plan, so five nodes go in one trip.
    Remote {
        /// Where.
        host: Host,
        /// What runs there.
        inner: Box<Plan>,
    },
}

/// One step of a plan: a node, and where its input comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step<'p> {
    /// Which node.
    pub node: &'p NodeId,
    /// Which nodes it reads. Empty means the graph's input.
    pub from: &'p [NodeId],
}

/// What decides where one part of a plan runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Destination<'p> {
    /// A node, whose host — if it has one — the graph knows.
    Node(&'p NodeId),
    /// A slice that already says where it goes.
    Away(&'p Host),
}

impl Plan {
    /// Decides how this graph is walked. Fails if a node has no implementation.
    pub fn of(graph: &Graph<Checked>) -> Result<Self, CompileError> {
        if graph.is_empty() {
            return Ok(Plan::Empty);
        }

        let order = graph.topological_sort();
        for node in &order {
            if graph.implementation(node).is_none() {
                return Err(CompileError::NoImplementation((*node).clone()));
            }
        }

        Ok(super::decompose::decompose(graph, &order))
    }

    /// The same plan with what runs elsewhere wrapped in [`Remote`](Plan::Remote),
    /// grouping all it can. Idempotent.
    pub fn distributed(&self, graph: &Graph<Checked>) -> Self {
        super::distribute::distribute(self, graph)
    }

    /// Every step in declaration order, entering a [`Remote`](Plan::Remote).
    pub fn steps(&self) -> impl Iterator<Item = Step<'_>> {
        Steps { left: vec![self] }
    }

    /// Where each part runs, not entering a [`Remote`](Plan::Remote) — which is
    /// what makes [`distributed`](Self::distributed) idempotent.
    pub fn destinations(&self) -> impl Iterator<Item = Destination<'_>> {
        Destinations { left: vec![self] }
    }

    /// What it reads and does not produce: what has to travel with it.
    pub fn needs(&self) -> Vec<NodeId> {
        let produced: Vec<&NodeId> = self.steps().map(|step| step.node).collect();
        let mut out: Vec<NodeId> = Vec::new();
        for id in self.steps().flat_map(|step| step.from) {
            if !produced.contains(&id) && !out.contains(id) {
                out.push(id.clone());
            }
        }
        out
    }

    /// The nodes whose output no other node reads: the leaves.
    pub fn terminals(&self) -> Vec<NodeId> {
        let consumed: Vec<&NodeId> = self.steps().flat_map(|step| step.from).collect();
        self.steps()
            .map(|step| step.node)
            .filter(|node| !consumed.contains(node))
            .cloned()
            .collect()
    }

    /// Given what is already kept, which steps nobody needs: from the leaves
    /// backwards, since a node whose answer is kept does not need its inputs.
    pub fn unneeded(&self, kept: &HashSet<&NodeId>) -> HashSet<NodeId> {
        let mut needed: HashSet<NodeId> = HashSet::new();
        let mut asking: Vec<NodeId> = self.terminals();
        while let Some(node) = asking.pop() {
            if !needed.insert(node.clone()) || kept.contains(&node) {
                continue;
            }
            for step in self.steps().filter(|step| *step.node == node) {
                asking.extend(step.from.iter().cloned());
            }
        }
        self.steps()
            .map(|step| step.node)
            .filter(|node| !needed.contains(*node))
            .cloned()
            .collect()
    }
}

/// The stack of [`Plan::steps`], pushed in reverse so popping declares in order.
struct Steps<'p> {
    left: Vec<&'p Plan>,
}

impl<'p> Iterator for Steps<'p> {
    type Item = Step<'p>;

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(plan) = self.left.pop() {
            match plan {
                Plan::Empty => {}
                Plan::Execute { node, from } => return Some(Step { node, from }),
                Plan::Sequence(plans) | Plan::Wave(plans) => self.left.extend(plans.iter().rev()),
                Plan::Remote { inner, .. } => self.left.push(inner),
            }
        }
        None
    }
}

/// The stack of [`Plan::destinations`]: the same walk, stopping where that descends.
struct Destinations<'p> {
    left: Vec<&'p Plan>,
}

impl<'p> Iterator for Destinations<'p> {
    type Item = Destination<'p>;

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(plan) = self.left.pop() {
            match plan {
                Plan::Empty => {}
                Plan::Execute { node, .. } => return Some(Destination::Node(node)),
                Plan::Sequence(plans) | Plan::Wave(plans) => self.left.extend(plans.iter().rev()),
                Plan::Remote { host, .. } => return Some(Destination::Away(host)),
            }
        }
        None
    }
}

/// Why it was not possible to decide how to walk the graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompileError {
    /// The node is in the graph but nobody registered what it does.
    NoImplementation(NodeId),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoImplementation(id) => {
                write!(f, "node `{id}` has no registered implementation")
            }
        }
    }
}

impl std::error::Error for CompileError {}
