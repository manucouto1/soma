//! The decided shape of an execution: a [`Graph`] says which nodes exist, a
//! `Plan` how they are walked. Every step carries where its input comes from,
//! so executing never looks at the graph again.
//!
//! [`compile`] **decomposes**, recovering the tree from the graph and never from
//! the expression, so a graph built in a loop gives the same plan. The flat
//! `Sequence` is not a gap: some DAGs have no tree — the minimal one is the "N"
//! (`a→c`, `a→d`, `b→d`) — see Valdes, Tarjan and Lawler, SIAM J. Comput. 11(2),
//! 1982. [`distribute`] is a second step because a device is inert for the
//! traversal and a [`Host`] is not.

use crate::{Checked, Graph, Host, NodeId};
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

/// Decides how this graph is walked. Fails if a node has no implementation.
pub fn compile(graph: &Graph<Checked>) -> Result<Plan, CompileError> {
    if graph.is_empty() {
        return Ok(Plan::Empty);
    }

    let order = graph.topological_sort();
    for node in &order {
        if graph.implementation(node).is_none() {
            return Err(CompileError::NoImplementation((*node).clone()));
        }
    }

    Ok(decompose(graph, &order))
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
    /// Every step in declaration order, entering a [`Remote`](Plan::Remote).
    pub fn steps(&self) -> impl Iterator<Item = Step<'_>> {
        Steps { left: vec![self] }
    }

    /// Where each part runs, not entering a [`Remote`](Plan::Remote) — which is
    /// what makes [`distribute`] idempotent.
    pub fn destinations(&self) -> impl Iterator<Item = Destination<'_>> {
        Destinations { left: vec![self] }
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

/// Wraps what runs elsewhere in [`Plan::Remote`], grouping all it can. Idempotent.
pub fn distribute(plan: &Plan, graph: &Graph<Checked>) -> Plan {
    if graph.is_local() {
        return plan.clone();
    }
    wrap(plan, graph)
}

/// Where everything inside a plan runs.
enum Where {
    /// There are no nodes, so it runs nowhere.
    Nothing,
    /// All in the same place: a host, or — with `None` — here.
    All(Option<Host>),
    /// In more than one place, so it has to be descended into and split.
    Mixed,
}

fn wrap(plan: &Plan, graph: &Graph<Checked>) -> Plan {
    if matches!(plan, Plan::Remote { .. }) {
        return plan.clone();
    }
    match uniform(plan, graph) {
        Where::All(Some(host)) => Plan::Remote {
            host,
            inner: Box::new(plan.clone()),
        },
        Where::All(None) | Where::Nothing => plan.clone(),
        Where::Mixed => match plan {
            Plan::Sequence(plans) => Plan::Sequence(runs(plans, graph)),
            // No regrouping: it would change declaration order, which is observable.
            Plan::Wave(branches) => Plan::Wave(branches.iter().map(|p| wrap(p, graph)).collect()),
            Plan::Empty | Plan::Execute { .. } | Plan::Remote { .. } => plan.clone(),
        },
    }
}

/// A sequence's steps, merging consecutive runs for one host — the order is topological.
fn runs(plans: &[Plan], graph: &Graph<Checked>) -> Vec<Plan> {
    let mut out: Vec<Plan> = Vec::new();
    let mut run: Vec<Plan> = Vec::new();
    let mut destination: Option<Host> = None;

    for plan in plans {
        let here = match plan {
            Plan::Remote { .. } => None,
            _ => match uniform(plan, graph) {
                Where::All(Some(host)) => Some(host),
                Where::All(None) | Where::Nothing | Where::Mixed => None,
            },
        };
        if here != destination {
            close(&mut out, &mut run, destination.take());
            destination = here;
        }
        match destination {
            Some(_) => run.push(plan.clone()),
            None => out.push(wrap(plan, graph)),
        }
    }
    close(&mut out, &mut run, destination);
    out
}

/// Closes the open run, if any, as a single trip.
fn close(out: &mut Vec<Plan>, run: &mut Vec<Plan>, destination: Option<Host>) {
    let Some(host) = destination else { return };
    // A run of one is not a sequence of one: shape cannot depend on arrival.
    let inner = match run.len() {
        1 => run.remove(0),
        _ => Plan::Sequence(std::mem::take(run)),
    };
    out.push(Plan::Remote {
        host,
        inner: Box::new(inner),
    });
}

/// Whether the whole plan lands in the same place. `None` means "here".
fn uniform(plan: &Plan, graph: &Graph<Checked>) -> Where {
    let places: Vec<Option<Host>> = plan
        .destinations()
        .map(|destination| match destination {
            Destination::Node(node) => graph.entry(node).and_then(|e| e.host.clone()),
            Destination::Away(host) => Some(host.clone()),
        })
        .collect();
    match places.split_first() {
        None => Where::Nothing,
        Some((first, rest)) if rest.iter().all(|host| host == first) => Where::All(first.clone()),
        Some(_) => Where::Mixed,
    }
}

/// The shape of a subset, topologically ordered and always closed under paths.
fn decompose<'g>(graph: &'g Graph<Checked>, nodes: &[&'g NodeId]) -> Plan {
    match nodes {
        [] => Plan::Empty,
        [only] => step(graph, only),
        _ => {
            let parts = components(graph, nodes);
            if parts.len() > 1 {
                return Plan::Wave(parts.iter().map(|part| decompose(graph, part)).collect());
            }

            let Some(cut) = series_cut(graph, nodes) else {
                // No cut, no tree: walked in sequence, as before waves existed.
                return Plan::Sequence(nodes.iter().map(|node| step(graph, node)).collect());
            };

            // Flattening the recursion on the right leaves `Sequence` with its
            // steps in a row rather than nested.
            let mut steps = vec![decompose(graph, &nodes[..cut])];
            match decompose(graph, &nodes[cut..]) {
                Plan::Sequence(rest) => steps.extend(rest),
                other => steps.push(other),
            }
            Plan::Sequence(steps)
        }
    }
}

/// A lone step, reading the whole graph's predecessors and not the subset's.
fn step(graph: &Graph<Checked>, node: &NodeId) -> Plan {
    Plan::Execute {
        node: node.clone(),
        from: graph.predecessors(node).cloned().collect(),
    }
}

/// The undirected components of the subgraph, each keeping topological order.
fn components<'g>(graph: &'g Graph<Checked>, nodes: &[&'g NodeId]) -> Vec<Vec<&'g NodeId>> {
    let mut unassigned: Vec<bool> = vec![true; nodes.len()];
    let mut out = Vec::new();

    for start in 0..nodes.len() {
        if !unassigned[start] {
            continue;
        }
        unassigned[start] = false;
        let mut group = vec![start];
        let mut frontier = vec![start];

        while let Some(i) = frontier.pop() {
            for j in 0..nodes.len() {
                if unassigned[j] && adjacent(graph, nodes[i], nodes[j]) {
                    unassigned[j] = false;
                    group.push(j);
                    frontier.push(j);
                }
            }
        }

        group.sort_unstable();
        out.push(group.into_iter().map(|i| nodes[i]).collect());
    }
    out
}

/// Whether there is an edge between the two, in either direction.
fn adjacent(graph: &Graph<Checked>, a: &NodeId, b: &NodeId) -> bool {
    graph.successors(a).any(|s| s == b) || graph.successors(b).any(|s| s == a)
}

/// Where the sequence splits: the smallest series cut, if there is one.
fn series_cut(graph: &Graph<Checked>, nodes: &[&NodeId]) -> Option<usize> {
    (1..nodes.len()).find(|cut| is_series_cut(graph, &nodes[..*cut], &nodes[*cut..]))
}

/// Whether `before >> after` is exactly it: nothing crosses outside the ends.
fn is_series_cut(graph: &Graph<Checked>, before: &[&NodeId], after: &[&NodeId]) -> bool {
    let sinks: Vec<&NodeId> = before
        .iter()
        .copied()
        .filter(|node| !graph.successors(node).any(|s| before.contains(&s)))
        .collect();
    let sources: Vec<&NodeId> = after
        .iter()
        .copied()
        .filter(|node| !graph.predecessors(node).any(|p| after.contains(&p)))
        .collect();

    let crosses_outside_the_ends = before.iter().any(|node| {
        graph
            .successors(node)
            .any(|succ| after.contains(&succ) && !(sinks.contains(node) && sources.contains(&succ)))
    });
    if crosses_outside_the_ends {
        return false;
    }

    sinks.iter().all(|sink| {
        let onward: Vec<&NodeId> = graph.successors(sink).collect();
        sources.iter().all(|source| onward.contains(source))
    })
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
