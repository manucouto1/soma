//! Recovering the tree of a graph: what runs in a row, and what runs at once.
//!
//! It reads the **graph** and never the expression that wrote it, so a graph
//! built in a loop gives the same plan. The flat `Sequence` is not a gap: some
//! DAGs have no tree — the minimal one is the "N" (`a→c`, `a→d`, `b→d`) — see
//! Valdes, Tarjan and Lawler, SIAM J. Comput. 11(2), 1982.

use crate::{Checked, Graph, NodeId, Plan};

/// The shape of a subset, topologically ordered and always closed under paths.
pub(super) fn decompose<'g>(graph: &'g Graph<Checked>, nodes: &[&'g NodeId]) -> Plan {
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
