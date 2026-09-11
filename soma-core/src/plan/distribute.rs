//! Wrapping what runs elsewhere: a second step over a decomposed plan, because
//! a [`Device`](crate::Device) is inert for the traversal and a [`Host`] is not.
//!
//! What can be grouped is grouped, so five nodes on one worker are one trip.

use crate::{Checked, Destination, Graph, Host, Plan};

/// Wraps what runs elsewhere in [`Plan::Remote`], grouping all it can. Idempotent.
pub(super) fn distribute(plan: &Plan, graph: &Graph<Checked>) -> Plan {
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
