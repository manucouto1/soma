//! Where each node runs, and what placing **does not** touch.
//!
//! This used to test a `Placement`: two maps from id to place, beside the
//! graph. The maps are now two fields of the node, so what is asked here is
//! asked of the graph — but *what* is asked is the same, down to the
//! counterexamples that decided the shape.

use crate::doubles::Add;
use somatize_core::{Checked, Device, Graph, Host, NodeId, compile, node};

/// What was said about one node, for the assertions that read like the old
/// `placement.of(&id)` did.
fn device_of<'g>(graph: &'g Graph<Checked>, id: &str) -> Option<&'g Device> {
    graph.entry(&NodeId::from(id))?.device.as_ref()
}

fn host_of<'g>(graph: &'g Graph<Checked>, id: &str) -> Option<&'g Host> {
    graph.entry(&NodeId::from(id))?.host.as_ref()
}

/// A graph of loose nodes, for the questions that are about the places alone.
fn loose(ids: &[&str]) -> Graph<Checked> {
    let mut graph = Graph::new();
    for id in ids {
        graph.add_node(*id).unwrap();
    }
    graph
}

fn place(graph: &mut Graph<Checked>, id: &str, device: Device) -> Option<Device> {
    graph
        .entry_mut(&NodeId::from(id))
        .expect("a node of this graph")
        .device
        .replace(device)
}

fn place_at(graph: &mut Graph<Checked>, id: &str, host: Host) -> Option<Host> {
    graph
        .entry_mut(&NodeId::from(id))
        .expect("a node of this graph")
        .host
        .replace(host)
}

#[test]
fn a_node_knows_where_it_runs() {
    let mut graph = loose(&["a"]);
    assert!(device_of(&graph, "a").is_none());

    assert_eq!(place(&mut graph, "a", Device::Cuda(0)), None);
    assert_eq!(device_of(&graph, "a"), Some(&Device::Cuda(0)));
}

#[test]
fn placing_again_returns_where_it_was() {
    let mut graph = loose(&["a"]);
    place(&mut graph, "a", Device::Cpu);
    assert_eq!(place(&mut graph, "a", Device::Cuda(0)), Some(Device::Cpu));
    assert_eq!(device_of(&graph, "a"), Some(&Device::Cuda(0)));
}

#[test]
fn unplaced_is_not_the_same_as_on_cpu() {
    // "Wherever it already is" and "move it to the cpu" are different orders,
    // which is why the field is an `Option` and not a `Device::Cpu` default.
    let mut graph = loose(&["a", "b"]);
    place(&mut graph, "a", Device::Cpu);
    assert_eq!(device_of(&graph, "a"), Some(&Device::Cpu));
    assert_eq!(device_of(&graph, "b"), None);
}

#[test]
fn on_places_the_whole_piece() {
    let g = ((node("a", Add(1.0)) >> node("b", Add(1.0))).on(Device::Cuda(0)))
        .checked()
        .unwrap();

    assert_eq!(device_of(&g, "a"), Some(&Device::Cuda(0)));
    assert_eq!(device_of(&g, "b"), Some(&Device::Cuda(0)));
}

#[test]
fn the_innermost_one_wins() {
    let g = ((node("a", Add(1.0)).on(Device::Cuda(0)) >> node("b", Add(1.0))).on(Device::Meta))
        .checked()
        .unwrap();

    assert_eq!(device_of(&g, "a"), Some(&Device::Cuda(0)));
    assert_eq!(device_of(&g, "b"), Some(&Device::Meta));
}

#[test]
fn each_branch_in_its_own_place() {
    let g = (node("source", Add(1.0))
        >> (node("left", Add(1.0)).on(Device::Cuda(0)) | node("right", Add(1.0)).on(Device::Cpu)))
    .checked()
    .unwrap();

    assert_eq!(device_of(&g, "left"), Some(&Device::Cuda(0)));
    assert_eq!(device_of(&g, "right"), Some(&Device::Cpu));
    assert_eq!(device_of(&g, "source"), None, "nobody placed it");
}

#[test]
fn what_is_not_placed_stays_unplaced() {
    let g = (node("a", Add(1.0)) >> node("b", Add(1.0)))
        .checked()
        .unwrap();
    assert!(g.entries().all(|e| e.device.is_none() && e.host.is_none()));
}

#[test]
fn placing_does_not_change_the_plan() {
    // It is true by construction — `compile` does not look at where anything
    // runs — and it is written down so it shows the day someone puts it in the
    // plan.
    let expression = || {
        node("source", Add(1.0))
            >> (node("left", Add(1.0)) | node("right", Add(1.0)))
            >> node("join", Add(1.0))
    };

    let plain = expression().checked().unwrap();
    let placed = expression().on(Device::Cuda(0)).checked().unwrap();

    assert_eq!(
        placed.entries().filter(|e| e.device.is_some()).count(),
        4,
        "all four have a place"
    );
    assert_eq!(compile(&plain).unwrap(), compile(&placed).unwrap());
}

#[test]
fn placing_touches_nothing_structural() {
    // This used to read `assert_eq!(g, g_placed)`, on the premise that a
    // `Graph` was topology only. It is not any more — the device is a field of
    // the node — so what is asserted is the half that premise was there to
    // protect: placing adds no node, no edge and no direction.
    let plain = (node("a", Add(1.0)) >> node("b", Add(1.0)))
        .checked()
        .unwrap();
    let placed = ((node("a", Add(1.0)) >> node("b", Add(1.0))).on(Device::Cuda(0)))
        .checked()
        .unwrap();

    assert_eq!(
        plain.nodes().collect::<Vec<_>>(),
        placed.nodes().collect::<Vec<_>>()
    );
    assert_eq!(
        plain.edges().collect::<Vec<_>>(),
        placed.edges().collect::<Vec<_>>()
    );
}

#[test]
fn a_node_can_go_to_a_host() {
    let mut graph = loose(&["a"]);
    assert_eq!(place_at(&mut graph, "a", Host::new("w1")), None);
    assert_eq!(host_of(&graph, "a"), Some(&Host::new("w1")));
}

#[test]
fn sending_it_again_returns_where_it_was() {
    let mut graph = loose(&["a"]);
    place_at(&mut graph, "a", Host::new("w1"));
    assert_eq!(
        place_at(&mut graph, "a", Host::new("w2")),
        Some(Host::new("w1"))
    );
}

#[test]
fn the_two_halves_do_not_shadow_each_other() {
    // What lets them be written in any order, and the reason they are two
    // fields and not a pair.
    let mut graph = loose(&["a"]);
    place(&mut graph, "a", Device::Cuda(0));
    place_at(&mut graph, "a", Host::new("w1"));

    assert_eq!(device_of(&graph, "a"), Some(&Device::Cuda(0)));
    assert_eq!(host_of(&graph, "a"), Some(&Host::new("w1")));
    assert_eq!(graph.len(), 1, "it is one node, not two");
}

#[test]
fn the_hosts_it_names_come_back_once_each() {
    // A host named by three nodes is one rendezvous, not three.
    let mut graph = loose(&["a", "b", "c"]);
    place_at(&mut graph, "a", Host::new("w1"));
    place_at(&mut graph, "b", Host::new("w1"));
    place_at(&mut graph, "c", Host::new("w2"));

    assert_eq!(graph.hosts(), vec![&Host::new("w1"), &Host::new("w2")]);
}

#[test]
fn a_graph_that_sends_nothing_away_names_no_hosts() {
    let mut graph = loose(&["a"]);
    place(&mut graph, "a", Device::Cuda(0));

    assert!(graph.hosts().is_empty(), "a device is not a machine");
    assert!(graph.is_local());
}

#[test]
fn the_order_does_not_depend_on_the_order_they_were_placed_in() {
    // Not tidiness: without sorting, the order rendezvous are asked for
    // changes between two runs of the same graph.
    let mut one = loose(&["a", "b", "c"]);
    for (id, host) in [("a", "w3"), ("b", "w1"), ("c", "w2")] {
        place_at(&mut one, id, Host::new(host));
    }
    let mut other = loose(&["c", "a", "b"]);
    for (id, host) in [("c", "w2"), ("a", "w3"), ("b", "w1")] {
        place_at(&mut other, id, Host::new(host));
    }

    assert_eq!(one.hosts(), other.hosts());
    assert_eq!(
        one.hosts(),
        vec![&Host::new("w1"), &Host::new("w2"), &Host::new("w3")]
    );
}

#[test]
fn moving_a_node_elsewhere_leaves_no_ghost_behind() {
    // Sending it again replaces, so the host it left has to stop being named —
    // a client would otherwise ask a broker for a rendezvous nothing needs.
    let mut graph = loose(&["a"]);
    place_at(&mut graph, "a", Host::new("w1"));
    place_at(&mut graph, "a", Host::new("w2"));

    assert_eq!(graph.hosts(), vec![&Host::new("w2")]);
}

#[test]
fn having_a_host_does_not_require_a_device_or_the_other_way_round() {
    let mut graph = loose(&["host_only", "device_only"]);
    place_at(&mut graph, "host_only", Host::new("w1"));
    place(&mut graph, "device_only", Device::Cpu);

    assert_eq!(device_of(&graph, "host_only"), None);
    assert_eq!(host_of(&graph, "device_only"), None);
    assert_eq!(graph.len(), 2);
}

#[test]
fn without_hosts_the_graph_is_local() {
    // It is what allows skipping `distribute` entirely without walking the plan.
    let mut graph = loose(&["a"]);
    assert!(graph.is_local());

    place(&mut graph, "a", Device::Cuda(0));
    assert!(graph.is_local(), "a device sends nobody away");

    place_at(&mut graph, "a", Host::new("w1"));
    assert!(!graph.is_local());
}

#[test]
fn at_sends_the_whole_piece() {
    let g = ((node("a", Add(1.0)) >> node("b", Add(1.0))).at("w1"))
        .checked()
        .unwrap();

    assert_eq!(host_of(&g, "a"), Some(&Host::new("w1")));
    assert_eq!(host_of(&g, "b"), Some(&Host::new("w1")));
}

#[test]
fn with_hosts_the_innermost_one_wins_too() {
    let g = ((node("a", Add(1.0)).at("w1") >> node("b", Add(1.0))).at("w2"))
        .checked()
        .unwrap();

    assert_eq!(host_of(&g, "a"), Some(&Host::new("w1")));
    assert_eq!(host_of(&g, "b"), Some(&Host::new("w2")));
}

#[test]
fn an_inner_device_does_not_stop_the_outer_host_from_arriving() {
    // The counterexample that split the list in two: with one, `.at` would have
    // skipped `a` for already having a place, and it would have ended up
    // without a host for having asked for a GPU.
    let g = ((node("a", Add(1.0)).on(Device::Cuda(0)) >> node("b", Add(1.0))).at("w1"))
        .checked()
        .unwrap();

    assert_eq!(device_of(&g, "a"), Some(&Device::Cuda(0)));
    assert_eq!(host_of(&g, "a"), Some(&Host::new("w1")));
    assert_eq!(host_of(&g, "b"), Some(&Host::new("w1")));
    assert_eq!(device_of(&g, "b"), None, "nobody gave it a device");
}

#[test]
fn the_order_of_on_and_at_does_not_matter() {
    let first = (node("a", Add(1.0)) >> node("b", Add(1.0)))
        .on(Device::Cuda(0))
        .at("w1")
        .checked()
        .unwrap();
    let afterwards = (node("a", Add(1.0)) >> node("b", Add(1.0)))
        .at("w1")
        .on(Device::Cuda(0))
        .checked()
        .unwrap();

    assert_eq!(first, afterwards);
}

#[test]
fn each_branch_to_its_own_host() {
    let g = (node("source", Add(1.0))
        >> (node("left", Add(1.0)).at("w1") | node("right", Add(1.0)).at("w2")))
    .checked()
    .unwrap();

    assert_eq!(host_of(&g, "left"), Some(&Host::new("w1")));
    assert_eq!(host_of(&g, "right"), Some(&Host::new("w2")));
    assert_eq!(host_of(&g, "source"), None, "nobody sent the source away");
}

#[test]
fn sending_away_changes_neither_the_topology_nor_what_compile_produces() {
    // As for devices: `compile` sees none of this. What changes is what comes
    // out of `distribute`, tested in `plan.rs`.
    let plain = (node("a", Add(1.0)) >> node("b", Add(1.0)))
        .checked()
        .unwrap();
    let away = ((node("a", Add(1.0)) >> node("b", Add(1.0))).at("w1"))
        .checked()
        .unwrap();

    assert_eq!(
        plain.edges().collect::<Vec<_>>(),
        away.edges().collect::<Vec<_>>()
    );
    assert!(!away.is_local());
    assert_eq!(compile(&plain).unwrap(), compile(&away).unwrap());
}
