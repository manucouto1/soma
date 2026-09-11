//! One host, reached through a broker, standing in the engine's hole.
//!
//! The accounting tests pin rules with no visible effect until something goes
//! wrong; the end-to-end one opens a real wire, which none of the others would.

use somatize_core::{
    Ctx, Executor, Host as CoreHost, Node, NodeError, NodeId, Plan, Transport, Value, compile,
    distribute, node,
};
use somatize_fabric_broker::{
    Ask, Embedded, Endpoint, Host, Needs, PROTOCOL, Path, Reaching, Reply, Session, SlotId,
};
use somatize_fabric_wire::{Catalog, Serving};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};

struct Add(f64);

somatize_core::somatize!(Add(0));

impl Node for Add {
    fn forward(&self, input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        match input {
            Value::Number(x) => Ok(Value::number(x + self.0)),
            other => Err(NodeError::new(format!(
                "Add needs a number, it was given {}",
                other.type_name()
            ))),
        }
    }
}

/// A broker that writes down what it was asked: the only way to see nothing happen.
fn noting(listing: Vec<(Host, Path)>) -> (Arc<Session>, Arc<Mutex<Vec<Ask>>>) {
    let heard = Arc::new(Mutex::new(Vec::new()));
    let noted = Arc::clone(&heard);
    let broker = Embedded::served_by(move |ask| {
        noted.lock().unwrap().push(ask.clone());
        match &ask {
            Ask::Hello { protocol, .. } => Reply::to_greeting(*protocol),
            Ask::Reach { host, .. } => match listing.iter().find(|(known, _)| known == host) {
                Some((_, path)) => Reply::Met {
                    path: path.clone(),
                    good_for: None,
                },
                None => Reply::Unreachable(format!("`{host}` is not listed")),
            },
            Ask::Done { .. } => Reply::Welcome { protocol: PROTOCOL },
        }
    });
    (Arc::new(Session::with(Arc::new(broker))), heard)
}

fn nowhere() -> Path {
    // A port nothing is on. Reaching it is meant to fail; what matters is *when*.
    Path::Direct {
        endpoint: Endpoint::Address("127.0.0.1:1".into()),
    }
}

/// Carries one node, placed on `host`, through `transport`.
fn run_through(host: &str, transport: &dyn Transport, input: f64) -> Result<Value, String> {
    // The client's `x` adds one. If the answer is anything else, it ran there.
    let mut graph = node("x", Add(1.0)).checked().unwrap();
    graph.entry_mut(&NodeId::from("x")).unwrap().host = Some(CoreHost::new(host));
    let plan = distribute(&compile(&graph).unwrap(), &graph);
    assert!(
        matches!(plan, Plan::Remote { .. }),
        "the point of this test is a slice that leaves"
    );

    Executor::new(&graph)
        .reaching(CoreHost::new(host), transport)
        .run(&plan, Value::number(input))
        .map_err(|why| why.to_string())
}

#[test]
fn building_a_handle_asks_the_broker_nothing() {
    // A branch not taken is a worker not needed, so nothing is asked until dispatch.
    let (session, heard) = noting(vec![(Host::new("w1"), nowhere())]);
    let _reaching = Reaching::new(Arc::clone(&session), Host::new("w1"));

    assert!(
        heard.lock().unwrap().is_empty(),
        "it asked before anybody needed it: {:?}",
        heard.lock().unwrap()
    );
}

#[test]
fn an_unreachable_host_fails_when_it_is_needed_and_not_when_it_is_named() {
    // Deliberate: before a broker, `Worker::at("bad:7000")` failed in the constructor.
    let (session, _heard) = noting(vec![]);
    let reaching = Reaching::new(Arc::clone(&session), Host::new("w1"));

    let why = run_through("w1", &reaching, 0.0).unwrap_err();
    assert!(why.contains("w1"), "it has to name the host: {why}");
    assert!(why.contains("not listed"), "{why}");
}

#[test]
fn a_host_whose_address_nobody_is_on_names_the_host_and_the_address() {
    let (session, _heard) = noting(vec![(Host::new("w1"), nowhere())]);
    let reaching = Reaching::new(Arc::clone(&session), Host::new("w1"));

    let why = run_through("w1", &reaching, 0.0).unwrap_err();
    assert!(why.contains("w1") && why.contains("127.0.0.1:1"), "{why}");
}

#[test]
fn four_hosts_share_one_greeting() {
    // A greeting belongs to the conversation: four would ask the same thing four times.
    let listing: Vec<(Host, Path)> = ["w1", "w2", "w3", "w4"]
        .iter()
        .map(|name| (Host::new(*name), nowhere()))
        .collect();
    let (session, heard) = noting(listing);

    for name in ["w1", "w2", "w3", "w4"] {
        let reaching = Reaching::new(Arc::clone(&session), Host::new(name));
        // Failing to connect is fine: the greeting and rendezvous already happened.
        let _ = run_through(name, &reaching, 0.0);
    }

    let heard = heard.lock().unwrap();
    let hellos = heard
        .iter()
        .filter(|ask| matches!(ask, Ask::Hello { .. }))
        .count();
    let reaches = heard
        .iter()
        .filter(|ask| matches!(ask, Ask::Reach { .. }))
        .count();
    assert_eq!(hellos, 1, "one session, not four: {heard:?}");
    assert_eq!(reaches, 4, "one rendezvous each: {heard:?}");
}

#[test]
fn a_rendezvous_nobody_took_is_not_let_go_of() {
    let (session, heard) = noting(vec![(Host::new("w1"), nowhere())]);
    drop(Reaching::new(Arc::clone(&session), Host::new("w1")));

    assert!(
        !heard
            .lock()
            .unwrap()
            .iter()
            .any(|ask| matches!(ask, Ask::Done { .. })),
        "it released something it never held"
    );
}

#[test]
fn the_paths_the_negotiation_has_not_arrived_for_are_refused_by_name() {
    // In the message from version one: saying so beats failing further down.
    for path in [
        Path::InProcess { slot: SlotId(0) },
        Path::Mount {
            dir: "/mnt/cluster/scratch".into(),
        },
        Path::Relayed {
            session: somatize_fabric_broker::SessionId("s-1".into()),
        },
    ] {
        let (session, _heard) = noting(vec![(Host::new("w1"), path.clone())]);
        let reaching = Reaching::new(Arc::clone(&session), Host::new("w1"));

        let why = run_through("w1", &reaching, 0.0).unwrap_err();
        assert!(
            why.contains("negotiation"),
            "for {path} it should say what is missing: {why}"
        );
    }
}

#[test]
fn a_slice_reaches_a_real_worker_through_the_broker() {
    // Here a wire really opens: a worker on a port, found through the broker.
    let (opened, address) = channel();
    std::thread::Builder::new()
        .name("a-worker".into())
        .spawn(move || {
            let mut catalog = Catalog::new();
            // Adds five where the client's adds one: an answer of 5 ran over there.
            catalog.insert("x", Arc::new(Add(5.0)));
            let _ = Serving::own(&catalog).listen_at("127.0.0.1:0", |addr| {
                let _ = opened.send(addr);
            });
        })
        .unwrap();
    let address = address.recv().expect("the worker never came up");

    let session = Arc::new(Session::with(Arc::new(Embedded::open([(
        Host::new("w1"),
        Path::Direct {
            endpoint: Endpoint::Address(address.to_string()),
        },
    )]))));
    let reaching = Reaching::new(Arc::clone(&session), Host::new("w1"));

    assert_eq!(
        run_through("w1", &reaching, 0.0).unwrap(),
        Value::number(5.0),
        "it ran with the client's catalog instead of the worker's"
    );
}

#[test]
fn the_second_slice_reuses_the_wire_and_does_not_ask_again() {
    let (opened, address) = channel();
    std::thread::Builder::new()
        .name("a-worker".into())
        .spawn(move || {
            let mut catalog = Catalog::new();
            catalog.insert("x", Arc::new(Add(5.0)));
            let _ = Serving::own(&catalog).listen_at("127.0.0.1:0", |addr| {
                let _ = opened.send(addr);
            });
        })
        .unwrap();
    let address = address.recv().expect("the worker never came up");

    let (session, heard) = noting(vec![(
        Host::new("w1"),
        Path::Direct {
            endpoint: Endpoint::Address(address.to_string()),
        },
    )]);
    let reaching = Reaching::new(Arc::clone(&session), Host::new("w1"));

    assert_eq!(
        run_through("w1", &reaching, 0.0).unwrap(),
        Value::number(5.0)
    );
    assert_eq!(
        run_through("w1", &reaching, 1.0).unwrap(),
        Value::number(6.0)
    );

    let heard = heard.lock().unwrap();
    assert_eq!(
        heard
            .iter()
            .filter(|ask| matches!(ask, Ask::Reach { .. }))
            .count(),
        1,
        "the broker was asked twice for a wire it had already given: {heard:?}"
    );
}

#[test]
fn letting_the_handle_go_lets_the_rendezvous_go() {
    let (opened, address) = channel();
    std::thread::Builder::new()
        .name("a-worker".into())
        .spawn(move || {
            let mut catalog = Catalog::new();
            catalog.insert("x", Arc::new(Add(5.0)));
            let _ = Serving::own(&catalog).listen_at("127.0.0.1:0", |addr| {
                let _ = opened.send(addr);
            });
        })
        .unwrap();
    let address = address.recv().expect("the worker never came up");

    let (session, heard) = noting(vec![(
        Host::new("w1"),
        Path::Direct {
            endpoint: Endpoint::Address(address.to_string()),
        },
    )]);
    let reaching = Reaching::new(Arc::clone(&session), Host::new("w1"));
    run_through("w1", &reaching, 0.0).unwrap();
    drop(reaching);

    // One errand queue, one thread: any answer means the `Done` is through. A barrier.
    let _ = session.find(&Host::new("a name nobody listed"));

    assert!(
        heard
            .lock()
            .unwrap()
            .iter()
            .any(|ask| matches!(ask, Ask::Done { host } if host.as_str() == "w1")),
        "a rendezvous that was taken has to be let go of without the client \
         remembering to"
    );
}

#[test]
fn needs_is_empty_and_travels_anyway() {
    // On the wire from version one so `Reach` does not change shape when it fills.
    let (session, heard) = noting(vec![(Host::new("w1"), nowhere())]);
    let reaching = Reaching::new(Arc::clone(&session), Host::new("w1"));
    let _ = run_through("w1", &reaching, 0.0);

    assert!(
        heard
            .lock()
            .unwrap()
            .iter()
            .any(|ask| matches!(ask, Ask::Reach { needs, .. } if *needs == Needs::default())),
        "the rendezvous did not carry a `Needs`"
    );
}

/// A worker standing on a port of this machine, and the address it took.
fn a_worker_standing() -> String {
    let (opened, address) = channel();
    std::thread::Builder::new()
        .name("a-worker".into())
        .spawn(move || {
            let mut catalog = Catalog::new();
            catalog.insert("x", Arc::new(Add(5.0)));
            let _ = Serving::own(&catalog).listen_at("127.0.0.1:0", |addr| {
                let _ = opened.send(addr);
            });
        })
        .unwrap();
    address
        .recv()
        .expect("the worker never came up")
        .to_string()
}

#[test]
fn two_hosts_at_one_address_share_one_wire() {
    // A worker has one catalog: named twice and provisioned twice, only the second lives.
    let addr = a_worker_standing();
    let at_it = Path::Direct {
        endpoint: Endpoint::Address(addr),
    };
    let (session, heard) = noting(vec![
        (Host::new("left"), at_it.clone()),
        (Host::new("right"), at_it),
    ]);

    let left = session.wire(&Host::new("left"), None).unwrap();
    let right = session.wire(&Host::new("right"), None).unwrap();

    assert!(
        Arc::ptr_eq(&left, &right),
        "two names for one place opened two wires, so one catalog would have \
         replaced the other"
    );
    // Two rendezvous for two names, one wire because they are one place.
    assert_eq!(
        heard
            .lock()
            .unwrap()
            .iter()
            .filter(|ask| matches!(ask, Ask::Reach { .. }))
            .count(),
        2
    );
}

#[test]
fn two_hosts_with_the_same_command_are_two_processes() {
    // Two hosts from identical `argv` are two workers: a command is a thing to run.
    // `cat` leaves when its stdin closes, which is what the wire's `Drop` does.
    let argv = vec!["cat".to_string()];
    let same = Path::Direct {
        endpoint: Endpoint::Command(argv),
    };
    let (session, _heard) = noting(vec![
        (Host::new("one"), same.clone()),
        (Host::new("two"), same),
    ]);

    let one = session.wire(&Host::new("one"), None).unwrap();
    let two = session.wire(&Host::new("two"), None).unwrap();

    assert!(
        !Arc::ptr_eq(&one, &two),
        "the same command was run once and shared, where it has to be run twice"
    );
}

#[test]
fn a_host_is_asked_about_once_however_many_times_it_is_wanted() {
    // Packing resolves every host and the run resolves them again: one question.
    let (session, heard) = noting(vec![(Host::new("w1"), nowhere())]);

    let first = session.find(&Host::new("w1")).unwrap();
    let again = session.find(&Host::new("w1")).unwrap();
    let reaching = Reaching::new(Arc::clone(&session), Host::new("w1"));
    let _ = run_through("w1", &reaching, 0.0);

    assert_eq!(first, again);
    assert_eq!(
        heard
            .lock()
            .unwrap()
            .iter()
            .filter(|ask| matches!(ask, Ask::Reach { .. }))
            .count(),
        1,
        "the same host was asked about more than once in one session"
    );
}
