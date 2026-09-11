//! What the two sides say, put into bytes and taken out again.
//!
//! With no processes in the way: if the round trip does not give the same thing,
//! you do not need a worker to find out. What does need testing here and nowhere
//! else is what **does not** cross.

use somatize_core::{
    Cached, Checked, Device, Frozen, Graph, Host, Key, Keys, NodeId, Outcome, Plan, Value,
};
use somatize_fabric_wire::{Answer, Label, MessageError, Request};
use std::sync::Arc;

fn work(input: Value) -> Request {
    Request::Work {
        plan: Plan::Empty,
        input,
        known: Vec::new(),
        keys: Vec::new(),
        slice: Graph::new(),
    }
}

/// A graph of loose nodes with an implementation each, to say things about.
fn loose(ids: &[&str]) -> Graph<Checked> {
    let mut graph = Graph::new();
    for id in ids {
        graph
            .add(*id, Arc::new(crate::doubles::Add(1.0)), "Add")
            .unwrap();
    }
    graph
}

fn write(graph: &mut Graph<Checked>, id: &str, what: impl FnOnce(&mut somatize_core::NodeEntry)) {
    what(
        graph
            .entry_mut(&NodeId::from(id))
            .expect("a node of this graph"),
    );
}

/// The message in bytes, or why it could not be. A helper so the tests read the
/// same as before the operations moved onto the types.
fn bytes_of(request: &Request) -> Result<Vec<u8>, MessageError> {
    request.to_bytes()
}

/// The same for the other side's.
fn bytes_of_answer(answer: &Answer) -> Result<Vec<u8>, MessageError> {
    answer.to_bytes()
}

fn round_trip(request: Request) {
    let bytes = bytes_of(&request).unwrap();
    assert_eq!(Request::from_bytes(&bytes).unwrap(), request);
}

#[test]
fn the_values_go_and_come_back_equal() {
    for value in [
        Value::Null,
        Value::number(-0.5),
        Value::text("hello, ñandú"),
        Value::Bytes(std::sync::Arc::new(vec![0, 255, 7])),
        Value::list(vec![Value::number(1.0), Value::text("two")]),
        Value::map(vec![
            ("a".to_string(), Value::number(1.0)),
            ("b".to_string(), Value::Null),
        ]),
    ] {
        round_trip(work(value));
    }
}

#[test]
fn a_nested_value_keeps_its_shape() {
    round_trip(work(Value::list(vec![Value::map(vec![(
        "inside".to_string(),
        Value::list(vec![Value::number(1.0)]),
    )])])));
}

#[test]
fn a_map_keeps_its_order() {
    // It is the reason `Value::Map` is a list of pairs and not a `HashMap`, and
    // this is where not being one would be paid for: the two sides of the wire
    // are two processes, and a `HashMap` iterates differently in each.
    let order = vec![
        ("z".to_string(), Value::number(1.0)),
        ("a".to_string(), Value::number(2.0)),
        ("m".to_string(), Value::number(3.0)),
    ];
    let bytes = bytes_of(&work(Value::map(order.clone()))).unwrap();
    let Request::Work { input, .. } = Request::from_bytes(&bytes).unwrap() else {
        panic!("not a work message")
    };

    let Value::Map(pairs) = &input else {
        panic!("not a map")
    };
    assert_eq!(
        pairs.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
        ["z", "a", "m"]
    );
}

#[test]
fn the_plans_go_and_come_back_equal() {
    round_trip(Request::Work {
        plan: Plan::Sequence(vec![
            Plan::Execute {
                node: "a".into(),
                from: Vec::new(),
            },
            Plan::Wave(vec![
                Plan::Execute {
                    node: "b".into(),
                    from: vec!["a".into()],
                },
                Plan::Remote {
                    host: Host::new("other"),
                    inner: Box::new(Plan::Execute {
                        node: "c".into(),
                        from: vec!["a".into(), "b".into()],
                    }),
                },
            ]),
            Plan::Empty,
        ]),
        input: Value::Null,
        known: Vec::new(),
        keys: Vec::new(),
        slice: Graph::new(),
    });
}

#[test]
fn what_was_already_produced_travels_with_its_id() {
    round_trip(Request::Work {
        plan: Plan::Empty,
        input: Value::Null,
        known: vec![
            (NodeId::from("a"), Value::number(1.0)),
            (NodeId::from("b"), Value::text("two")),
        ],
        keys: Vec::new(),
        slice: Graph::new(),
    });
}

#[test]
fn where_a_node_runs_crosses_the_wire() {
    let mut slice = loose(&["a"]);
    write(&mut slice, "a", |e| e.device = Some(Device::Cuda(3)));

    let bytes = bytes_of(&Request::Work {
        plan: Plan::Execute {
            node: "a".into(),
            from: Vec::new(),
        },
        input: Value::Null,
        known: Vec::new(),
        keys: Vec::new(),
        slice,
    })
    .unwrap();

    let Request::Work { slice, .. } = Request::from_bytes(&bytes).unwrap() else {
        panic!("not a work message")
    };
    assert_eq!(
        slice.entry(&"a".into()).unwrap().device,
        Some(Device::Cuda(3))
    );
}

#[test]
fn only_the_nodes_that_travel_are_cut_out_to_be_sent() {
    // Sending the whole graph would put on the wire where nodes that do not
    // even exist there run. The cut is no longer the protocol's — a message
    // serializes the slice it is handed — so it is asked of `slice`, which is
    // what the transport calls before building the message.
    let mut graph = loose(&["a", "stays"]);
    write(&mut graph, "a", |e| e.device = Some(Device::Cpu));
    write(&mut graph, "stays", |e| e.device = Some(Device::Cuda(0)));

    let plan = Plan::Execute {
        node: "a".into(),
        from: Vec::new(),
    };
    let slice = graph.slice(plan.steps().map(|step| step.node));

    let bytes = bytes_of(&Request::Work {
        plan,
        input: Value::Null,
        known: Vec::new(),
        keys: Vec::new(),
        slice,
    })
    .unwrap();

    let Request::Work { slice, .. } = Request::from_bytes(&bytes).unwrap() else {
        panic!("not a work message")
    };
    assert_eq!(slice.entry(&"a".into()).unwrap().device, Some(Device::Cpu));
    assert!(slice.entry(&"stays".into()).is_none());
    assert_eq!(slice.len(), 1);
}

#[test]
fn the_names_of_what_it_reads_cross_the_wire() {
    // Without them the slice over there can name nothing it produces, and the
    // cache stops at the process boundary.
    let bytes = bytes_of(&Request::Work {
        plan: Plan::Empty,
        input: Value::Null,
        known: vec![(NodeId::from("a"), Value::number(1.0))],
        keys: vec![(NodeId::from("a"), Keys::One(Key::new("sha256:abc")))],
        slice: Graph::new(),
    })
    .unwrap();

    let Request::Work { keys, .. } = Request::from_bytes(&bytes).unwrap() else {
        panic!("not a work message")
    };
    assert_eq!(
        keys,
        [(NodeId::from("a"), Keys::One(Key::new("sha256:abc")))]
    );
}

#[test]
fn only_what_is_remembered_of_the_nodes_that_travel_is_sent() {
    // The same rule as where they run, and for the same reason: what is
    // remembered of a node that does not exist over there is nobody's business
    // over there.
    let mut graph = loose(&["a", "stays"]);
    write(&mut graph, "a", |e| {
        e.identity = Some("Encoder".into());
        e.frozen = Some(Frozen {
            state: Some("sha256:weights".into()),
        });
        e.cached = Some(Cached {
            salt: Some("a100-fp16".into()),
        });
        e.fingerprint = Some("v1".into());
    });
    write(&mut graph, "stays", |e| {
        e.identity = Some("Head".into());
        e.cached = Some(Cached::default());
    });

    let plan = Plan::Execute {
        node: "a".into(),
        from: Vec::new(),
    };
    let slice = graph.slice(plan.steps().map(|step| step.node));

    let bytes = bytes_of(&Request::Work {
        plan,
        input: Value::Null,
        known: Vec::new(),
        keys: Vec::new(),
        slice,
    })
    .unwrap();

    let Request::Work { slice, .. } = Request::from_bytes(&bytes).unwrap() else {
        panic!("not a work message")
    };
    let a = slice.entry(&"a".into()).unwrap();
    assert_eq!(a.identity.as_deref(), Some("Encoder"));
    assert_eq!(a.state(), Some("sha256:weights"));
    assert_eq!(a.salt(), Some("a100-fp16"));
    assert_eq!(a.fingerprint.as_deref(), Some("v1"));
    assert!(slice.entry(&"stays".into()).is_none());
    assert_eq!(slice.len(), 1);
}

#[test]
fn everything_remembered_of_a_node_that_travels_arrives_with_it() {
    // The companion of the one above, and the one that does not go stale: it
    // names no field. A slice is a graph, and a graph that crosses has to come
    // back equal to the one that left, so a seventh thing to remember fails
    // here instead of quietly ceasing to be true on the far side — which is how
    // `declaration` was lost, and with it the half of a key that tells
    // `Embed(512)` from `Embed(64)`.
    //
    // It is stronger than it was: `serde` now writes every field of an entry,
    // so nothing is enumerated by hand anywhere for this to be checked against.
    let mut slice = loose(&["a"]);
    write(&mut slice, "a", |e| {
        e.identity = Some("Embed".into());
        e.declaration = Some("Embed(dim=512)".into());
        e.device = Some(Device::Cuda(0));
        e.frozen = Some(Frozen {
            state: Some("sha256:weights".into()),
        });
        e.cached = Some(Cached {
            salt: Some("a100-fp16".into()),
        });
        e.mapped = true;
        e.fingerprint = Some("v1".into());
    });

    let bytes = bytes_of(&Request::Work {
        plan: Plan::Execute {
            node: "a".into(),
            from: Vec::new(),
        },
        input: Value::Null,
        known: Vec::new(),
        keys: Vec::new(),
        slice: slice.clone(),
    })
    .unwrap();

    let Request::Work { slice: arrived, .. } = Request::from_bytes(&bytes).unwrap() else {
        panic!("not a work message")
    };
    assert_eq!(arrived, slice);
}

#[test]
fn the_host_does_not_travel_with_the_slice() {
    // What goes over the wire is the device. The host has already been used: it
    // is what decided this slice would travel, and over there it means nothing.
    // Stripping it is `detached`, which the transport calls on the way out —
    // and it is the reason the far side does not read its own work as somebody
    // else's.
    let mut slice = loose(&["a"]);
    write(&mut slice, "a", |e| {
        e.host = Some(Host::new("worker1"));
        e.device = Some(Device::Cuda(1));
    });

    let bytes = bytes_of(&Request::Work {
        plan: Plan::Execute {
            node: "a".into(),
            from: Vec::new(),
        },
        input: Value::Null,
        known: Vec::new(),
        keys: Vec::new(),
        slice: slice.detached(),
    })
    .unwrap();

    let Request::Work { slice, .. } = Request::from_bytes(&bytes).unwrap() else {
        panic!("not a work message")
    };
    assert!(slice.is_local());
    assert_eq!(
        slice.entry(&"a".into()).unwrap().device,
        Some(Device::Cuda(1)),
        "the device is the half that does travel"
    );
}

#[test]
fn a_greeting_without_an_artifact_goes_and_comes_back() {
    round_trip(Request::Hello {
        runtime: "rust".into(),
        offering: None,
    });
}

#[test]
fn a_greeting_announces_the_artifact_without_carrying_it() {
    // What makes the `have`/`want` cheap: the name is forty bytes and the
    // catalog can be megabytes.
    let hello = Request::Hello {
        runtime: "cpython-3.13/cloudpickle-3.1".into(),
        offering: Some(Label {
            kind: "pickle".into(),
            id: "sha256:abc".into(),
        }),
    };
    let bytes = bytes_of(&hello).unwrap();

    assert!(
        bytes.len() < 80,
        "the greeting weighs {} bytes",
        bytes.len()
    );
    round_trip(hello);
}

#[test]
fn the_artifact_travels_in_its_own_message() {
    round_trip(Request::Provision {
        bytes: vec![0, 1, 2, 255],
    });
}

#[test]
fn an_artifacts_bytes_are_not_looked_at() {
    // The asymmetry with `Opaque`: an artifact is a pile of bytes opaque by
    // design, and here they pass through as they are. Garbage included.
    round_trip(Request::Provision {
        bytes: vec![0xff; 1000],
    });
}

#[test]
fn the_answers_go_and_come_back_equal() {
    for answer in [
        Answer::Ready,
        Answer::Send,
        Answer::Refused("I do not like you".into()),
        Answer::Failed("node `broken` failed".into()),
        Answer::Done(Outcome {
            last: Value::number(42.0),
            produced: vec![
                (NodeId::from("a"), Value::number(1.0)),
                (NodeId::from("b"), Value::number(42.0)),
            ],
            keys: vec![(NodeId::from("a"), Keys::One(Key::new("sha256:abc")))],
        }),
    ] {
        let bytes = bytes_of_answer(&answer).unwrap();
        assert_eq!(Answer::from_bytes(&bytes).unwrap(), answer);
    }
}

#[test]
fn an_opaque_does_not_fit_on_the_wire() {
    let broken = bytes_of(&work(Value::opaque(7u32))).unwrap_err();

    assert_eq!(broken, MessageError::Opaque);
    assert!(
        broken.to_string().contains("only exists"),
        "the message has to say why, not just no: {broken}"
    );
}

#[test]
fn an_opaque_hidden_inside_a_list_does_not_either() {
    // The one that would slip through if the check were on the top-level value's
    // type and not on each one.
    assert_eq!(
        bytes_of(&work(Value::list(vec![
            Value::number(1.0),
            Value::opaque(7u32)
        ])))
        .unwrap_err(),
        MessageError::Opaque
    );
}

#[test]
fn an_opaque_inside_what_was_already_produced_does_not_either() {
    assert_eq!(
        bytes_of(&Request::Work {
            plan: Plan::Empty,
            input: Value::Null,
            known: vec![(NodeId::from("a"), Value::opaque(7u32))],
            keys: Vec::new(),
            slice: Graph::new(),
        })
        .unwrap_err(),
        MessageError::Opaque
    );
}

#[test]
fn an_opaque_does_not_come_back_either() {
    // The other direction: what was produced there and cannot come back.
    assert_eq!(
        bytes_of_answer(&Answer::Done(Outcome {
            last: Value::opaque(7u32),
            produced: Vec::new(),
            keys: Vec::new(),
        }))
        .unwrap_err(),
        MessageError::Opaque
    );
}

#[test]
fn half_the_bytes_are_not_read_halfway() {
    let bytes = bytes_of(&work(Value::text("something fairly long"))).unwrap();

    assert!(matches!(
        Request::from_bytes(&bytes[..bytes.len() - 3]).unwrap_err(),
        MessageError::Malformed(_)
    ));
}

#[test]
fn leftover_bytes_are_as_suspicious_as_missing_ones() {
    // No format checks this for you — measured on all three that were
    // considered — so the codec checks it, and the count is in the message.
    let mut bytes = bytes_of(&work(Value::Null)).unwrap();
    bytes.push(0);

    let said = Request::from_bytes(&bytes).unwrap_err().to_string();
    assert!(said.contains("1 bytes left over"), "{said}");
}

#[test]
fn bytes_that_are_not_a_message_are_reported() {
    assert!(matches!(
        Request::from_bytes(&[99, 99, 99]).unwrap_err(),
        MessageError::Malformed(_)
    ));
    assert!(matches!(
        Answer::from_bytes(&[99, 99, 99]).unwrap_err(),
        MessageError::Malformed(_)
    ));
}

/// A value the way it was written down before bytes were asked for by name.
///
/// The same variants in the same order, so the same encoding — except `Bytes`,
/// which here has no `serialize_bytes` behind it and so goes out as serde's
/// default for a slice: **a sequence, one element per byte**. That is what a
/// store filled last week has in it.
#[derive(serde::Serialize)]
enum Older<'a> {
    #[allow(dead_code)]
    Null,
    #[allow(dead_code)]
    Number(f64),
    #[allow(dead_code)]
    Text(&'a str),
    Bytes(&'a [u8]),
    #[allow(dead_code)]
    List(Vec<Older<'a>>),
    #[allow(dead_code)]
    Map(Vec<(&'a str, Older<'a>)>),
}

#[test]
fn bytes_written_as_a_list_of_numbers_are_still_read_as_bytes() {
    // A store outlives every binary that wrote into it, so the day the encoding
    // gets narrower is the day reading has to take both.
    let old = rmp_serde::to_vec(&Older::Bytes(b"a tensor, once")).expect("it writes");

    let read: Value = rmp_serde::from_slice(&old).expect("and it still reads");

    assert_eq!(
        read,
        Value::Bytes(std::sync::Arc::new(b"a tensor, once".to_vec()))
    );
}

#[test]
fn and_what_is_written_now_is_the_size_of_the_data_and_not_twice_it() {
    // The size is the visible half. The invisible half — an element of work per
    // byte, at each end — is the one that cost the time, and it does not fit in
    // an assert. Bytes over 127 on purpose: those are the ones msgpack spends
    // two bytes on as numbers, and a tensor's bytes are uniformly spread.
    const RAW: usize = 1024;
    let value = Value::Bytes(std::sync::Arc::new(vec![200u8; RAW]));

    let now = rmp_serde::to_vec(&value).expect("it writes");
    let then = rmp_serde::to_vec(&Older::Bytes(&[200u8; RAW])).expect("it writes");

    assert!(
        now.len() < RAW + 32,
        "now: {} bytes for {RAW} of data",
        now.len()
    );
    assert!(
        then.len() > 2 * RAW,
        "then: {} bytes for {RAW} of data",
        then.len()
    );
}

#[test]
fn what_maps_still_maps_on_the_other_side() {
    // A node that maps over its items and is not said to over there goes on
    // answering the same thing while its cache quietly loses the grain it was
    // asked for. Nothing catches that but a test that crosses.
    let mut graph = loose(&["embed", "elsewhere"]);
    for id in ["embed", "elsewhere"] {
        write(&mut graph, id, |e| {
            e.identity = Some("Embed".into());
            e.mapped = true;
        });
    }

    let plan = Plan::Execute {
        node: "embed".into(),
        from: Vec::new(),
    };
    let slice = graph.slice(plan.steps().map(|step| step.node));

    let bytes = bytes_of(&Request::Work {
        plan,
        input: Value::Null,
        known: Vec::new(),
        keys: Vec::new(),
        slice,
    })
    .unwrap();

    let Request::Work { slice, .. } = Request::from_bytes(&bytes).unwrap() else {
        panic!("not a work message")
    };
    assert!(slice.entry(&NodeId::from("embed")).unwrap().mapped);
    assert!(
        slice.entry(&NodeId::from("elsewhere")).is_none(),
        "what is remembered of a node that is not in this plan does not travel"
    );
}
