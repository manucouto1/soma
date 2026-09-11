//! What a machine says about itself, and what it says when it cannot measure.

use somatize_core::Fact;
use somatize_fabric_wire::Machine;
use std::time::Duration;

fn said(machine: &Machine) -> (String, std::collections::HashMap<String, String>) {
    let fact = machine.said();
    let (kind, pairs) = fact.flattened();
    (kind.to_string(), pairs.into_iter().collect())
}

#[test]
fn a_reading_crosses_as_a_flat_fact_and_not_as_a_variant_of_its_own() {
    // The core never learns what a load average is: `(kind, pairs)` inside `Fact::Said`.
    let one = Machine {
        up: Duration::from_micros(1234),
        busy: Some(0.25),
        cores: Some(8),
        memory: Some(0.5),
        served: 3,
        id: "box-7".into(),
    };

    let fact = one.said();

    assert!(matches!(&fact, Fact::Said { kind, .. } if kind == "machine"));
    let (kind, pairs) = said(&one);
    assert_eq!(kind, "machine");
    assert_eq!(pairs["up_us"], "1234");
    assert_eq!(pairs["served"], "3");
    assert_eq!(pairs["cores"], "8");
    assert_eq!(
        pairs["id"], "box-7",
        "what the machine calls itself, not what the graph does"
    );
}

#[test]
fn a_machine_is_filed_under_what_it_calls_itself() {
    // `w1` is the client's word and there is no client when idle, so a reading is
    // filed under what the worker knows; a reader joins the two by the same `id`.
    use somatize_fabric_wire::filed;

    assert_eq!(filed("box-7"), "machine/box-7");
    assert_ne!(
        Machine::here(Duration::ZERO, 0).id,
        "",
        "a machine always knows something to call itself"
    );
}

#[test]
fn two_workers_on_one_box_are_two_machines() {
    // Under the hostname alone, a fleet of two would read as a fleet of one.
    let one = Machine::here(Duration::ZERO, 0).id;

    assert!(one.ends_with(&format!("-{}", std::process::id())), "{one}");
}

#[test]
fn what_nobody_measured_is_absent_and_not_zero() {
    // A kernel that does not say its load has not said its load is nothing.
    let (_, pairs) = said(&Machine {
        up: Duration::from_micros(5),
        served: 1,
        ..Machine::default()
    });

    assert!(!pairs.contains_key("busy"), "{pairs:?}");
    assert!(!pairs.contains_key("memory"), "{pairs:?}");
    assert!(!pairs.contains_key("cores"), "{pairs:?}");
    assert_eq!(pairs["up_us"], "5");
}

#[test]
fn a_reading_of_this_machine_says_how_long_it_has_been_up_wherever_it_runs() {
    // Uptime and served need no kernel; the rest is `/proc` and is silent without it.
    let one = Machine::here(Duration::from_secs(7), 42);

    assert_eq!(one.up, Duration::from_secs(7));
    assert_eq!(one.served, 42);
    if let Some(busy) = one.busy {
        assert!(busy >= 0.0, "a run queue is not negative");
    }
    if let Some(memory) = one.memory {
        assert!(
            (0.0..=1.0).contains(&memory),
            "a fraction of memory is a fraction"
        );
    }
}

#[test]
fn nothing_in_it_is_a_judgement() {
    // No bound and no word for bad: whether 0.9 is trouble is an opinion, and those
    // live in `health/` against a record already written.
    let (_, pairs) = said(&Machine {
        up: Duration::from_secs(1),
        busy: Some(9.0),
        cores: Some(1),
        memory: Some(0.99),
        served: 1,
        id: "box-7".into(),
    });

    assert_eq!(pairs["busy"], "9.0000");
    assert!(
        !pairs
            .keys()
            .any(|one| one.contains("healthy") || one.contains("flag"))
    );
}

#[test]
fn a_reading_written_down_comes_back_the_same_reading() {
    let said = Machine {
        up: Duration::from_secs(3_600),
        busy: Some(0.4213),
        cores: Some(8),
        memory: Some(0.6187),
        served: 1_284,
        id: "node3-4127".into(),
    };

    let (_, pairs) = said.said().flattened();

    // `said` writes four decimals, so demanding the fifth back asks for another format.
    let back = Machine::read(&pairs);
    assert_eq!(back.up, said.up);
    assert_eq!(back.cores, said.cores);
    assert_eq!(back.served, said.served);
    assert_eq!(back.id, said.id);
    assert!(
        (back.busy.unwrap() - 0.4213).abs() < 1e-9,
        "{:?}",
        back.busy
    );
    assert!(
        (back.memory.unwrap() - 0.6187).abs() < 1e-9,
        "{:?}",
        back.memory
    );
}

#[test]
fn what_nobody_measured_reads_back_as_nobody_measured() {
    // A kernel with no `/proc` is not a machine that is idle, and a reader must tell.
    let bare = Machine {
        up: Duration::from_secs(60),
        served: 3,
        id: "laptop-91".into(),
        ..Machine::default()
    };

    let (_, pairs) = bare.said().flattened();
    let back = Machine::read(&pairs);

    assert_eq!(
        back.busy, None,
        "a load average nobody kept read as a number"
    );
    assert_eq!(back.memory, None);
    assert_eq!(back.cores, None);
    assert_eq!(back.served, 3, "and what it did count is still there");
}

#[test]
fn a_field_this_version_cannot_read_costs_that_field_and_not_the_reading() {
    // Refusing all of it would lose the uptime, the half that says the machine is there.
    let pairs = vec![
        ("up_us".to_string(), "60000000".to_string()),
        ("served".to_string(), "7".to_string()),
        ("id".to_string(), "node9-3312".to_string()),
        ("busy".to_string(), "0.42 (one minute)".to_string()),
    ];

    let back = Machine::read(&pairs);

    assert_eq!(
        back.busy, None,
        "it should read as nobody said, not as 0.42"
    );
    assert_eq!(back.up, Duration::from_secs(60));
    assert_eq!(back.served, 7);
    assert_eq!(back.id, "node9-3312");
}

#[test]
fn a_reading_from_a_version_that_says_more_than_this_one_is_still_a_reading() {
    // The day `said` grows a field, an older binary reads everything it knew about.
    let pairs = vec![
        ("up_us".to_string(), "1000000".to_string()),
        ("served".to_string(), "1".to_string()),
        ("id".to_string(), "node7-991".to_string()),
        ("gpus".to_string(), "4".to_string()),
        ("accepts".to_string(), "pickle project".to_string()),
    ];

    let back = Machine::read(&pairs);

    assert_eq!(back.id, "node7-991");
    assert_eq!(back.served, 1);
}
