//! What happened, written down: one record per `forward`.

use crate::tempdir;
use somatize_core::{Fact, Host, NodeId, Watcher};
use somatize_store::{Local, Recorder, Store};
use std::sync::Arc;
use std::time::Duration;

/// A store of its own, shared: a recorder holds one and the test looks in it.
fn store() -> (Arc<dyn Store>, tempdir::Dir) {
    let where_ = tempdir::Dir::new();
    let store: Arc<dyn Store> = Arc::new(Local::at(where_.path()).unwrap());
    (store, where_)
}

fn ran(who: &str) -> Fact {
    Fact::Ran {
        node: NodeId::from(who),
        began: Duration::ZERO,
        took: Duration::from_millis(1),
        device: None,
    }
}

fn over(took: u64) -> Fact {
    Fact::Finished {
        took: Duration::from_millis(took),
    }
}

/// What a record says, as a map, so one field can be asserted at a time.
fn said(store: &dyn Store, name: &str) -> std::collections::HashMap<String, String> {
    store
        .resolve(name)
        .unwrap()
        .unwrap_or_else(|| panic!("`{name}` was not written"))
        .meta
        .into_iter()
        .collect()
}

/// The facts in a record's blob, as `(kind, node)` pairs.
fn detail(store: &dyn Store, name: &str) -> Vec<(String, String)> {
    let bound = store.resolve(name).unwrap().expect("a record");
    let bytes = store.get(&bound.digest).unwrap().expect("its blob");
    let facts: Vec<serde_json::Value> = serde_json::from_slice(&bytes).expect("readable JSON");
    facts
        .iter()
        .map(|fact| {
            (
                fact["fact"].as_str().unwrap_or_default().to_string(),
                fact["node"].as_str().unwrap_or_default().to_string(),
            )
        })
        .collect()
}

#[test]
fn nothing_is_written_until_the_forward_is_over() {
    // A record is a `forward`: otherwise five nodes over ten thousand steps is fifty thousand writes.
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone());

    recorder.saw(&ran("a"));
    recorder.saw(&ran("b"));

    assert!(store.bound().unwrap().is_empty(), "nothing is over yet");

    recorder.saw(&over(9));

    assert_eq!(store.bound().unwrap().len(), 1);
}

#[test]
fn a_scan_says_how_it_went_without_reading_a_single_blob() {
    // The same split as a trial's: "how is it going" is asked constantly, detail never.
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone());

    recorder.saw(&ran("a"));
    recorder.saw(&ran("b"));
    recorder.saw(&over(9));

    let said = said(store.as_ref(), &format!("run/{}/0", recorder.run()));
    assert_eq!(said["run"], recorder.run());
    assert_eq!(said["forward"], "0");
    assert_eq!(said["state"], "ok");
    assert_eq!(said["nodes"], "2");
    assert_eq!(said["took_us"], "9000");
}

#[test]
fn the_detail_is_in_the_blob_in_the_order_it_arrived() {
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone());

    recorder.saw(&ran("a"));
    recorder.saw(&Fact::Left {
        host: Host::new("worker1"),
        began: Duration::ZERO,
        took: Duration::from_millis(4),
    });
    recorder.saw(&over(9));

    let detail = detail(store.as_ref(), &format!("run/{}/0", recorder.run()));
    let kinds: Vec<&str> = detail.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(kinds, ["ran", "left", "finished"]);
    assert_eq!(detail[0].1, "a");
}

#[test]
fn each_forward_is_its_own_record_numbered_from_zero() {
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone());

    for _ in 0..3 {
        recorder.saw(&ran("a"));
        recorder.saw(&over(1));
    }

    let mut names: Vec<String> = store.bound().unwrap().into_iter().map(|b| b.name).collect();
    names.sort();
    assert_eq!(
        names,
        [0, 1, 2]
            .map(|n| format!("run/{}/{n}", recorder.run()))
            .to_vec()
    );
}

#[test]
fn a_forward_that_broke_says_so_where_a_scan_can_see_it() {
    // A fetch per step to find the ones that broke throws the split away.
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone());

    recorder.saw(&ran("a"));
    recorder.saw(&Fact::Failed {
        node: NodeId::from("b"),
        why: "no".into(),
    });
    recorder.saw(&Fact::Broke {
        why: "`b` did not answer".into(),
    });

    let said = said(store.as_ref(), &format!("run/{}/0", recorder.run()));
    assert_eq!(said["state"], "broke");
    assert_eq!(said["nodes"], "1", "only the one that got to run");
}

#[test]
fn a_run_can_be_given_the_name_it_already_has() {
    // A run is found by its name; a notebook `forward` has none and gets one anyway.
    let (store, _where) = store();
    let recorder = Recorder::named(store.clone(), "tuesday");

    recorder.saw(&over(1));

    assert_eq!(recorder.run(), "tuesday");
    assert!(store.resolve("run/tuesday/0").unwrap().is_some());
}

#[test]
fn what_level_two_says_lands_in_the_forward_it_belongs_to() {
    // A loss is computed after its `forward` ends, so it goes into the one that
    // closed last, rewritten, or every loss would be filed one step late.
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone());

    recorder.saw(&ran("body"));
    recorder.saw(&over(9));
    recorder.said("loss", vec![("value".into(), "0.25".into())]);

    let detail = detail(store.as_ref(), &format!("run/{}/0", recorder.run()));
    let kinds: Vec<&str> = detail.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(kinds, ["ran", "finished", "loss"]);
    assert_eq!(
        store.bound().unwrap().len(),
        1,
        "it rewrote the record, it did not open another"
    );
}

#[test]
fn and_the_next_forward_still_starts_a_new_record() {
    // Both ways: level 2's door never opens a record and level 1's always does.
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone());

    recorder.saw(&over(1));
    recorder.said("loss", vec![("value".into(), "0.25".into())]);
    recorder.saw(&ran("body"));
    recorder.saw(&over(1));

    assert_eq!(store.bound().unwrap().len(), 2);
    let second = said(store.as_ref(), &format!("run/{}/1", recorder.run()));
    assert_eq!(second["forward"], "1");
    assert_eq!(second["nodes"], "1");
}

#[test]
fn rewriting_a_record_says_the_same_thing_about_the_same_facts() {
    // Rewritten by the same code from the same facts, so summary and detail cannot drift.
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone());

    recorder.saw(&ran("a"));
    recorder.saw(&over(9));
    for which in 0..3 {
        recorder.said("loss", vec![("value".into(), which.to_string())]);
    }

    let said = said(store.as_ref(), &format!("run/{}/0", recorder.run()));
    assert_eq!(said["nodes"], "1");
    assert_eq!(said["took_us"], "9000");
    assert_eq!(
        detail(store.as_ref(), &format!("run/{}/0", recorder.run())).len(),
        5
    );
}

#[test]
fn what_was_asked_to_be_summarised_is_in_the_record_itself() {
    // Ten thousand losses one blob at a time is ten thousand trips for one number each.
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone()).summarising(["loss"]);

    recorder.saw(&ran("body"));
    recorder.saw(&over(9));
    recorder.said("loss", vec![("value".into(), "0.25".into())]);

    let said = said(store.as_ref(), &format!("run/{}/0", recorder.run()));
    assert_eq!(said["loss.value"], "0.25");
}

#[test]
fn what_was_not_asked_for_stays_in_the_blob() {
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone());

    recorder.saw(&over(9));
    recorder.said("loss", vec![("value".into(), "0.25".into())]);

    let said = said(store.as_ref(), &format!("run/{}/0", recorder.run()));
    assert!(!said.contains_key("loss.value"));
    assert_eq!(
        detail(store.as_ref(), &format!("run/{}/0", recorder.run())).len(),
        2,
        "and it is still there, where the detail goes"
    );
}

#[test]
fn a_summarised_kind_said_twice_leaves_the_last_one_standing() {
    let (store, _where) = store();
    let recorder = Recorder::over(store.clone()).summarising(["loss"]);

    recorder.saw(&over(1));
    recorder.said("loss", vec![("value".into(), "1.0".into())]);
    recorder.said("loss", vec![("value".into(), "0.5".into())]);

    let said = said(store.as_ref(), &format!("run/{}/0", recorder.run()));
    assert_eq!(said["loss.value"], "0.5");
}

/// The rows of a segment's blob: one per `forward`, each with its facts under `facts`.
fn rows(store: &dyn Store, name: &str) -> Vec<serde_json::Value> {
    let bound = store.resolve(name).unwrap().expect("a record");
    let bytes = store.get(&bound.digest).unwrap().expect("its blob");
    serde_json::from_slice(&bytes).expect("readable JSON")
}

#[test]
fn with_a_segment_nothing_is_written_until_the_forward_after_it_begins() {
    // The loss of the last `forward` arrives after it closed: writing on the close
    // would file it one segment late, so the segment waits for the next `forward`.
    let (store, _where) = store();
    let recorder = Recorder::named(store.clone(), "seg").every(2);

    for _ in 0..2 {
        recorder.saw(&ran("a"));
        recorder.saw(&over(3));
    }
    recorder.said("loss", vec![("value".into(), "0.5".into())]);
    assert!(
        store.bound().unwrap().is_empty(),
        "two closed, none written"
    );

    recorder.saw(&ran("a"));

    assert_eq!(store.bound().unwrap().len(), 1);
    let said = said(store.as_ref(), "run/seg/0");
    assert_eq!(said["forward"], "0");
    assert_eq!(said["last"], "1");
    assert_eq!(said["forwards"], "2");
    assert_eq!(said["nodes"], "2");
    assert_eq!(said["took_us"], "6000");
    assert_eq!(said["state"], "ok");
    let rows = rows(store.as_ref(), "run/seg/0");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[1]["forward"], "1");
    assert_eq!(rows[1]["nodes"], "1");
    let kinds: Vec<&str> = rows[1]["facts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|fact| fact["fact"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["ran", "finished", "loss"]);
}

#[test]
fn a_segment_carries_the_last_forward_summary_and_counts_what_broke() {
    let (store, _where) = store();
    let recorder = Recorder::named(store.clone(), "seg")
        .every(3)
        .summarising(["loss"]);

    recorder.saw(&over(1));
    recorder.said("loss", vec![("value".into(), "1.0".into())]);
    recorder.saw(&Fact::Broke { why: "no".into() });
    recorder.saw(&over(1));
    recorder.said("loss", vec![("value".into(), "0.5".into())]);
    recorder.saw(&over(1));

    assert_eq!(store.bound().unwrap().len(), 1);
    let said = said(store.as_ref(), "run/seg/0");
    assert_eq!(said["forwards"], "3");
    assert_eq!(said["broke"], "1");
    assert_eq!(said["state"], "broke");
    assert_eq!(
        said["loss.value"], "0.5",
        "the last forward's, which said it last"
    );
    let rows = rows(store.as_ref(), "run/seg/0");
    assert_eq!(rows[0]["loss.value"], "1.0");
    assert_eq!(
        rows[1]["state"], "broke",
        "a broke closes the forward, as it always did"
    );
    assert_eq!(rows[2]["loss.value"], "0.5");
}

#[test]
fn flush_writes_the_tail_and_what_is_said_after_it_rewrites_it() {
    let (store, _where) = store();
    let recorder = Recorder::named(store.clone(), "seg").every(10);

    for _ in 0..3 {
        recorder.saw(&over(1));
    }
    recorder.flush();
    assert_eq!(store.bound().unwrap().len(), 1);
    assert_eq!(said(store.as_ref(), "run/seg/0")["forwards"], "3");

    recorder.said("validation", vec![("score".into(), "0.9".into())]);
    let rows = rows(store.as_ref(), "run/seg/0");
    assert_eq!(
        rows[2]["facts"].as_array().unwrap().len(),
        2,
        "rewritten, not appended"
    );

    recorder.saw(&over(1));
    recorder.flush();
    let mut names: Vec<String> = store.bound().unwrap().into_iter().map(|b| b.name).collect();
    names.sort();
    assert_eq!(
        names,
        ["run/seg/0", "run/seg/3"],
        "the flushed ones were not kept twice"
    );
    let tail = said(store.as_ref(), "run/seg/3");
    assert_eq!(tail["forward"], "3");
    assert!(
        !tail.contains_key("forwards"),
        "one forward is a record as it always was"
    );
}

#[test]
fn dropping_a_recorder_flushes_what_it_held() {
    let (store, _where) = store();
    {
        let recorder = Recorder::named(store.clone(), "seg").every(5);
        recorder.saw(&over(1));
        recorder.saw(&over(1));
        assert!(store.bound().unwrap().is_empty());
    }
    assert_eq!(said(store.as_ref(), "run/seg/0")["forwards"], "2");
}

#[test]
fn every_one_writes_each_forward_as_it_closes_as_before() {
    let (store, _where) = store();
    let recorder = Recorder::named(store.clone(), "one").every(1);

    recorder.saw(&over(1));
    assert_eq!(store.bound().unwrap().len(), 1);
    recorder.flush();
    assert_eq!(store.bound().unwrap().len(), 1, "nothing was held back");
}
