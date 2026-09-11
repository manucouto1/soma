//! The engine's [`Watcher`], filled in by a [`Store`]: what happened, kept as **one
//! record per `forward`** at `run/<id>/<n>` — fifty thousand node executions is a
//! scan nobody can afford, and one record for a run has no step 500 in it.
//!
//! The record carries what a scan needs; the blob every fact. Two doors, so nothing
//! is guessed: `saw` is the engine's, and `said` is for a vocabulary that is not —
//! a loss, which arrives after the `forward` it belongs to.

use crate::{Meta, Store, StoreError};
use somatize_core::{Fact, Watcher};
use std::sync::{Arc, Mutex};

/// One fact as it is written: a name and text-to-text fields.
type Written = (String, Vec<(String, String)>);

/// What is being accumulated for the `forward` in flight.
#[derive(Default)]
struct Pending {
    /// Which `forward` this is, from zero.
    which: usize,
    /// Its facts as they arrived, which for a wave is not the order they happened.
    facts: Vec<Written>,
    /// Whether a terminal fact has already closed it.
    closed: bool,
}

/// Writes down what happened. It owns its store where a `Cache` borrows one.
pub struct Recorder {
    store: Arc<dyn Store>,
    run: String,
    /// Which kinds go in the record and not only the blob. See `summarising`.
    summarising: Vec<String>,
    pending: Mutex<Pending>,
}

impl Recorder {
    /// A recorder over this store, under a name of its own, readable with `run`.
    pub fn over(store: Arc<dyn Store>) -> Self {
        Self::named(store, made_up())
    }

    /// The same, under a name you chose.
    pub fn named(store: Arc<dyn Store>, run: impl Into<String>) -> Self {
        Self {
            store,
            run: run.into(),
            summarising: Vec::new(),
            pending: Mutex::new(Pending::default()),
        }
    }

    /// These kinds carried in the record as `<kind>.<field>`: ten thousand losses read
    /// one blob at a time is ten thousand round trips for one number each. The **last**
    /// of each kind in a `forward` is the one carried.
    pub fn summarising(mut self, kinds: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.summarising = kinds.into_iter().map(Into::into).collect();
        self
    }

    /// What this run is called, which is the first half of every name it writes.
    pub fn run(&self) -> &str {
        &self.run
    }

    /// One fact from another vocabulary. It lands in the `forward` in flight, or — the
    /// normal case for a loss — in the one that closed last.
    pub fn said(&self, kind: &str, fields: Vec<(String, String)>) {
        let mut pending = self.pending.lock().expect("nobody poisons this mutex");
        pending.facts.push((kind.to_string(), fields));
        if pending.closed {
            // A rebind of the same record, which is what a trial's report does too.
            self.write(&pending);
        }
    }

    /// The name of one `forward`'s record: `run/<id>/<n>`.
    fn name(&self, which: usize) -> String {
        format!("run/{}/{which}", self.run)
    }

    /// Writes what is pending. Failing is reported, not returned: stopping a run
    /// because its log could not be kept breaks the thing it observes.
    fn write(&self, pending: &Pending) {
        let blob = match blob(&pending.facts) {
            Ok(blob) => blob,
            Err(why) => return eprintln!("what happened could not be written down: {why}"),
        };
        let written = self.store.put(&blob).and_then(|digest| {
            self.store.bind(
                &self.name(pending.which),
                &digest,
                meta(&self.run, &self.summarising, pending),
            )
        });
        if let Err(why) = written {
            eprintln!("what happened could not be kept: {why}");
        }
    }
}

impl Watcher for Recorder {
    fn saw(&self, fact: &Fact) {
        let (kind, fields) = fact.flattened();
        let mut pending = self.pending.lock().expect("nobody poisons this mutex");
        // A fact after a closed record begins the next `forward`; level 2's does not.
        if pending.closed {
            let next = pending.which + 1;
            *pending = Pending {
                which: next,
                ..Pending::default()
            };
        }
        pending.facts.push((kind.to_string(), fields));
        if fact.ends_a_run() {
            pending.closed = true;
            self.write(&pending);
        }
    }
}

/// What a scan carries, read off the facts: a rewritten record has to say the same
/// thing, and a counter that only goes up would not.
fn meta(run: &str, summarising: &[String], pending: &Pending) -> Meta {
    let how_many = |kind: &str| pending.facts.iter().filter(|(one, _)| one == kind).count();
    let mut meta = vec![
        ("run".to_string(), run.to_string()),
        ("forward".to_string(), pending.which.to_string()),
        (
            "state".to_string(),
            match how_many("broke") {
                0 => "ok".to_string(),
                _ => "broke".to_string(),
            },
        ),
        ("nodes".to_string(), how_many("ran").to_string()),
    ];
    if let Some(took) = field_of(&pending.facts, "finished", "took_us") {
        meta.push(("took_us".to_string(), took.to_string()));
    }
    for kind in summarising {
        let Some((_, fields)) = pending.facts.iter().rev().find(|(one, _)| one == kind) else {
            continue;
        };
        for (name, what) in fields {
            meta.push((format!("{kind}.{name}"), what.clone()));
        }
    }
    meta
}

/// One field of the last fact of that kind, if it is there.
fn field_of<'f>(facts: &'f [Written], kind: &str, field: &str) -> Option<&'f str> {
    facts
        .iter()
        .rev()
        .find(|(one, _)| one == kind)?
        .1
        .iter()
        .find(|(name, _)| name == field)
        .map(|(_, what)| what.as_str())
}

/// The detail as JSON: whoever reads it should need no version of this library.
fn blob(facts: &[Written]) -> Result<Vec<u8>, StoreError> {
    let said: Vec<_> = facts
        .iter()
        .map(|(kind, fields)| {
            let mut one = serde_json::Map::new();
            one.insert("fact".to_string(), serde_json::Value::String(kind.clone()));
            for (name, what) in fields {
                one.insert(name.clone(), serde_json::Value::String(what.clone()));
            }
            serde_json::Value::Object(one)
        })
        .collect();
    serde_json::to_vec_pretty(&said)
        .map_err(|e| StoreError::Corrupt(format!("that record cannot be written: {e}")))
}

/// A name for a run nobody named: the pid and a counter.
fn made_up() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static RUNS: AtomicU64 = AtomicU64::new(0);
    format!(
        "{}-{}",
        std::process::id(),
        RUNS.fetch_add(1, Ordering::Relaxed)
    )
}
