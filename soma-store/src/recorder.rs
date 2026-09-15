//! The engine's [`Watcher`], filled in by a [`Store`]: what happened, kept as **one
//! record per `forward`** at `run/<id>/<n>` — fifty thousand node executions is a
//! scan nobody can afford, and one record for a run has no step 500 in it.
//!
//! The record carries what a scan needs; the blob every fact. Two doors, so nothing
//! is guessed: `saw` is the engine's, and `said` is for a vocabulary that is not —
//! a loss, which arrives after the `forward` it belongs to.
//!
//! A record per `forward` is four files a step once the loss and the audit have
//! each rewritten it, and on a filesystem that commits every file that is the run's
//! whole budget. `every(n)` keeps `n` closed `forward`s in memory and writes them
//! as **one segment**, named after its first, whose blob holds one row per
//! `forward`. It goes out when the `forward` after the segment begins — so what
//! level 2 says about the last one is already in it — or when `flush` is called.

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

/// What the recorder holds between writes: the `forward` in flight and, with a
/// segment, the closed ones waiting for it.
#[derive(Default)]
struct Held {
    pending: Pending,
    /// Closed `forward`s not yet written, oldest first. Empty when `every` is one.
    segment: Vec<Pending>,
    /// Whether `segment` and a closed `pending` are already on disk, which is what
    /// a `flush` leaves behind: a `said` after it rewrites, a `saw` after it moves on.
    flushed: bool,
}

/// Writes down what happened. It owns its store where a `Cache` borrows one.
pub struct Recorder {
    store: Arc<dyn Store>,
    run: String,
    /// Which kinds go in the record and not only the blob. See `summarising`.
    summarising: Vec<String>,
    /// How many `forward`s share a record. One is a record each, written as it closes.
    every: usize,
    held: Mutex<Held>,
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
            every: 1,
            held: Mutex::new(Held::default()),
        }
    }

    /// These kinds carried in the record as `<kind>.<field>`: ten thousand losses read
    /// one blob at a time is ten thousand round trips for one number each. The **last**
    /// of each kind in a `forward` is the one carried; in a segment, the last
    /// `forward`'s.
    pub fn summarising(mut self, kinds: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.summarising = kinds.into_iter().map(Into::into).collect();
        self
    }

    /// This many `forward`s per record, kept in memory until the segment is full or
    /// `flush` is called. A crash loses at most that many; zero means one.
    pub fn every(mut self, forwards: usize) -> Self {
        self.every = forwards.max(1);
        self
    }

    /// What this run is called, which is the first half of every name it writes.
    pub fn run(&self) -> &str {
        &self.run
    }

    /// One fact from another vocabulary. It lands in the `forward` in flight, or — the
    /// normal case for a loss — in the one that closed last.
    pub fn said(&self, kind: &str, fields: Vec<(String, String)>) {
        let mut held = self.held.lock().expect("nobody poisons this mutex");
        held.pending.facts.push((kind.to_string(), fields));
        if !held.pending.closed {
            return;
        }
        // A rebind of the same record, which is what a trial's report does too.
        if self.every == 1 {
            self.write(std::slice::from_ref(&held.pending));
        } else if held.flushed {
            self.write_held(&held);
        }
    }

    /// Writes what is closed and not yet on disk, as one segment: the tail a run ends
    /// on. With a record per `forward` there is nothing to write and this does nothing.
    pub fn flush(&self) {
        let mut held = self.held.lock().expect("nobody poisons this mutex");
        if self.every == 1 || held.flushed {
            return;
        }
        if held.segment.is_empty() && !held.pending.closed {
            return;
        }
        self.write_held(&held);
        held.flushed = true;
    }

    /// The name of a record: `run/<id>/<n>`, with `n` the first `forward` in it.
    fn name(&self, which: usize) -> String {
        format!("run/{}/{which}", self.run)
    }

    /// The segment plus the `forward` in flight, if it closed: what a `flush` writes.
    fn write_held(&self, held: &Held) {
        let mut all: Vec<&Pending> = held.segment.iter().collect();
        if held.pending.closed {
            all.push(&held.pending);
        }
        self.write_refs(&all);
    }

    fn write(&self, forwards: &[Pending]) {
        self.write_refs(&forwards.iter().collect::<Vec<_>>());
    }

    /// Writes these `forward`s as one record. Failing is reported, not returned:
    /// stopping a run because its log could not be kept breaks the thing it observes.
    fn write_refs(&self, forwards: &[&Pending]) {
        let Some(first) = forwards.first() else {
            return;
        };
        let blob = match blob(forwards, &self.run, &self.summarising) {
            Ok(blob) => blob,
            Err(why) => return eprintln!("what happened could not be written down: {why}"),
        };
        let written = self.store.put(&blob).and_then(|digest| {
            self.store.bind(
                &self.name(first.which),
                &digest,
                segment_meta(&self.run, &self.summarising, forwards),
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
        let mut held = self.held.lock().expect("nobody poisons this mutex");
        // A fact after a closed record begins the next `forward`; level 2's does not.
        if held.pending.closed {
            let next = held.pending.which + 1;
            let closed = std::mem::replace(
                &mut held.pending,
                Pending {
                    which: next,
                    ..Pending::default()
                },
            );
            if self.every > 1 {
                if held.flushed {
                    // Already on disk, the `forward` after it began: nothing to keep.
                    held.segment.clear();
                    held.flushed = false;
                } else {
                    held.segment.push(closed);
                    if held.segment.len() >= self.every {
                        self.write(&held.segment);
                        held.segment.clear();
                    }
                }
            }
        }
        held.pending.facts.push((kind.to_string(), fields));
        if fact.ends_a_run() {
            held.pending.closed = true;
            if self.every == 1 {
                self.write(std::slice::from_ref(&held.pending));
            }
        }
    }
}

impl Drop for Recorder {
    /// The tail of a run nobody flushed is still worth keeping; a reported error is
    /// all a `drop` can do about a store that refuses it.
    fn drop(&mut self) {
        self.flush();
    }
}

/// What a scan carries about one `forward`, read off the facts: a rewritten record
/// has to say the same thing, and a counter that only goes up would not.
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

/// What a scan carries about a record. One `forward` says exactly what it always
/// did; a segment adds up its `forward`s and carries the last one's summaries, with
/// `forwards` on it — which is how a reader tells the two apart.
fn segment_meta(run: &str, summarising: &[String], forwards: &[&Pending]) -> Meta {
    let (first, rest) = forwards.split_first().expect("a record holds a forward");
    if rest.is_empty() {
        return meta(run, summarising, first);
    }
    let each: Vec<Meta> = forwards
        .iter()
        .map(|one| meta(run, summarising, one))
        .collect();
    let sum = |field: &str| -> u64 {
        each.iter()
            .filter_map(|one| value_of(one, field))
            .filter_map(|what| what.parse::<u64>().ok())
            .sum()
    };
    let broke = each
        .iter()
        .filter(|one| value_of(one, "state") == Some("broke"))
        .count();
    let last = forwards.last().expect("a record holds a forward");
    let mut meta = vec![
        ("run".to_string(), run.to_string()),
        ("forward".to_string(), first.which.to_string()),
        ("last".to_string(), last.which.to_string()),
        ("forwards".to_string(), forwards.len().to_string()),
        ("broke".to_string(), broke.to_string()),
        (
            "state".to_string(),
            if broke == 0 { "ok" } else { "broke" }.to_string(),
        ),
        ("nodes".to_string(), sum("nodes").to_string()),
        ("took_us".to_string(), sum("took_us").to_string()),
    ];
    let summarised = each.last().expect("a record holds a forward");
    meta.extend(
        summarised
            .iter()
            .filter(|(name, _)| name.contains('.'))
            .cloned(),
    );
    meta
}

/// One field of a meta, if it is there.
fn value_of<'m>(meta: &'m Meta, field: &str) -> Option<&'m str> {
    meta.iter()
        .find(|(name, _)| name == field)
        .map(|(_, what)| what.as_str())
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
/// One `forward` is the array of its facts, as it always was; a segment is an array
/// of rows, each a `forward`'s meta with its facts under `facts`.
fn blob(forwards: &[&Pending], run: &str, summarising: &[String]) -> Result<Vec<u8>, StoreError> {
    let value = match forwards {
        [one] => facts_json(&one.facts),
        many => serde_json::Value::Array(
            many.iter()
                .map(|one| {
                    let mut row = serde_json::Map::new();
                    for (name, what) in meta(run, summarising, one) {
                        if name != "run" {
                            row.insert(name, serde_json::Value::String(what));
                        }
                    }
                    row.insert("facts".to_string(), facts_json(&one.facts));
                    serde_json::Value::Object(row)
                })
                .collect(),
        ),
    };
    serde_json::to_vec_pretty(&value)
        .map_err(|e| StoreError::Corrupt(format!("that record cannot be written: {e}")))
}

fn facts_json(facts: &[Written]) -> serde_json::Value {
    serde_json::Value::Array(
        facts
            .iter()
            .map(|(kind, fields)| {
                let mut one = serde_json::Map::new();
                one.insert("fact".to_string(), serde_json::Value::String(kind.clone()));
                for (name, what) in fields {
                    one.insert(name.clone(), serde_json::Value::String(what.clone()));
                }
                serde_json::Value::Object(one)
            })
            .collect(),
    )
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
