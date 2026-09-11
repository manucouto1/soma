//! Fake nodes shared by the other modules.

use somatize_core::{
    Cargo, Checked, Ctx, Device, Fact, Graph, Keeper, KeeperError, Kept, Key, Keys, Node,
    NodeError, NodeId, Outcome, Plan, Transport, TransportError, Value, Watcher,
};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;
use std::time::Duration;

/// Adds a constant to a number. Always finishes.
pub struct Add(pub f64);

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

/// Produces something that only exists in the process it ran in.
pub struct Opaquely;

impl Node for Opaquely {
    fn forward(&self, _input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        Ok(Value::opaque(7u32))
    }
}

/// Takes anything and answers a number.
pub struct Anything;

impl Node for Anything {
    fn forward(&self, _input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        Ok(Value::number(1.0))
    }
}

/// Always fails.
pub struct Fail;

impl Node for Fail {
    fn forward(&self, _input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        Err(NodeError::new("I broke"))
    }
}

/// The mean of whatever arrives: an aggregator is just a node that reads a map.
pub struct Mean;

impl Node for Mean {
    fn forward(&self, input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        let Some(values) = input.values() else {
            return Err(NodeError::new(format!(
                "Mean needs several inputs, it got {}",
                input.type_name()
            )));
        };
        let numbers: Vec<f64> = values
            .iter()
            .map(|v| match v {
                Value::Number(x) => Ok(*x),
                other => Err(NodeError::new(format!(
                    "Mean only averages numbers, one was {}",
                    other.type_name()
                ))),
            })
            .collect::<Result<_, _>>()?;
        Ok(Value::number(
            numbers.iter().sum::<f64>() / numbers.len() as f64,
        ))
    }
}

/// Returns its input without asking for anything.
pub struct Immediate;

impl Node for Immediate {
    fn forward(&self, input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        Ok(input.clone())
    }
}

/// Where the execution went: who, in what order, and on what thread.
#[derive(Default)]
pub struct Journal(Mutex<Vec<(String, ThreadId)>>);

impl Journal {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub(crate) fn note(&self, who: &str) {
        self.0
            .lock()
            .expect("nobody poisons this mutex")
            .push((who.to_string(), std::thread::current().id()));
    }

    /// The nodes in the order they executed.
    pub fn order(&self) -> Vec<String> {
        self.0
            .lock()
            .expect("nobody poisons this mutex")
            .iter()
            .map(|(who, _)| who.clone())
            .collect()
    }

    /// Which thread a node ran on.
    pub fn thread_of(&self, who: &str) -> ThreadId {
        self.0
            .lock()
            .expect("nobody poisons this mutex")
            .iter()
            .find(|(name, _)| name == who)
            .map(|(_, thread)| *thread)
            .unwrap_or_else(|| panic!("`{who}` never got to execute"))
    }
}

/// Notes itself in the journal and returns its input untouched.
pub struct Witness(pub &'static str, pub Arc<Journal>);

impl Node for Witness {
    fn forward(&self, input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        self.1.note(self.0);
        Ok(input.clone())
    }
}

/// A place where several branches agree to meet.
#[derive(Default)]
pub struct MeetingPoint {
    arrived: Mutex<usize>,
    notice: Condvar,
}

impl MeetingPoint {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
}

/// Waits for `how_many` to arrive: two branches shown concurrent without sleeping.
pub struct Rendezvous {
    pub point: Arc<MeetingPoint>,
    pub how_many: usize,
    /// With a message, fails with it after arriving, so two branches fail at once.
    pub fails: Option<&'static str>,
}

impl Node for Rendezvous {
    fn forward(&self, input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        let deadline = Duration::from_secs(5);
        let mut arrived = self.point.arrived.lock().expect("nobody poisons it");
        *arrived += 1;
        if *arrived >= self.how_many {
            self.point.notice.notify_all();
        } else {
            let (guard, waited) = self
                .point
                .notice
                .wait_timeout_while(arrived, deadline, |n| *n < self.how_many)
                .expect("nobody poisons it");
            arrived = guard;
            if waited.timed_out() {
                return Err(NodeError::new(format!(
                    "only {} of {} arrived at the meeting: the branches did not run at the same time",
                    *arrived, self.how_many
                )));
            }
        }
        drop(arrived);

        match self.fails {
            Some(message) => Err(NodeError::new(message)),
            None => Ok(input.clone()),
        }
    }
}

/// Blows up. To check that a panic in one branch is not swallowed.
pub struct Panics;

impl Node for Panics {
    fn forward(&self, _input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        panic!("I blew up")
    }
}

/// Where each node was told to run.
#[derive(Default)]
pub struct Ledger(Mutex<Vec<(String, Option<Device>)>>);

impl Ledger {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The device that reached it, or `None`. Panics if it never executed.
    pub fn of(&self, who: &str) -> Option<Device> {
        self.0
            .lock()
            .expect("nobody poisons this mutex")
            .iter()
            .find(|(name, _)| name == who)
            .map(|(_, where_)| where_.clone())
            .unwrap_or_else(|| panic!("`{who}` never got to execute"))
    }
}

/// Notes where it was told to run: all a core node can do with a device is see it.
pub struct Ubiquitous(pub &'static str, pub Arc<Ledger>);

impl Node for Ubiquitous {
    fn forward(&self, input: &Value, ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        self.1
            .0
            .lock()
            .expect("nobody poisons this mutex")
            .push((self.0.to_string(), ctx.device.cloned()));
        Ok(input.clone())
    }
}

/// Executes the slice right here, noting what it was sent.
pub struct Mirror {
    /// What reached it on each trip, in order.
    pub trips: Mutex<Vec<Trip>>,
}

/// What was sent to a transport in one go.
#[derive(Debug, Clone, PartialEq)]
pub struct Trip {
    pub plan: Plan,
    pub input: Value,
    pub known: Vec<(NodeId, Value)>,
    pub keys: Vec<(NodeId, Keys)>,
    /// As a real worker gets it: this plan's nodes only, and detached.
    pub slice: Graph<Checked>,
}

impl Mirror {
    pub fn new() -> Self {
        Self {
            trips: Mutex::new(Vec::new()),
        }
    }

    /// The trips that were made, so they can be inspected.
    pub fn trips(&self) -> Vec<Trip> {
        self.trips.lock().expect("nobody poisons it").clone()
    }
}

impl Transport for Mirror {
    fn dispatch(
        &self,
        plan: &Plan,
        cargo: &Cargo<'_>,
        seen: Option<&dyn Watcher>,
    ) -> Result<Outcome, TransportError> {
        let slice = cargo
            .graph
            .slice(plan.steps().map(|step| step.node))
            .detached();
        self.trips.lock().expect("nobody poisons it").push(Trip {
            plan: plan.clone(),
            input: cargo.input.clone(),
            known: cargo.known.to_vec(),
            keys: cargo.keys.to_vec(),
            slice: slice.clone(),
        });

        // It executes the slice, exactly what crossed, not the graph it came from.
        let mut over_there = somatize_core::Executor::new(&slice);
        if let Some(seen) = seen {
            over_there = over_there.watching(seen);
        }
        over_there
            .resume(
                plan,
                cargo.input.clone(),
                cargo.known.to_vec(),
                cargo.keys.to_vec(),
            )
            // A double that answers more than a wire can would hide the case.
            .map(Outcome::travelling)
            .map_err(|e| TransportError::new(e.to_string()))
    }
}

/// Reaches nowhere, and says so.
pub struct Cable(pub &'static str);

impl Transport for Cable {
    fn dispatch(
        &self,
        _plan: &Plan,
        _cargo: &Cargo<'_>,
        _seen: Option<&dyn Watcher>,
    ) -> Result<Outcome, TransportError> {
        Err(TransportError::new(self.0))
    }
}

/// Maps over its items, writing down which ones it was asked for — the claim
/// being that the ones already kept are never looked at again.
pub struct EachOne(pub Arc<Journal>);

impl Node for EachOne {
    fn forward(&self, input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        let Value::List(items) = input else {
            return Err(NodeError::new("EachOne needs a list"));
        };
        for item in items.iter() {
            self.0.note(&format!("{item:?}"));
        }
        Ok(Value::list(
            items
                .iter()
                .map(|item| match item {
                    Value::Number(x) => Value::number(x * 10.0),
                    other => other.clone(),
                })
                .collect::<Vec<_>>(),
        ))
    }
}

/// Answers with the wrong number of items.
pub struct Miscounts;

impl Node for Miscounts {
    fn forward(&self, _input: &Value, _ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        Ok(Value::list(vec![Value::number(1.0)]))
    }
}

/// Hashes by spelling the recipe out, so a failed assertion is readable.
#[derive(Default)]
pub struct Notebook {
    kept: Mutex<Vec<(Key, Kept)>>,
    /// Weighings by content: paying it twice in one run is a real regression.
    weighed: Mutex<usize>,
}

impl Notebook {
    pub fn new() -> Self {
        Self::default()
    }

    /// What each thing was kept under, in the order it was kept.
    pub fn names(&self) -> Vec<Key> {
        self.entries().into_iter().map(|(key, _)| key).collect()
    }

    /// What is kept under that name, if anything.
    pub fn under(&self, key: &Key) -> Option<Value> {
        self.entries()
            .into_iter()
            .find(|(under, _)| under == key)
            .map(|(_, kept)| kept.value)
    }

    /// What was said beside the one kept under that name.
    pub fn said_of(&self, key: &Key) -> Vec<(String, String)> {
        self.entries()
            .into_iter()
            .find(|(under, _)| under == key)
            .map(|(_, kept)| kept.meta)
            .unwrap_or_default()
    }

    /// How many values it hashed by content.
    pub fn weighings(&self) -> usize {
        *self.weighed.lock().expect("nobody poisons this mutex")
    }

    fn entries(&self) -> Vec<(Key, Kept)> {
        self.kept.lock().expect("nobody poisons this mutex").clone()
    }
}

impl Keeper for Notebook {
    fn key_of(&self, value: &Value) -> Option<Key> {
        *self.weighed.lock().expect("nobody poisons this mutex") += 1;
        value.travels().then(|| Key::new(format!("{value:?}")))
    }

    fn combine(&self, parts: &[&str]) -> Key {
        // Length-prefixed, or `["ab", "c"]` and `["a", "bc"]` would be one string.
        Key::new(
            parts
                .iter()
                .map(|part| format!("{}:{part}", part.len()))
                .collect::<Vec<_>>()
                .join("+"),
        )
    }

    fn recall(&self, keys: &[&Key]) -> Result<Vec<Option<Kept>>, KeeperError> {
        let kept = self.entries();
        Ok(keys
            .iter()
            .map(|wanted| {
                kept.iter()
                    .find(|(under, _)| &under == wanted)
                    .map(|(_, kept)| kept.clone())
            })
            .collect())
    }

    fn keep(&self, key: &Key, value: &Value, meta: &[(&str, &str)]) -> Result<(), KeeperError> {
        let kept = Kept {
            value: value.clone(),
            meta: meta
                .iter()
                .map(|(what, said)| (what.to_string(), said.to_string()))
                .collect(),
        };
        let mut inside = self.kept.lock().expect("nobody poisons this mutex");
        inside.retain(|(under, _)| under != key);
        inside.push((key.clone(), kept));
        Ok(())
    }
}

/// Keeps every fact it is told, in order: what the engine said while working.
#[derive(Default)]
pub struct Told(Mutex<Vec<Fact>>);

impl Told {
    pub fn new() -> Self {
        Self::default()
    }

    /// In arrival order, which for a wave is not the order things happened.
    pub fn all(&self) -> Vec<Fact> {
        self.0.lock().expect("nobody poisons this mutex").clone()
    }

    /// The names of what it was told.
    pub fn kinds(&self) -> Vec<String> {
        // Owned: `flattened` borrows from a fact whose kind came off a wire.
        self.all()
            .iter()
            .map(|fact| fact.flattened().0.to_string())
            .collect()
    }

    /// The nodes it was told ran, in order.
    pub fn ran(&self) -> Vec<String> {
        self.all()
            .iter()
            .filter_map(|fact| match fact {
                Fact::Ran { node, .. } => Some(node.to_string()),
                _ => None,
            })
            .collect()
    }
}

impl Watcher for Told {
    fn saw(&self, fact: &Fact) {
        self.0
            .lock()
            .expect("nobody poisons this mutex")
            .push(fact.clone());
    }
}

// Each declares what tells it apart from another of its class, never the shared
// journals and ledgers every copy points at.
somatize_core::somatize!(
    Add(0),
    Witness(0),
    Ubiquitous(0),
    Rendezvous { how_many, fails },
    Anything,
    EachOne,
    Fail,
    Immediate,
    Mean,
    Miscounts,
    Opaquely,
    Panics,
);
