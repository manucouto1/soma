//! One walk of a plan: what it was fed, and what has been produced and named
//! so far.
//!
//! One thing reaching a node arrives as itself; several arrive as a
//! [`Value::Map`] keyed by who produced each, and aggregating is the node's job.
//! Keys travel in a table beside `produced` and never inside a [`Value`], so the
//! [`Node`](crate::Node) contract does not change.
//!
//! A wave's branch and a slice sent to a worker are the same shape: a walk that
//! is handed what came before and answers with what it added.

use super::executor::{Executor, FINGERPRINT, INPUT, NODE, OURS, RunError};
use crate::{Cargo, Ctx, Fact, Host, Kept, Key, Keys, NodeId, Plan, Recipe, Value, Watcher};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

/// The state of one walk. Not the executor's: an executor is shared and this is
/// one `forward`'s, with its own clock and its own tables.
pub(super) struct Walk<'a, 'w> {
    /// Who to ask for an implementation, a transport or a listener.
    engine: &'w Executor<'a>,
    /// Where this walk's timeline starts, so a fact can say when and not only
    /// how long.
    since: Instant,
    /// How it names what it produces. `None` with nobody keeping anything.
    recipe: Option<Recipe<'a>>,
    /// What the graph was fed, which is what a node with no predecessors reads.
    input: &'w Value,
    /// What each node produced, so far.
    produced: HashMap<NodeId, Value>,
    /// And what each of those is called.
    keys: HashMap<NodeId, Keys>,
    /// What nobody needs, because what it feeds is already kept.
    unneeded: HashSet<NodeId>,
}

impl<'a, 'w> Walk<'a, 'w> {
    /// A walk about to start, naming after this input if anybody is keeping.
    pub(super) fn new(engine: &'w Executor<'a>, since: Instant, input: &'w Value) -> Self {
        Self {
            engine,
            since,
            recipe: engine
                .keeper
                .map(|keeper| Recipe::over(engine.graph, keeper)),
            input,
            produced: HashMap::new(),
            keys: HashMap::new(),
            unneeded: HashSet::new(),
        }
    }

    /// A whole graph's `forward`: everything named before anything runs, and the
    /// leaves' answer at the end.
    pub(super) fn forward(&mut self, plan: &Plan) -> Result<Value, RunError> {
        // A graph's input has a name and a slice's does not, so feeding is
        // `forward`'s and never the walk's.
        self.recipe = self.recipe.take().map(|recipe| recipe.fed(self.input));
        // The names first, and then what will not be needed because of them.
        if let Some(foreseen) = self
            .recipe
            .as_ref()
            .map(|recipe| recipe.foreseen(plan, self.input))
        {
            (self.keys, self.unneeded) = foreseen;
        }
        let last = self.walk(plan)?;

        // A graph's output is its leaves': one gives a value, several a map.
        let leaves = plan.terminals();
        Ok(match leaves.as_slice() {
            [] | [_] => last,
            many => Value::map(
                many.iter()
                    .map(|id| {
                        let value = self
                            .produced
                            .get(id)
                            .cloned()
                            .expect("the walk executed every step of the plan");
                        (id.to_string(), value)
                    })
                    .collect::<Vec<_>>(),
            ),
        })
    }

    /// Takes in what somebody else produced, as if this walk had produced it.
    pub(super) fn takes(&mut self, produced: Vec<(NodeId, Value)>, keys: Vec<(NodeId, Keys)>) {
        self.produced.extend(produced);
        self.keys.extend(keys);
    }

    /// The ids it holds right now, to be told later what it added to them.
    pub(super) fn holds(&self) -> Held {
        (
            self.produced.keys().cloned().collect(),
            self.keys.keys().cloned().collect(),
        )
    }

    /// What it added to what it was handed, by id — so two runs of the same
    /// thing answer with the same bytes.
    pub(super) fn added(mut self, before: &Held) -> Added {
        let (brought, named) = before;
        self.produced.retain(|id, _| !brought.contains(id));
        self.keys.retain(|id, _| !named.contains(id));
        (sorted(self.produced), sorted(self.keys))
    }

    /// Executes a plan, noting what each node produces, returning the last step's.
    pub(super) fn walk(&mut self, plan: &Plan) -> Result<Value, RunError> {
        match plan {
            Plan::Empty => Ok(self.input.clone()),
            // Nothing reads what this makes that is not already kept. Its name
            // is in `keys` regardless, so whoever hit downstream still hits.
            Plan::Execute { node, .. } if self.unneeded.contains(node) => {
                self.saw(|| Fact::Spared { node: node.clone() });
                Ok(Value::Null)
            }
            Plan::Execute { node, from } if self.engine.maps(node) => self.over_items(node, from),
            Plan::Execute { node, from } => {
                // Naming the root is the one place a value is hashed by
                // content; twice would cost exactly what asking early saves.
                let key = match self.keys.get(node) {
                    Some(Keys::One(named)) => Some(named.clone()),
                    _ => self.key_for(node, from),
                };
                if let Some(key) = &key {
                    self.keys.insert(node.clone(), Keys::One(key.clone()));
                }
                // A hit is the whole point: the node is not advanced, and its
                // input is not even assembled.
                let output = match self.recalled(node, key.as_ref()) {
                    Some(kept) => kept,
                    // Gone between the asking and the reading, and its inputs
                    // were skipped because of the answer that is now missing.
                    None if from.iter().any(|id| self.unneeded.contains(id)) => {
                        return Err(RunError::Vanished { node: node.clone() });
                    }
                    None => {
                        let input = self.gather(node, from)?;
                        let output = self.advance(node, input)?;
                        self.keep(node, key.as_ref(), &output);
                        output
                    }
                };
                self.produced.insert(node.clone(), output.clone());
                Ok(output)
            }
            Plan::Sequence(plans) => {
                let mut last = self.input.clone();
                for plan in plans {
                    last = self.walk(plan)?;
                }
                Ok(last)
            }
            Plan::Wave(branches) => self.at_once(branches),
            // A slice nobody needs is a message that is not sent: the whole
            // round trip goes, not just the work at the far end.
            Plan::Remote { inner, .. }
                if inner.steps().all(|step| self.unneeded.contains(step.node)) =>
            {
                for step in inner.steps() {
                    self.saw(|| Fact::Spared {
                        node: step.node.clone(),
                    });
                }
                Ok(Value::Null)
            }
            Plan::Remote { host, inner } => self.elsewhere(host, inner),
        }
    }

    /// One step of a mapped node: the items it is missing. Its input is assembled
    /// first, since these names are made out of the items themselves.
    fn over_items(&mut self, node: &NodeId, from: &[NodeId]) -> Result<Value, RunError> {
        let input = self.gather(node, from)?;
        let Value::List(items) = &input else {
            return Err(RunError::NotItems {
                node: node.clone(),
                given: input.type_name().to_string(),
            });
        };

        let mine = self
            .recipe
            .as_ref()
            .and_then(|recipe| recipe.keys_for_items(node, from, items, &self.keys));
        let kept: Vec<Option<Value>> = match &mine {
            Some(mine) => self.recalled_items(node, mine),
            None => vec![None; items.len()],
        };
        let missing: Vec<usize> = (0..items.len()).filter(|i| kept[*i].is_none()).collect();
        self.saw(|| Fact::Items {
            node: node.clone(),
            of: items.len(),
            recalled: items.len() - missing.len(),
        });

        // Nothing missing is the point of all this: the node is not advanced at
        // all, exactly as an ordinary hit does not advance it.
        let mut answers = Vec::new();
        if !missing.is_empty() {
            let asked = Value::list(
                missing
                    .iter()
                    .map(|i| items[*i].clone())
                    .collect::<Vec<_>>(),
            );
            let output = self.advance(node, asked)?;
            let Value::List(back) = &output else {
                return Err(RunError::NotItems {
                    node: node.clone(),
                    given: output.type_name().to_string(),
                });
            };
            if back.len() != missing.len() {
                return Err(RunError::Uncounted {
                    node: node.clone(),
                    asked: missing.len(),
                    answered: back.len(),
                });
            }
            answers = back.to_vec();
        }

        let mut out = Vec::with_capacity(kept.len());
        let mut answered = answers.into_iter();
        for (i, was) in kept.into_iter().enumerate() {
            match was {
                Some(value) => out.push(value),
                None => {
                    let value = answered.next().expect("one answer per item asked for");
                    if let Some(mine) = &mine {
                        self.keep(node, Some(&mine[i]), &value);
                    }
                    out.push(value);
                }
            }
        }

        let output = Value::list(out);
        if let Some(mine) = mine {
            self.keys.insert(node.clone(), Keys::PerItem(mine));
        }
        self.produced.insert(node.clone(), output.clone());
        Ok(output)
    }

    /// Launches a wave's branches at once. Being components they are disjoint, so
    /// merging clobbers nothing and there is no lock.
    fn at_once(&mut self, branches: &[Plan]) -> Result<Value, RunError> {
        let before = self.holds();
        let outcomes = std::thread::scope(|scope| {
            let running: Vec<_> = branches
                .iter()
                .map(|branch| {
                    // Forked before it is launched: a branch reads everything
                    // that came before and gives back only what is its own.
                    let mut mine = self.fork();
                    let before = &before;
                    scope.spawn(move || {
                        let last = mine.walk(branch)?;
                        Ok::<_, RunError>((last, mine.added(before)))
                    })
                })
                .collect();
            running
                .into_iter()
                .map(|handle| match handle.join() {
                    Ok(outcome) => outcome,
                    // Not swallowed: `scope` has already waited on the others.
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect::<Vec<_>>()
        });

        for outcome in outcomes {
            // The first to fail in declaration order, not in time.
            let (_, (produced, keys)) = outcome?;
            self.takes(produced, keys);
        }

        // A wave has no single output.
        Ok(Value::Null)
    }

    /// A copy to walk one branch with: the same clock, and the tables as they are.
    fn fork(&self) -> Walk<'a, 'w> {
        Walk {
            engine: self.engine,
            since: self.since,
            recipe: self.recipe.clone(),
            input: self.input,
            produced: self.produced.clone(),
            keys: self.keys.clone(),
            unneeded: self.unneeded.clone(),
        }
    }

    /// Sends a slice elsewhere with only what it reads and does not produce.
    fn elsewhere(&mut self, host: &Host, inner: &Plan) -> Result<Value, RunError> {
        let transport = self
            .engine
            .transports
            .iter()
            .find(|(known, _)| known == host)
            .map(|(_, transport)| *transport)
            .ok_or_else(|| RunError::NoTransport(host.clone()))?;

        let reads = inner.needs();
        let known: Vec<(NodeId, Value)> = reads
            .iter()
            .filter_map(|id| {
                self.produced
                    .get(id)
                    .map(|value| (id.clone(), value.clone()))
            })
            .collect();
        // The keys of the same set: it names what it produces from what it reads.
        let named: Vec<(NodeId, Keys)> = reads
            .iter()
            .filter_map(|id| self.keys.get(id).map(|key| (id.clone(), key.clone())))
            .collect();

        let cargo = Cargo {
            input: self.input,
            known: &known,
            keys: &named,
            // Travels with no keeper here: the far side may be the keeper.
            graph: self.engine.graph,
        };
        // Attributed here, because here is where the host has a name.
        let attributed = self.engine.watcher.map(|to| Attributed {
            host: host.clone(),
            to,
        });
        let at = self.so_far();
        let began = Instant::now();
        let outcome = transport
            .dispatch(
                inner,
                &cargo,
                attributed.as_ref().map(|one| one as &dyn Watcher),
            )
            .map_err(|source| RunError::Transport {
                host: host.clone(),
                source,
            })?;
        self.saw(|| Fact::Left {
            host: host.clone(),
            began: at,
            took: began.elapsed(),
        });

        self.takes(outcome.produced, outcome.keys);
        Ok(outcome.last)
    }

    /// Runs it, attributing what it says. The engine neither counts nor bounds it.
    fn advance(&self, node: &NodeId, input: Value) -> Result<Value, RunError> {
        let ctx = Ctx {
            device: self.engine.device(node),
        };
        // Around the `forward` only, so the number means the same everywhere.
        let at = self.so_far();
        let began = Instant::now();
        let answer = self.engine.implementation(node)?.forward(&input, &ctx);
        let took = began.elapsed();
        match answer {
            Ok(output) => {
                self.saw(|| Fact::Ran {
                    node: node.clone(),
                    began: at,
                    took,
                    device: self.engine.device(node).cloned(),
                });
                Ok(output)
            }
            Err(source) => {
                // Before the error returns: by then the run is over.
                self.saw(|| Fact::Failed {
                    node: node.clone(),
                    why: source.to_string(),
                });
                Err(RunError::Node {
                    node: node.clone(),
                    source,
                })
            }
        }
    }

    /// What a node receives: the input, that one thing, or a map in edge order.
    fn gather(&self, node: &NodeId, from: &[NodeId]) -> Result<Value, RunError> {
        // The predecessors already ran, so what is missing could not leave its process.
        let recall = |id: &NodeId| {
            self.produced
                .get(id)
                .cloned()
                .ok_or_else(|| RunError::Lost {
                    node: node.clone(),
                    from: id.clone(),
                })
        };
        match from {
            [] => Ok(self.input.clone()),
            [single] => recall(single),
            many => Ok(Value::map(
                many.iter()
                    .map(|id| Ok((id.to_string(), recall(id)?)))
                    .collect::<Result<Vec<_>, RunError>>()?,
            )),
        }
    }

    /// The name this node's output will have, if anybody is keeping anything.
    fn key_for(&self, node: &NodeId, from: &[NodeId]) -> Option<Key> {
        self.recipe
            .as_ref()?
            .key_for(node, from, self.input, &self.keys)
    }

    /// What is kept under this node's name. A keeper that cannot answer recomputes.
    fn recalled(&self, node: &NodeId, key: Option<&Key>) -> Option<Value> {
        let keeper = self.engine.keeper?;
        let key = key?;
        if !self.engine.is_cached(node) {
            return None;
        }
        let kept = match keeper.recall(&[key]) {
            Ok(answers) => answers.into_iter().next().flatten()?,
            Err(why) => {
                eprintln!("what `{node}` produced could not be looked up: {why}");
                return None;
            }
        };

        // The fingerprint is not in the key, so they are compared here.
        if let (Some(declared), Some(written)) =
            (self.engine.fingerprint_of(node), fingerprint(&kept))
            && declared != written
        {
            eprintln!(
                "`{node}` was kept by code fingerprinted `{written}` and this graph declares \
                 `{declared}`: using what is kept, since the fingerprint is not part of the key"
            );
        }
        self.saw(|| Fact::Recalled {
            node: node.clone(),
            key: key.clone(),
        });
        Some(kept.value)
    }

    /// What is kept for each, in one call: a thousand items is a thousand trips.
    fn recalled_items(&self, node: &NodeId, mine: &[Key]) -> Vec<Option<Value>> {
        let nothing = vec![None; mine.len()];
        let Some(keeper) = self.engine.keeper else {
            return nothing;
        };
        if !self.engine.is_cached(node) {
            return nothing;
        }
        match keeper.recall(&mine.iter().collect::<Vec<_>>()) {
            Ok(answers) => answers
                .into_iter()
                .map(|kept| kept.map(|kept| kept.value))
                .collect(),
            Err(why) => {
                eprintln!("what `{node}` produced could not be looked up: {why}");
                nothing
            }
        }
    }

    /// Keeps what this node produced, if it was said to be worth keeping.
    fn keep(&self, node: &NodeId, key: Option<&Key>, output: &Value) {
        let (Some(keeper), Some(key)) = (self.engine.keeper, key) else {
            return;
        };
        if !self.engine.is_cached(node) {
            return;
        }
        let mut meta = vec![(NODE, node.as_str())];
        if let Some(written) = self.engine.fingerprint_of(node) {
            meta.push((FINGERPRINT, written));
        }
        if let Some(fed) = self.recipe.as_ref().and_then(Recipe::input) {
            meta.push((INPUT, fed.as_str()));
        }
        // Dropped and not appended: reading a list of pairs takes the last.
        meta.extend(
            self.engine
                .stamp
                .iter()
                .filter(|(what, _)| !OURS.contains(&what.as_str()))
                .map(|(what, said)| (what.as_str(), said.as_str())),
        );
        match keeper.keep(key, output, &meta) {
            Ok(()) => self.saw(|| Fact::Kept {
                node: node.clone(),
                key: key.clone(),
            }),
            Err(why) => eprintln!("what `{node}` produced could not be kept: {why}"),
        }
    }

    /// How long this walk has been going.
    fn so_far(&self) -> Duration {
        self.since.elapsed()
    }

    /// One fact, if anybody listens.
    fn saw(&self, fact: impl FnOnce() -> Fact) {
        self.engine.saw(fact);
    }
}

/// The ids a walk held before it was let go: what `added` measures against.
pub(super) type Held = (Vec<NodeId>, Vec<NodeId>);

/// What a walk added: what it produced, and what each of those is called.
pub(super) type Added = (Vec<(NodeId, Value)>, Vec<(NodeId, Keys)>);

/// Says where what it is told happened: one wrapper per dispatch, so a third
/// machine still comes out of [`Fact::flattened`] with its route in order.
struct Attributed<'a> {
    host: Host,
    to: &'a dyn Watcher,
}

impl Watcher for Attributed<'_> {
    fn saw(&self, fact: &Fact) {
        self.to.saw(&Fact::Elsewhere {
            host: self.host.clone(),
            saw: Box::new(fact.clone()),
        });
    }
}

/// A table by id, so two runs of the same thing answer with the same bytes.
fn sorted<T>(table: HashMap<NodeId, T>) -> Vec<(NodeId, T)> {
    let mut out: Vec<(NodeId, T)> = table.into_iter().collect();
    out.sort_by(|(a, _), (b, _)| a.cmp(b));
    out
}

/// What was written beside a kept value about the code that produced it.
fn fingerprint(kept: &Kept) -> Option<&str> {
    kept.meta
        .iter()
        .find(|(what, _)| what == FINGERPRINT)
        .map(|(_, written)| written.as_str())
}
