//! The engine: walking a [`Plan`] and executing what it says.
//!
//! One thing reaching a node arrives as itself; several arrive as a
//! [`Value::Map`] keyed by who produced each, and aggregating is the node's job.
//! Keys travel in a table beside `produced` and never inside a [`Value`], so the
//! [`Node`](crate::Node) contract does not change.

use crate::{
    Cargo, Checked, Ctx, Device, Fact, Graph, Host, Keeper, Kept, Key, Keys, NodeEntry, NodeError,
    NodeId, Outcome, Plan, Transport, TransportError, Value, Watcher,
};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::time::Instant;

/// What the engine writes beside a kept value. Public: a store outlives a process.
pub const NODE: &str = "node";

/// Which version of the code produced it, beside the value and not in the name.
pub const FINGERPRINT: &str = "fingerprint";

/// What the graph was fed, by content. Written on [`run`](Executor::run) only,
/// since a key does not run backwards and a slice never sees the input.
pub const INPUT: &str = "input";

/// The words the engine writes itself, so a stamp can be refused for clashing.
pub const OURS: [&str; 3] = [NODE, FINGERPRINT, INPUT];

/// Executes plans. A type because executing needs the graph and the transports.
pub struct Executor<'a> {
    /// What exists, where it runs and what is remembered — declared, so it travels.
    graph: &'a Graph<Checked>,
    /// Who hashes and where names end up. Injected, so it does not travel.
    keeper: Option<&'a dyn Keeper>,
    /// Which host it reaches, and how. A list because there are two or three.
    transports: Vec<(Host, &'a dyn Transport)>,
    /// Who is told what happened. Injected, so it does not travel.
    watcher: Option<&'a dyn Watcher>,
    /// Where this walk's timeline starts, so a fact can say when and not only how long.
    since: Option<Instant>,
    /// What else to write beside what this run keeps. See [`stamping`](Self::stamping).
    stamp: Vec<(String, String)>,
    /// The name of the input, worked out once per [`run`](Self::run).
    input: Option<Key>,
}

impl<'a> Executor<'a> {
    /// An executor over this graph, with nothing injected yet.
    pub fn new(graph: &'a Graph<Checked>) -> Self {
        Self {
            graph,
            keeper: None,
            transports: Vec::new(),
            watcher: None,
            since: None,
            stamp: Vec::new(),
            input: None,
        }
    }

    /// The same, with somewhere to keep what it names. Without it, no key at all.
    pub fn keeping(mut self, keeper: &'a dyn Keeper) -> Self {
        self.keeper = Some(keeper);
        self
    }

    /// The same, reaching a host. An unresolved name is [`RunError::NoTransport`].
    pub fn reaching(mut self, host: impl Into<Host>, transport: &'a dyn Transport) -> Self {
        self.transports.push((host.into(), transport));
        self
    }

    /// The same, telling this one what it sees, there and back attributed.
    pub fn watching(mut self, watcher: &'a dyn Watcher) -> Self {
        self.watcher = Some(watcher);
        self
    }

    /// The same, writing this beside everything it keeps: opaque text about the
    /// world outside the graph, which travels with a slice.
    pub fn stamping(mut self, stamp: impl IntoIterator<Item = (String, String)>) -> Self {
        self.stamp = stamp.into_iter().collect();
        self
    }

    /// One fact, if anybody listens. A closure, so an unwatched run costs a branch.
    fn saw(&self, fact: impl FnOnce() -> Fact) {
        if let Some(watcher) = self.watcher {
            watcher.saw(&fact());
        }
    }

    /// Executes the plan; the first failure stops it. The only place a run ends,
    /// since a slice is not a `forward`.
    pub fn run(&self, plan: &Plan, input: Value) -> Result<Value, RunError> {
        let began = Instant::now();
        // `None` with no keeper, or an input that cannot leave: all nameless below.
        let named = self.keeper.and_then(|keeper| keeper.key_of(&input));
        let walking = self.since(began).fed(named);
        let answer = walking.running(plan, input);
        match &answer {
            Ok(_) => walking.saw(|| Fact::Finished {
                took: began.elapsed(),
            }),
            Err(why) => walking.saw(|| Fact::Broke {
                why: why.to_string(),
            }),
        }
        answer
    }

    /// The same with a timeline of its own: a copy, since an executor is shared.
    fn since(&self, began: Instant) -> Self {
        Self {
            graph: self.graph,
            keeper: self.keeper,
            transports: self.transports.clone(),
            watcher: self.watcher,
            since: Some(began),
            stamp: self.stamp.clone(),
            // Not carried: `resume` leaves it empty, a slice's input not being a graph's.
            input: None,
        }
    }

    /// The same walk, knowing what the graph was fed.
    fn fed(mut self, input: Option<Key>) -> Self {
        self.input = input;
        self
    }

    /// How long this walk has been going, or zero if nobody started a clock.
    fn so_far(&self) -> std::time::Duration {
        self.since.map(|began| began.elapsed()).unwrap_or_default()
    }

    /// The walk itself, so the terminal facts wrap one thing and not every return.
    fn running(&self, plan: &Plan, input: Value) -> Result<Value, RunError> {
        let mut produced: HashMap<NodeId, Value> = HashMap::new();
        // The names first, and then what will not be needed because of them.
        let (mut keys, unneeded) = self.foreseen(plan, &input);
        let last = self.walk(plan, &input, &mut produced, &mut keys, &unneeded)?;

        // A graph's output is its leaves': one gives a value, several a map.
        let leaves = terminals(plan);
        Ok(match leaves.as_slice() {
            [] | [_] => last,
            many => Value::map(
                many.iter()
                    .map(|id| {
                        let value = produced
                            .get(id)
                            .cloned()
                            .expect("the walk executed every step of the plan");
                        (id.to_string(), value)
                    })
                    .collect::<Vec<_>>(),
            ),
        })
    }

    /// Executes a slice that knows what came before, as a worker does. `known` and
    /// `named` go in as if produced here, come back in neither, and are id-ordered.
    pub fn resume(
        &self,
        plan: &Plan,
        input: Value,
        known: Vec<(NodeId, Value)>,
        named: Vec<(NodeId, Keys)>,
    ) -> Result<Outcome, RunError> {
        // From its own start: two wall clocks would not have composed.
        let walking = self.since(Instant::now());
        let mut produced: HashMap<NodeId, Value> = known.into_iter().collect();
        let mut keys: HashMap<NodeId, Keys> = named.into_iter().collect();
        let brought: Vec<NodeId> = produced.keys().cloned().collect();
        let named: Vec<NodeId> = keys.keys().cloned().collect();

        // Not pruned: only the sender knows what is read, and it already chose.
        let last = walking.walk(plan, &input, &mut produced, &mut keys, &HashSet::new())?;

        produced.retain(|id, _| !brought.contains(id));
        keys.retain(|id, _| !named.contains(id));
        Ok(Outcome {
            last,
            produced: sorted(produced),
            keys: sorted(keys),
        })
    }

    /// Executes a plan, noting what each node produces, returning the last step's.
    fn walk(
        &self,
        plan: &Plan,
        graph_input: &Value,
        produced: &mut HashMap<NodeId, Value>,
        keys: &mut HashMap<NodeId, Keys>,
        unneeded: &HashSet<NodeId>,
    ) -> Result<Value, RunError> {
        match plan {
            Plan::Empty => Ok(graph_input.clone()),
            // Nothing reads what this makes that is not already kept. Its name
            // is in `keys` regardless, so whoever hit downstream still hits.
            Plan::Execute { node, .. } if unneeded.contains(node) => {
                self.saw(|| Fact::Spared { node: node.clone() });
                Ok(Value::Null)
            }
            Plan::Execute { node, from } if self.maps(node) => {
                self.over_items(node, from, graph_input, produced, keys)
            }
            Plan::Execute { node, from } => {
                // Naming the root is the one place a value is hashed by
                // content; twice would cost exactly what asking early saves.
                let key = match keys.get(node) {
                    Some(Keys::One(named)) => Some(named.clone()),
                    _ => self.key_for(node, from, graph_input, keys),
                };
                if let Some(key) = &key {
                    keys.insert(node.clone(), Keys::One(key.clone()));
                }
                // A hit is the whole point: the node is not advanced, and its
                // input is not even assembled.
                let output = match self.recalled(node, key.as_ref()) {
                    Some(kept) => kept,
                    // Gone between the asking and the reading, and its inputs
                    // were skipped because of the answer that is now missing.
                    None if from.iter().any(|id| unneeded.contains(id)) => {
                        return Err(RunError::Vanished { node: node.clone() });
                    }
                    None => {
                        let input = gather(node, from, graph_input, produced)?;
                        let output = self.advance(node, input)?;
                        self.keep(node, key.as_ref(), &output);
                        output
                    }
                };
                produced.insert(node.clone(), output.clone());
                Ok(output)
            }
            Plan::Sequence(plans) => {
                let mut last = graph_input.clone();
                for plan in plans {
                    last = self.walk(plan, graph_input, produced, keys, unneeded)?;
                }
                Ok(last)
            }
            Plan::Wave(branches) => self.at_once(branches, graph_input, produced, keys, unneeded),
            // A slice nobody needs is a message that is not sent: the whole
            // round trip goes, not just the work at the far end.
            Plan::Remote { inner, .. }
                if inner.steps().all(|step| unneeded.contains(step.node)) =>
            {
                for step in inner.steps() {
                    self.saw(|| Fact::Spared {
                        node: step.node.clone(),
                    });
                }
                Ok(Value::Null)
            }
            Plan::Remote { host, inner } => {
                self.elsewhere(host, inner, graph_input, produced, keys)
            }
        }
    }

    /// Whether this node was declared to map over the items of its input.
    fn maps(&self, node: &NodeId) -> bool {
        self.graph.entry(node).is_some_and(|e| e.mapped)
    }

    /// One step of a mapped node: the items it is missing. Its input is assembled
    /// first, since these names are made out of the items themselves.
    fn over_items(
        &self,
        node: &NodeId,
        from: &[NodeId],
        graph_input: &Value,
        produced: &mut HashMap<NodeId, Value>,
        keys: &mut HashMap<NodeId, Keys>,
    ) -> Result<Value, RunError> {
        let input = gather(node, from, graph_input, produced)?;
        let Value::List(items) = &input else {
            return Err(RunError::NotItems {
                node: node.clone(),
                given: input.type_name().to_string(),
            });
        };

        let mine = self.keys_for_items(node, from, items, keys);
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

        let mut out = Vec::with_capacity(items.len());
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
            keys.insert(node.clone(), Keys::PerItem(mine));
        }
        produced.insert(node.clone(), output.clone());
        Ok(output)
    }

    /// One name per item, built from those above or hashed by content — a
    /// position would not make the same document in another list the same item.
    fn keys_for_items(
        &self,
        node: &NodeId,
        from: &[NodeId],
        items: &[Value],
        keys: &HashMap<NodeId, Keys>,
    ) -> Option<Vec<Key>> {
        let (keeper, entry) = (self.keeper?, self.graph.entry(node)?);
        let identity = entry.identity.as_deref()?;
        let above: Vec<Key> = match from {
            [one] => match keys.get(one) {
                Some(Keys::PerItem(each)) if each.len() == items.len() => each.clone(),
                _ => items
                    .iter()
                    .map(|item| keeper.key_of(item))
                    .collect::<Option<Vec<_>>>()?,
            },
            _ => items
                .iter()
                .map(|item| keeper.key_of(item))
                .collect::<Option<Vec<_>>>()?,
        };
        Some(
            above
                .iter()
                .map(|one| {
                    keeper.combine(&[
                        identity,
                        entry.state().unwrap_or(""),
                        entry.salt().unwrap_or(""),
                        one.as_str(),
                    ])
                })
                .collect(),
        )
    }

    /// What is kept for each, in one call: a thousand items is a thousand trips.
    fn recalled_items(&self, node: &NodeId, mine: &[Key]) -> Vec<Option<Value>> {
        let nothing = vec![None; mine.len()];
        let Some(keeper) = self.keeper else {
            return nothing;
        };
        if !self.is_cached(node) {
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

    /// Launches a wave's branches at once. Being components they are disjoint, so
    /// merging clobbers nothing and there is no lock.
    fn at_once(
        &self,
        branches: &[Plan],
        graph_input: &Value,
        produced: &mut HashMap<NodeId, Value>,
        keys: &mut HashMap<NodeId, Keys>,
        unneeded: &HashSet<NodeId>,
    ) -> Result<Value, RunError> {
        let earlier: &HashMap<NodeId, Value> = produced;
        let named: &HashMap<NodeId, Keys> = keys;
        let outcomes = std::thread::scope(|scope| {
            let running: Vec<_> = branches
                .iter()
                .map(|branch| {
                    scope.spawn(move || {
                        let mut mine = earlier.clone();
                        let mut mine_keys = named.clone();
                        let last =
                            self.walk(branch, graph_input, &mut mine, &mut mine_keys, unneeded)?;
                        mine.retain(|id, _| !earlier.contains_key(id));
                        mine_keys.retain(|id, _| !named.contains_key(id));
                        Ok::<_, RunError>((last, mine, mine_keys))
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
            let (_, mine, mine_keys) = outcome?;
            produced.extend(mine);
            keys.extend(mine_keys);
        }

        // A wave has no single output.
        Ok(Value::Null)
    }

    /// Sends a slice elsewhere with only what it reads and does not produce.
    fn elsewhere(
        &self,
        host: &Host,
        inner: &Plan,
        graph_input: &Value,
        produced: &mut HashMap<NodeId, Value>,
        keys: &mut HashMap<NodeId, Keys>,
    ) -> Result<Value, RunError> {
        let transport = self
            .transports
            .iter()
            .find(|(known, _)| known == host)
            .map(|(_, transport)| *transport)
            .ok_or_else(|| RunError::NoTransport(host.clone()))?;

        let reads = needs(inner);
        let known: Vec<(NodeId, Value)> = reads
            .iter()
            .filter_map(|id| produced.get(id).map(|value| (id.clone(), value.clone())))
            .collect();
        // The keys of the same set: it names what it produces from what it reads.
        let named: Vec<(NodeId, Keys)> = reads
            .iter()
            .filter_map(|id| keys.get(id).map(|key| (id.clone(), key.clone())))
            .collect();

        let cargo = Cargo {
            input: graph_input,
            known: &known,
            keys: &named,
            // Travels with no keeper here: the far side may be the keeper.
            graph: self.graph,
        };
        // Attributed here, because here is where the host has a name.
        let attributed = self.watcher.map(|to| Attributed {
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

        produced.extend(outcome.produced);
        keys.extend(outcome.keys);
        Ok(outcome.last)
    }

    /// Runs it, attributing what it says. The engine neither counts nor bounds it.
    fn advance(&self, node: &NodeId, input: Value) -> Result<Value, RunError> {
        let ctx = Ctx {
            device: self.device(node),
        };
        // Around the `forward` only, so the number means the same everywhere.
        let at = self.so_far();
        let began = Instant::now();
        let answer = self.implementation(node)?.forward(&input, &ctx);
        let took = began.elapsed();
        match answer {
            Ok(output) => {
                self.saw(|| Fact::Ran {
                    node: node.clone(),
                    began: at,
                    took,
                    device: self.device(node).cloned(),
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

    /// The name this node's output will have before it has one. `None` if any
    /// ingredient is missing, which means nothing below it can be kept either.
    fn key_for(
        &self,
        node: &NodeId,
        from: &[NodeId],
        graph_input: &Value,
        keys: &HashMap<NodeId, Keys>,
    ) -> Option<Key> {
        let (keeper, entry) = (self.keeper?, self.graph.entry(node)?);
        let identity = entry.identity.as_deref()?;
        let keeper: &dyn Keeper = keeper;
        // Reuses `run`'s digest of the input: weighing a 19 MB batch twice is
        // 245 ms where CU24 measured 121, which is what asking early saves.
        let above: Vec<Key> = match from {
            [] => vec![match &self.input {
                Some(named) => named.clone(),
                None => keeper.key_of(graph_input)?,
            }],
            many => many
                .iter()
                .map(|id| keys.get(id).map(|keys| whole(keeper, keys)))
                .collect::<Option<Vec<_>>>()?,
        };

        // Empty for an unfrozen node, which is never kept anyway.
        let mut parts = vec![
            identity,
            entry.declaration.as_deref().unwrap_or(""),
            entry.state().unwrap_or(""),
            entry.salt().unwrap_or(""),
        ];
        parts.extend(above.iter().map(Key::as_str));
        Some(keeper.combine(&parts))
    }

    /// The names the plan will produce, and what will not have to produce them:
    /// name all, ask [`present`](Keeper::present), then walk back from the leaves.
    pub fn foreseen(
        &self,
        plan: &Plan,
        graph_input: &Value,
    ) -> (HashMap<NodeId, Keys>, HashSet<NodeId>) {
        let nothing = (HashMap::new(), HashSet::new());
        let Some(keeper) = self.keeper else {
            return nothing;
        };

        // Plan order is topological, so a predecessor's name is always in hand.
        let mut named: HashMap<NodeId, Keys> = HashMap::new();
        let mut asked: Vec<(NodeId, Key)> = Vec::new();
        for step in plan.steps() {
            if self.maps(step.node) {
                continue;
            }
            let Some(key) = self.key_for(step.node, step.from, graph_input, &named) else {
                continue;
            };
            if self.is_cached(step.node) {
                asked.push((step.node.clone(), key.clone()));
            }
            named.insert(step.node.clone(), Keys::One(key));
        }
        if asked.is_empty() {
            return (named, HashSet::new());
        }

        let keys: Vec<&Key> = asked.iter().map(|(_, key)| key).collect();
        let there = match keeper.present(&keys) {
            Ok(there) => there,
            // A keeper that cannot answer just means nothing is skipped.
            Err(why) => {
                eprintln!("what is already kept could not be looked up: {why}");
                return (named, HashSet::new());
            }
        };
        let kept: HashSet<&NodeId> = asked
            .iter()
            .zip(&there)
            .filter(|(_, there)| **there)
            .map(|((node, _), _)| node)
            .collect();

        let mut needed: HashSet<NodeId> = HashSet::new();
        let mut asking: Vec<NodeId> = terminals(plan);
        while let Some(node) = asking.pop() {
            if !needed.insert(node.clone()) || kept.contains(&node) {
                continue;
            }
            for step in plan.steps().filter(|step| *step.node == node) {
                asking.extend(step.from.iter().cloned());
            }
        }
        let unneeded = plan
            .steps()
            .map(|step| step.node)
            .filter(|node| !needed.contains(*node))
            .cloned()
            .collect();
        (named, unneeded)
    }

    /// What is kept under this node's name. A keeper that cannot answer recomputes.
    fn recalled(&self, node: &NodeId, key: Option<&Key>) -> Option<Value> {
        let keeper = self.keeper?;
        let key = key?;
        if !self.is_cached(node) {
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
        if let (Some(declared), Some(written)) = (self.fingerprint_of(node), fingerprint(&kept))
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

    /// Keeps what this node produced, if it was said to be worth keeping.
    fn keep(&self, node: &NodeId, key: Option<&Key>, output: &Value) {
        let (Some(keeper), Some(key)) = (self.keeper, key) else {
            return;
        };
        if !self.is_cached(node) {
            return;
        }
        let mut meta = vec![(NODE, node.as_str())];
        if let Some(written) = self.fingerprint_of(node) {
            meta.push((FINGERPRINT, written));
        }
        if let Some(fed) = &self.input {
            meta.push((INPUT, fed.as_str()));
        }
        // Dropped and not appended: reading a list of pairs takes the last.
        meta.extend(
            self.stamp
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

    /// Where this node was said to run. Unsaid means wherever it lands.
    fn device(&self, node: &NodeId) -> Option<&'a Device> {
        self.graph.entry(node).and_then(|e| e.device.as_ref())
    }

    /// What implements this node, as the graph has it.
    fn implementation(
        &self,
        node: &NodeId,
    ) -> Result<&'a std::sync::Arc<dyn crate::Node>, RunError> {
        self.graph
            .implementation(node)
            .ok_or_else(|| RunError::NoImplementation(node.clone()))
    }

    fn entry(&self, node: &NodeId) -> Option<&'a NodeEntry> {
        self.graph.entry(node)
    }

    fn is_cached(&self, node: &NodeId) -> bool {
        self.entry(node).is_some_and(|e| e.cached.is_some())
    }

    fn fingerprint_of(&self, node: &NodeId) -> Option<&'a str> {
        self.entry(node)?.fingerprint.as_deref()
    }
}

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

/// Why the execution stopped: the implementations' failures, the structural ones
/// having been ruled out in [`compile`](crate::compile).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunError {
    /// The plan names a node nobody said what implements.
    NoImplementation(NodeId),
    /// The node failed.
    Node {
        /// Where it happened.
        node: NodeId,
        /// What it said.
        source: NodeError,
    },
    /// The plan sends a slice to a host nobody knows how to reach.
    NoTransport(Host),
    /// The transport could not carry the slice, or what ran there failed.
    Transport {
        /// Which host it was bound for.
        host: Host,
        /// What the transport said.
        source: TransportError,
    },
    /// A mapped node was handed something that is not a list, or answered one.
    NotItems {
        /// Which node.
        node: NodeId,
        /// And what arrived instead.
        given: String,
    },
    /// A mapped node answered a different number of items than it was handed.
    Uncounted {
        /// Which node.
        node: NodeId,
        /// How many items it was handed.
        asked: usize,
        /// And how many came back.
        answered: usize,
    },
    /// Kept when the store was asked and gone when read, with its inputs skipped.
    Vanished {
        /// The one with nothing left to run.
        node: NodeId,
    },
    /// A step reads what another produced, and it never came back from where it ran.
    Lost {
        /// The one that cannot be assembled.
        node: NodeId,
        /// What it was reading.
        from: NodeId,
    },
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoImplementation(id) => {
                write!(f, "node `{id}` has no registered implementation")
            }
            Self::Node { node, source } => write!(f, "node `{node}` failed: {source}"),
            Self::NotItems { node, given } => write!(
                f,
                "`{node}` maps over the items of its input, so what reaches it and \
                 what it answers with are lists; a `{given}` is one thing and has \
                 no items. Either it does not map, or whoever feeds it should be \
                 handing it a list"
            ),
            Self::Uncounted {
                node,
                asked,
                answered,
            } => write!(
                f,
                "`{node}` was handed {asked} items and answered with {answered}: a \
                 node that maps gives back one for each, in order, or nobody can \
                 tell which answer belongs to which item"
            ),
            Self::NoTransport(host) => write!(
                f,
                "there is a slice placed on `{host}` and this executor cannot reach it"
            ),
            Self::Transport { host, source } => write!(f, "carrying a slice to `{host}`: {source}"),
            Self::Vanished { node } => write!(
                f,
                "what was kept for `{node}` was there when the store was asked and gone when \
                 it was read, and what feeds it was not run because of that answer. Nothing \
                 was lost — run it again"
            ),
            Self::Lost { node, from } => write!(
                f,
                "`{node}` reads what `{from}` produced, and that stayed where it ran: \
                 only what can leave a process comes back from one"
            ),
        }
    }
}

impl std::error::Error for RunError {}

/// What a node receives: the input, that one thing, or a map in edge order.
fn gather(
    node: &NodeId,
    from: &[NodeId],
    graph_input: &Value,
    produced: &HashMap<NodeId, Value>,
) -> Result<Value, RunError> {
    // The predecessors already ran, so what is missing could not leave its process.
    let recall = |id: &NodeId| {
        produced.get(id).cloned().ok_or_else(|| RunError::Lost {
            node: node.clone(),
            from: id.clone(),
        })
    };
    match from {
        [] => Ok(graph_input.clone()),
        [single] => recall(single),
        many => Ok(Value::map(
            many.iter()
                .map(|id| Ok((id.to_string(), recall(id)?)))
                .collect::<Result<Vec<_>, RunError>>()?,
        )),
    }
}

/// One name for what a node produced, be it one or a thousand.
fn whole(keeper: &dyn Keeper, keys: &Keys) -> Key {
    match keys {
        Keys::One(key) => key.clone(),
        Keys::PerItem(each) => keeper.combine(&each.iter().map(Key::as_str).collect::<Vec<_>>()),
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

/// What this plan reads and does not produce: what has to travel with it.
fn needs(plan: &Plan) -> Vec<NodeId> {
    let produced: Vec<&NodeId> = plan.steps().map(|step| step.node).collect();
    let mut out: Vec<NodeId> = Vec::new();
    for id in plan.steps().flat_map(|step| step.from) {
        if !produced.contains(&id) && !out.contains(id) {
            out.push(id.clone());
        }
    }
    out
}

/// The plan's nodes whose output no other node reads: the leaves.
fn terminals(plan: &Plan) -> Vec<NodeId> {
    let consumed: Vec<&NodeId> = plan.steps().flat_map(|step| step.from).collect();
    plan.steps()
        .map(|step| step.node)
        .filter(|node| !consumed.contains(node))
        .cloned()
        .collect()
}
