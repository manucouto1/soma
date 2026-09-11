//! What a node's output will be called, before it has one.
//!
//! The recipe is `identity | declaration | state | salt | the keys above`, so
//! only a root hashes content and everything else is a name made out of names.
//! It asks a [`Keeper`] to hash and to say what is already there; it never
//! reads a value and never keeps one, which is why naming costs no store.

use crate::{Checked, Graph, Keeper, Key, Keys, NodeId, Plan, Value};
use std::collections::{HashMap, HashSet};

/// Names what a graph produces. One per run: it holds the name of the input.
#[derive(Clone)]
pub struct Recipe<'a> {
    /// What exists and what was said about each node — half of every recipe.
    graph: &'a Graph<Checked>,
    /// Who hashes. The core computes no digest of its own.
    keeper: &'a dyn Keeper,
    /// The name of the input, hashed once — weighing a 19 MB batch twice is
    /// 245 ms where CU24 measured 121, which is what asking early saves.
    input: Option<Key>,
}

impl<'a> Recipe<'a> {
    /// The recipes of this graph, hashed by this keeper. Nothing fed yet, which
    /// is a slice's case: its input is not a graph's.
    pub fn over(graph: &'a Graph<Checked>, keeper: &'a dyn Keeper) -> Self {
        Self {
            graph,
            keeper,
            input: None,
        }
    }

    /// The same, knowing what the graph was fed. `None` for an input that
    /// cannot leave the process, which leaves everything below it nameless.
    pub fn fed(mut self, input: &Value) -> Self {
        self.input = self.keeper.key_of(input);
        self
    }

    /// The name this node's output will have before it has one. `None` if any
    /// ingredient is missing, which means nothing below it can be kept either.
    pub fn key_for(
        &self,
        node: &NodeId,
        from: &[NodeId],
        graph_input: &Value,
        keys: &HashMap<NodeId, Keys>,
    ) -> Option<Key> {
        let entry = self.graph.entry(node)?;
        let identity = entry.identity.as_deref()?;
        let above: Vec<Key> = match from {
            [] => vec![match &self.input {
                Some(named) => named.clone(),
                None => self.keeper.key_of(graph_input)?,
            }],
            many => many
                .iter()
                .map(|id| keys.get(id).map(|keys| self.whole(keys)))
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
        Some(self.keeper.combine(&parts))
    }

    /// One name per item, built from those above or hashed by content — a
    /// position would not make the same document in another list the same item.
    pub fn keys_for_items(
        &self,
        node: &NodeId,
        from: &[NodeId],
        items: &[Value],
        keys: &HashMap<NodeId, Keys>,
    ) -> Option<Vec<Key>> {
        let entry = self.graph.entry(node)?;
        let identity = entry.identity.as_deref()?;
        let above: Vec<Key> = match from {
            [one] => match keys.get(one) {
                Some(Keys::PerItem(each)) if each.len() == items.len() => each.clone(),
                _ => self.each_by_content(items)?,
            },
            _ => self.each_by_content(items)?,
        };
        Some(
            above
                .iter()
                .map(|one| {
                    self.keeper.combine(&[
                        identity,
                        entry.state().unwrap_or(""),
                        entry.salt().unwrap_or(""),
                        one.as_str(),
                    ])
                })
                .collect(),
        )
    }

    /// The names the plan will produce, and what will not have to produce them:
    /// name all, ask [`present`](Keeper::present), then walk back from the leaves.
    pub fn foreseen(
        &self,
        plan: &Plan,
        graph_input: &Value,
    ) -> (HashMap<NodeId, Keys>, HashSet<NodeId>) {
        // Plan order is topological, so a predecessor's name is always in hand.
        let mut named: HashMap<NodeId, Keys> = HashMap::new();
        let mut asked: Vec<(NodeId, Key)> = Vec::new();
        for step in plan.steps() {
            // A mapped node is absent, which means *cannot tell* and never *did not change*.
            if self.graph.entry(step.node).is_some_and(|e| e.mapped) {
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
        let there = match self.keeper.present(&keys) {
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

        (named, plan.unneeded(&kept))
    }

    /// One name for what a node produced, be it one or a thousand.
    pub fn whole(&self, keys: &Keys) -> Key {
        match keys {
            Keys::One(key) => key.clone(),
            Keys::PerItem(each) => self
                .keeper
                .combine(&each.iter().map(Key::as_str).collect::<Vec<_>>()),
        }
    }

    /// The name of what the graph was fed, if it has one.
    pub fn input(&self) -> Option<&Key> {
        self.input.as_ref()
    }

    /// Whether this node's output was said to be worth keeping.
    fn is_cached(&self, node: &NodeId) -> bool {
        self.graph.entry(node).is_some_and(|e| e.is_cached())
    }

    /// Each item named by what it holds, or nothing if one of them cannot travel.
    fn each_by_content(&self, items: &[Value]) -> Option<Vec<Key>> {
        items
            .iter()
            .map(|item| self.keeper.key_of(item))
            .collect::<Option<Vec<_>>>()
    }
}
