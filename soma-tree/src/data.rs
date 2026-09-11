//! What data sits under each version, attributed with no index to keep: a probe
//! already says what every node's answer will be called. *By key* is exact but
//! computed against the probing environment; *by fingerprint* answers about old
//! data. What belongs to no version comes out anyway, saying so.

use crate::snapshot::Snapshot;
use somatize_core::Key;
use somatize_store::{Bound, Store};
use std::collections::{BTreeMap, HashMap};

/// How a value was found to belong to a version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum How {
    /// Named as that version names that node: the value it would ask for.
    Named,
    /// Produced by that version's code, so it survives that environment going.
    Written,
}

/// A value in the store, and which version it turned out to be from.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Belongs {
    /// The name it is bound under in the store.
    pub name: String,
    /// Which node produced it, if that was said.
    pub node: Option<String>,
    /// Which version of the code, if that was said.
    pub fingerprint: Option<String>,
    /// With what input, by the name its content has.
    pub input: Option<String>,
    /// Against what environment, by its short name.
    pub environment: Option<String>,
    /// When it was bound, in seconds since the epoch.
    pub when: u64,
    /// Which commits it is from, and how known. Empty means none nameable here.
    pub of: BTreeMap<String, How>,
}

impl Belongs {
    /// From none of the versions asked about, which is not the same as spare.
    pub fn is_nobodys(&self) -> bool {
        self.of.is_empty()
    }
}

/// What is in the store, attributed. One walk and not one blob read.
pub fn under(
    store: &dyn Store,
    known: &HashMap<&str, Snapshot>,
) -> Result<Vec<Belongs>, Box<dyn std::error::Error>> {
    // Inverted once: per value it would be the same work thousands of times.
    let mut by_name: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut by_code: HashMap<(&str, &str), Vec<&str>> = HashMap::new();
    let names: Vec<(&str, BTreeMap<String, String>)> = known
        .iter()
        .map(|(commit, taken)| (*commit, taken.names()))
        .collect();
    let codes: Vec<(&str, BTreeMap<String, String>)> = known
        .iter()
        .map(|(commit, taken)| (*commit, taken.fingerprints()))
        .collect();
    // A key names the recipe and a name where it is bound: the store translates.
    let bound_as: Vec<(&str, Vec<String>)> = names
        .iter()
        .map(|(commit, said)| {
            (
                *commit,
                said.values()
                    .map(|key| somatize_store::name_of(&Key::new(key.clone())))
                    .collect(),
            )
        })
        .collect();
    for (commit, said) in &bound_as {
        for name in said {
            by_name.entry(name.as_str()).or_default().push(commit);
        }
    }
    for (commit, said) in &codes {
        for (node, written) in said {
            by_code
                .entry((node.as_str(), written.as_str()))
                .or_default()
                .push(commit);
        }
    }

    let mut said: Vec<Belongs> = store
        .bound()?
        .into_iter()
        .filter(|bound| !bookkeeping(bound))
        .map(|bound| {
            let meta = |what: &str| {
                bound
                    .meta
                    .iter()
                    .find(|(said, _)| said == what)
                    .map(|(_, told)| told.clone())
            };
            let (node, fingerprint) = (meta(somatize_core::NODE), meta(somatize_core::FINGERPRINT));
            let mut of: BTreeMap<String, How> = BTreeMap::new();
            // Fingerprint first, so the stronger `Named` wins where both hold.
            if let (Some(node), Some(written)) = (&node, &fingerprint) {
                for commit in by_code
                    .get(&(node.as_str(), written.as_str()))
                    .into_iter()
                    .flatten()
                {
                    of.insert((*commit).to_string(), How::Written);
                }
            }
            for commit in by_name.get(bound.name.as_str()).into_iter().flatten() {
                of.insert((*commit).to_string(), How::Named);
            }
            Belongs {
                name: bound.name.clone(),
                node,
                fingerprint,
                input: meta(somatize_core::INPUT),
                environment: meta(ENVIRONMENT),
                when: bound.when,
                of,
            }
        })
        .collect();
    said.sort_by(|a, b| (b.when, &a.name).cmp(&(a.when, &b.name)));
    Ok(said)
}

/// What a value's environment is called in its `meta`. The word is
/// `somatize._environment`'s, so it is not among the core's constants.
pub const ENVIRONMENT: &str = "env";

/// The bookkeeping of whoever looks, not a run's data. Everything else is data,
/// unowned included — filtering to the recognised would hide the case that matters.
fn bookkeeping(bound: &Bound) -> bool {
    ["exp/", "snapshot:", "env/"]
        .iter()
        .any(|prefix| bound.name.starts_with(prefix))
}
