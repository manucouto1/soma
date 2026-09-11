//! What somebody said about a commit: a verdict, a note, a reason for pruning.
//!
//! Nothing is updated: saying something claims the next slot, so two at once
//! both get heard. The verdict is in the record and the prose in a blob, so
//! reading forty commits is one scan.

use serde::{Deserialize, Serialize};
use somatize_store::{Digest, Meta, Store};
use std::collections::BTreeMap;
use std::fmt;

/// Slots to try before giving up. A bound on a race, not on a queue.
const PATIENCE: u32 = 32;

/// What somebody found out about the commit itself. Two, since the rest were
/// about where to go next and are decisions now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Verdict {
    /// Something here was wrong. What is under it is suspect, derived from git.
    Invalid,
    /// Looked at and nothing wrong. Its use is being the last word after an
    /// `invalid`, so a mistaken one does not poison a subtree for good.
    Sound,
}

impl Verdict {
    /// A word no longer read comes back `None`, so an old record is a note.
    pub fn read(said: &str) -> Option<Self> {
        match said {
            "invalid" => Some(Self::Invalid),
            "sound" => Some(Self::Sound),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Invalid => "invalid",
            Self::Sound => "sound",
        }
    }

    /// Whether everything under it inherits doubt.
    pub fn reaches_down(&self) -> bool {
        matches!(self, Self::Invalid)
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One thing somebody said, as it comes back from a scan.
#[derive(Debug, Clone)]
pub struct Saying {
    pub commit: String,
    /// `None` for a note that judged nothing.
    pub verdict: Option<Verdict>,
    pub who: String,
    /// Seconds since the epoch, stamped by the store.
    pub when: u64,
    /// Where the prose is. Not the prose: that is a fetch, and a scan is not.
    pub said: Digest,
    /// Which slot under its commit, so the last word can be found.
    pub nth: u32,
}

/// The sayings of one investigation. `tree` is what lets several share a store.
pub struct Journal<'a> {
    kept: &'a dyn Store,
    tree: String,
}

impl<'a> Journal<'a> {
    pub fn of(tree: impl Into<String>, kept: &'a dyn Store) -> Self {
        Self {
            kept,
            tree: tree.into(),
        }
    }

    /// Where a commit's `nth` saying is bound. `exp/<tree>/<commit>` is a study
    /// name, so trials land underneath with no line of soma changing.
    fn named(&self, commit: &str, nth: u32) -> String {
        format!("exp/{}/{commit}/said/{nth}", self.tree)
    }

    /// Says something about a commit, claiming rather than binding, so two at
    /// once both get heard.
    pub fn say(
        &self,
        commit: &str,
        verdict: Option<Verdict>,
        who: &str,
        prose: &str,
    ) -> Result<u32, Trouble> {
        let said = self.kept.put(prose.as_bytes()).map_err(Trouble::Store)?;
        let first = self.last_of(commit)?.map_or(0, |last| last + 1);
        // The next slot along and not a retry: somebody else's stands in this one.
        for nth in first..first + PATIENCE {
            let meta: Meta = [
                ("what".to_string(), "said".to_string()),
                ("commit".to_string(), commit.to_string()),
                ("who".to_string(), who.to_string()),
            ]
            .into_iter()
            .chain(verdict.map(|one| ("verdict".to_string(), one.to_string())))
            .collect();
            if self
                .kept
                .claim(&self.named(commit, nth), &said, meta)
                .map_err(Trouble::Store)?
            {
                return Ok(nth);
            }
        }
        Err(Trouble::Crowded {
            commit: commit.to_string(),
        })
    }

    /// The highest slot already taken under a commit, if any.
    fn last_of(&self, commit: &str) -> Result<Option<u32>, Trouble> {
        Ok(self
            .all()?
            .iter()
            .filter(|saying| saying.commit == commit)
            .map(|saying| saying.nth)
            .max())
    }

    /// Everything said, oldest first. A scan and no fetches.
    pub fn all(&self) -> Result<Vec<Saying>, Trouble> {
        let under = format!("exp/{}/", self.tree);
        let mut said: Vec<Saying> = self
            .kept
            .bound()
            .map_err(Trouble::Store)?
            .into_iter()
            .filter_map(|bound| {
                // A store holds whatever anybody put in it, so this is a question.
                let rest = bound.name.strip_prefix(&under)?;
                let (commit, nth) = rest.split_once("/said/")?;
                Some(Saying {
                    commit: commit.to_string(),
                    verdict: beside(&bound.meta, "verdict").and_then(Verdict::read),
                    who: beside(&bound.meta, "who").unwrap_or("nobody").to_string(),
                    when: bound.when,
                    said: bound.digest,
                    nth: nth.parse().ok()?,
                })
            })
            .collect();
        said.sort_by_key(|saying| (saying.commit.clone(), saying.nth));
        Ok(said)
    }

    /// Each commit's verdict: the last claimed. A note in between is not one.
    pub fn verdicts(&self) -> Result<BTreeMap<String, Verdict>, Trouble> {
        let mut latest = BTreeMap::new();
        for saying in self.all()? {
            if let Some(verdict) = saying.verdict {
                latest.insert(saying.commit, verdict);
            }
        }
        Ok(latest)
    }

    /// The prose of one saying.
    pub fn read(&self, saying: &Saying) -> Result<String, Trouble> {
        let bytes = self
            .kept
            .get(&saying.said)
            .map_err(Trouble::Store)?
            .unwrap_or_default();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// One field of a record, if it is there.
fn beside<'a>(meta: &'a Meta, what: &str) -> Option<&'a str> {
    meta.iter()
        .find(|(said, _)| said == what)
        .map(|(_, value)| value.as_str())
}

#[derive(Debug)]
pub enum Trouble {
    Store(somatize_store::StoreError),
    /// Thirty-two slots taken at once, which is a race nobody meant to have.
    Crowded {
        commit: String,
    },
}

impl fmt::Display for Trouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Store(why) => write!(f, "the journal could not be reached: {why}"),
            Self::Crowded { commit } => {
                write!(f, "too many people saying things about {commit} at once")
            }
        }
    }
}

impl std::error::Error for Trouble {}
