//! A line of exploration, as data.
//!
//! What `log` prints and what a browser draws are one answer read two ways, so
//! it is worked out once here rather than disagreeing in two places.

use crate::findings::Findings;
use crate::journal::{Journal, Verdict};
use crate::moves::{Course, Moves};
use crate::revision;
use crate::snapshot::{Probing, Snapshot};
use crate::trials::{Goal, Tally, Trials};
use serde::Serialize;
use somatize_store::Store;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// One commit of a line, with everything known about it that is not a step.
#[derive(Debug, Serialize)]
pub struct Stop {
    pub commit: String,
    /// Twelve characters, which is what a person reads.
    pub short: String,
    pub subject: String,
    /// Who it comes from: the DAG's edges, since a range flattens two branches.
    pub parents: Vec<String>,
    /// Whether somebody found something wrong with this commit itself.
    pub verdict: Option<Verdict>,
    /// What the reasoning decided about this line, derived so it reaches what is
    /// hung under it tomorrow. A fork off an abandoned attempt starts clean.
    pub decided: Option<Course>,
    /// Whether something above it is [`Verdict::Invalid`], from git so a later
    /// commit is marked the moment it exists.
    pub doubted: bool,
    /// What was run with this version. Trials are associated with a commit and
    /// not versioned by it, and counting forty of them is one scan.
    pub trials: Tally,
    /// Whether it folds when drawn — pruning is folding, never deleting, and the
    /// rule lives here so the terminal and a view fold the same things.
    pub pruned: bool,
    /// Only here so the one above has something to be compared against.
    pub context: bool,
    /// When it was made, which is not the order a walk arrived in.
    pub when: u64,
}

/// One step: what the edit from `from` to `to` did.
#[derive(Debug, Serialize)]
pub struct Step {
    pub from: String,
    pub to: String,
    #[serde(flatten)]
    pub found: Findings,
    /// What was built differently around the two probes. Usually empty.
    pub drift: Vec<(String, String, String)>,
}

/// A whole line, ready to print or to draw.
#[derive(Debug, Serialize)]
pub struct Walk {
    pub tree: String,
    pub built_from: String,
    pub stops: Vec<Stop>,
    pub steps: Vec<Step>,
}

impl Walk {
    /// The step arriving at that commit, if it has one.
    pub fn step_to(&self, commit: &str) -> Option<&Step> {
        self.steps.iter().find(|step| step.to == commit)
    }
}

/// Whether a stop folds when a pruned line is drawn. What was abandoned folds;
/// what somebody judged **wrong** does not, since that is the reason to look again.
pub fn folds(decided: Option<Course>, judged: Option<Verdict>, doubted: bool) -> bool {
    if !matches!(decided, Some(Course::Abandon) | Some(Course::Superseded)) {
        return false;
    }
    !doubted && !matches!(judged, Some(Verdict::Invalid))
}

/// What it takes to read an investigation: its name, its store, and which way is
/// better. The three travel together, since none means anything without the rest.
pub struct Remembered<'a> {
    pub tree: &'a str,
    pub kept: &'a dyn Store,
    pub goal: Option<Goal>,
}

/// Works out a line. `commits` is `shown` plus the one underneath, probed and
/// never drawn.
pub fn walked(
    repo: &Path,
    known_as: Remembered<'_>,
    probing: &Probing,
    shown: &[String],
    commits: &[String],
    known: &HashMap<&str, Snapshot>,
) -> Result<Walk, Box<dyn std::error::Error>> {
    let Remembered { tree, kept, goal } = known_as;
    // Probing is optional: a repository from before soma has no graph, and then
    // there are stops and no steps.
    let probing = if known.is_empty() && !commits.is_empty() {
        None
    } else {
        if commits
            .iter()
            .any(|commit| !known.contains_key(commit.as_str()))
        {
            return Err("some commit was never probed".into());
        }
        Some(probing)
    };
    let parents: HashMap<String, Vec<String>> =
        revision::parents_of(repo, commits).into_iter().collect();

    // A step is an edge, read off the parents: pairing adjacent entries of a walk
    // would compare three branches with each other.
    let pairs: Vec<(String, String)> = commits
        .iter()
        .flat_map(|commit| {
            parents
                .get(commit)
                .into_iter()
                .flatten()
                .filter(|parent| known.contains_key(parent.as_str()))
                .map(move |parent| (parent.clone(), commit.clone()))
        })
        .collect();
    let found = match probing {
        Some(probing) => probing.compared(known, &pairs)?,
        None => Vec::new(),
    };

    // Descendants worked out over the parents in hand: an ancestry-path question
    // needs a tip, and with three branches it is usually on another one.
    let journal = Journal::of(tree, kept);
    let verdicts = journal.verdicts()?;
    let mut doubted: HashSet<String> = HashSet::new();
    let mut asking: Vec<&String> = verdicts
        .iter()
        .filter(|(_, verdict)| verdict.reaches_down())
        .map(|(commit, _)| commit)
        .collect();
    while let Some(commit) = asking.pop() {
        if !doubted.insert(commit.clone()) {
            continue;
        }
        // Its children: whoever names it as a parent.
        asking.extend(
            parents
                .iter()
                .filter(|(_, of)| of.contains(commit))
                .map(|(child, _)| child),
        );
    }

    // A record draws without its reasoning: day one has no decisions.
    let decided = Moves::of(tree, kept).decided().unwrap_or_default();
    let mut counted = Trials::of(tree, kept)
        .towards(goal)
        .counted()
        .unwrap_or_default();

    let told = revision::told(repo, commits);
    let stops = commits
        .iter()
        .map(|commit| Stop {
            short: commit[..12.min(commit.len())].to_string(),
            when: told.get(commit).map(|(when, _)| *when).unwrap_or_default(),
            subject: told
                .get(commit)
                .map(|(_, said)| said.clone())
                .unwrap_or_default(),
            parents: parents.get(commit).cloned().unwrap_or_default(),
            verdict: verdicts.get(commit).copied(),
            decided: decided.get(commit).copied(),
            pruned: folds(
                decided.get(commit).copied(),
                verdicts.get(commit).copied(),
                doubted.contains(commit),
            ),
            trials: counted.remove(commit).unwrap_or_default(),
            doubted: doubted.contains(commit),
            context: !shown.contains(commit),
            commit: commit.clone(),
        })
        .collect();

    let steps = pairs
        .into_iter()
        .zip(found)
        .map(|((from, to), found)| Step {
            drift: known[from.as_str()]
                .drifted_from(&known[to.as_str()])
                .into_iter()
                .map(|(what, was, is)| (what.to_string(), was, is))
                .collect(),
            from,
            to,
            found,
        })
        .collect();

    Ok(Walk {
        tree: tree.to_string(),
        // Said out loud rather than left blank, which would look like a fault.
        built_from: if probing.is_none() {
            "no probe — this repository does not declare what to build".to_string()
        } else {
            commits
                .first()
                .and_then(|first| known.get(first.as_str()))
                .map(|first| first.built_from.clone())
                .unwrap_or_default()
        },
        stops,
        steps,
    })
}
