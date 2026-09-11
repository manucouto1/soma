//! What a graph was at one commit: the probe's answer, typed.
//!
//! `src/soma_tree_probe.py` is the contract and this is a reader of it.

use crate::findings::Findings;
use serde::Deserialize;
use somatize_store::{Digest, Meta, Store};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::Path;
use std::process::Command;

/// A graph as one checkout had it.
#[derive(Debug, Deserialize, serde::Serialize)]
pub struct Snapshot {
    /// What checkout this was, for saying so afterwards.
    pub commit: String,
    /// The `module:function` that built it.
    pub built_from: String,
    /// `"sentinel"` when no real input was hashed. Two taken differently have
    /// everything moved and nothing saying why.
    pub input: String,
    /// The interpreter and distributions, which is the axis git does not cover.
    /// Not part of the recipe: two probes months apart should disagree out loud.
    #[serde(default)]
    pub environment: BTreeMap<String, String>,
    /// `foreseen.snapshot`'s answer, opaque: reading its insides here would be a
    /// second model with a delay on it.
    pub snapshot: serde_json::Value,
    /// The class behind each node, read while the graph existed: the worktree it
    /// came from is removed minutes later.
    #[serde(default)]
    pub code: BTreeMap<String, Written>,
    /// What each node holds, which is usually what the experiment is about. The
    /// **declared** composition, since nothing is run here.
    #[serde(default)]
    pub inside: serde_json::Value,
    /// What files each node is made of: the closure soma's fingerprint already
    /// walked, said out loud. Paths only — the source is fetched when opened.
    #[serde(default)]
    pub reaches: serde_json::Value,
    /// Where each node runs, what is kept, what is frozen, and in what order.
    /// Opaque: the vocabulary is soma's and it only has to reach whoever draws.
    #[serde(default)]
    pub architecture: serde_json::Value,
    /// The code that declares the graph, which is the one part no class says:
    /// without it the topology is only ever seen drawn. `None` if unreadable.
    #[serde(default)]
    pub declaring: Option<Written>,
    /// Nodes named by their items' content, so a report can say *cannot tell*.
    #[serde(default)]
    pub mapped: Vec<String>,
    /// What would not run, something under it being kept. Empty without a store.
    #[serde(default)]
    pub unneeded: Vec<String>,
}

impl Snapshot {
    /// What each node's answer will be called: a name used **as a name**, which
    /// is what it is published for. A missing one reads *cannot tell*.
    pub fn names(&self) -> BTreeMap<String, String> {
        read_map(&self.snapshot, "names")
    }

    /// What version of the code each node had. Survives what a key does not,
    /// being written beside the value by whoever ran rather than recomputed.
    pub fn fingerprints(&self) -> BTreeMap<String, String> {
        read_map(&self.snapshot, "fingerprints")
    }

    /// What was built differently around the two. Usually nothing, unless a
    /// cached probe from months ago is being read against a fresh one.
    pub fn drifted_from<'a>(&'a self, other: &'a Self) -> Vec<(&'a str, String, String)> {
        let absent = "—".to_string();
        let mut said: Vec<(&str, String, String)> = Vec::new();
        for name in self.environment.keys().chain(other.environment.keys()) {
            let (was, is) = (self.environment.get(name), other.environment.get(name));
            if was != is && !said.iter().any(|(said, _, _)| said == name) {
                said.push((
                    name.as_str(),
                    was.cloned().unwrap_or(absent.clone()),
                    is.cloned().unwrap_or(absent.clone()),
                ));
            }
        }
        said
    }
}

/// A `{text: text}` from the model's answer, or nothing — an old probe is still
/// a good answer to everything else.
fn read_map(said: &serde_json::Value, what: &str) -> BTreeMap<String, String> {
    said.get(what)
        .and_then(|found| found.as_object())
        .map(|found| {
            found
                .iter()
                .filter_map(|(node, told)| Some((node.clone(), told.as_str()?.to_string())))
                .collect()
        })
        .unwrap_or_default()
}

/// One node's class, as it was at that commit.
#[derive(Debug, Deserialize, serde::Serialize)]
pub struct Written {
    /// Relative to the checkout. `None` for a class with no file behind it.
    pub file: Option<String>,
    /// Where the class starts, so an editor can open at it.
    pub line: u32,
    /// `None` when reading it is opening a file, not glancing at a panel.
    pub source: Option<String>,
    pub lines: u32,
}

/// What a probe needs that is the same for every commit, so a call says only
/// what varies.
pub struct Probing<'a> {
    pub python: &'a Path,
    pub probe: &'a Path,
    pub build: &'a str,
    /// Handed to the probe to say what is computed. Not where snapshots live.
    pub store: Option<&'a Path>,
    pub given: Option<&'a Path>,
    /// What identifies this probing but the commit, **the probe's own source
    /// included**: the day it learned to read attributes, every older one was wrong.
    pub recipe: Digest,
}

impl Probing<'_> {
    /// Where this checkout's snapshot is kept: content-addressed and immutable.
    pub fn named(&self, commit: &str) -> String {
        format!("snapshot:{commit}:{}", self.recipe)
    }

    /// What is already probed, without a checkout: a walk asks this of every
    /// commit first, which on a line looked at once is no worktrees at all.
    pub fn recalled(&self, kept: &dyn Store, commit: &str) -> Option<Snapshot> {
        match recall(kept, &self.named(commit)) {
            Ok(snapshot) => snapshot,
            Err(why) => {
                eprintln!("what was already probed could not be looked up: {why}");
                None
            }
        }
    }

    /// The snapshot for this checkout. A store that cannot answer is not the end
    /// of it: the probe is asked instead and the trouble said out loud.
    pub fn remembered(
        &self,
        kept: &dyn Store,
        working: &Path,
        commit: &str,
    ) -> Result<Snapshot, Trouble> {
        let name = self.named(commit);
        match recall(kept, &name) {
            Ok(Some(snapshot)) => return Ok(snapshot),
            Ok(None) => {}
            Err(why) => eprintln!("what was already probed could not be looked up: {why}"),
        }

        let (snapshot, bytes) = self.taken(working, commit)?;
        if let Err(why) = keep(kept, &name, &bytes, commit, self.build) {
            eprintln!("this probe could not be kept for next time: {why}");
        }
        Ok(snapshot)
    }

    /// What the edit did, per pair of `(older, newer)` — pairs and not a list,
    /// since a step is an edge. One subprocess for the whole walk.
    pub fn compared(
        &self,
        taken: &HashMap<&str, Snapshot>,
        pairs: &[(String, String)],
    ) -> Result<Vec<Findings>, Trouble> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let garbled = |why: serde_json::Error| Trouble::Garbled {
            commit: "comparing".into(),
            why: why.to_string(),
        };
        let asked = serde_json::json!({"snapshots": taken, "pairs": pairs})
            .to_string()
            .into_bytes();
        let written = tempfile::tempdir().map_err(|why| Trouble::Garbled {
            commit: "comparing".into(),
            why: why.to_string(),
        })?;
        let at = written.path().join("asked.json");
        std::fs::write(&at, &asked).map_err(|why| Trouble::Garbled {
            commit: "comparing".into(),
            why: why.to_string(),
        })?;

        let said = Command::new(self.python)
            .arg(self.probe)
            .arg("--compare")
            .arg(&at)
            .output()
            .map_err(|why| Trouble::Unreachable {
                python: self.python.display().to_string(),
                why: why.to_string(),
            })?;
        if !said.status.success() {
            return Err(Trouble::Refused {
                commit: "comparing".into(),
                said: String::from_utf8_lossy(&said.stderr).trim().to_string(),
            });
        }
        serde_json::from_slice(&said.stdout).map_err(garbled)
    }

    /// Whether an edit survives: it parses, lints, builds and runs — asked in the
    /// same tree a fork would commit, so a green light is about what would land.
    pub fn checked(&self, working: &Path, node: &str) -> Result<serde_json::Value, Trouble> {
        let mut asking = Command::new(self.python);
        asking
            .arg(self.probe)
            .arg("--build")
            .arg(self.build)
            .arg("--check")
            .arg(node)
            .current_dir(working);
        if let Some(store) = self.store {
            asking.arg("--store").arg(store);
        }
        if let Some(given) = self.given {
            asking.arg("--input").arg(given);
        }
        let said = asking.output().map_err(|why| Trouble::Unreachable {
            python: self.python.display().to_string(),
            why: why.to_string(),
        })?;
        if !said.status.success() {
            return Err(Trouble::Refused {
                commit: node.to_string(),
                said: String::from_utf8_lossy(&said.stderr).trim().to_string(),
            });
        }
        serde_json::from_slice(&said.stdout).map_err(|why| Trouble::Garbled {
            commit: node.to_string(),
            why: why.to_string(),
        })
    }

    /// The same source formatted by `ruff`, or back untouched with a reason:
    /// something that looks formatted and is not is worse than a refusal.
    pub fn prettified(&self, source: &str) -> Result<serde_json::Value, Trouble> {
        use std::io::Write as _;
        let mut running = Command::new(self.python)
            .arg(self.probe)
            .args(["--build", "x:y", "--format"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|why| Trouble::Unreachable {
                python: self.python.display().to_string(),
                why: why.to_string(),
            })?;
        let asked = |why: String| Trouble::Garbled {
            commit: "formatting".into(),
            why,
        };
        running
            .stdin
            .take()
            .ok_or_else(|| asked("no stdin".into()))?
            .write_all(source.as_bytes())
            .map_err(|why| asked(why.to_string()))?;
        let said = running
            .wait_with_output()
            .map_err(|why| asked(why.to_string()))?;
        serde_json::from_slice(&said.stdout).map_err(|why| asked(why.to_string()))
    }

    /// Runs the probe in a checkout and reads its bytes. A subprocess and not a
    /// call: the graph exists only against the soma that checkout pins.
    pub fn taken(&self, working: &Path, commit: &str) -> Result<(Snapshot, Vec<u8>), Trouble> {
        let mut asking = Command::new(self.python);
        asking
            .arg(self.probe)
            .arg("--build")
            .arg(self.build)
            .arg("--commit")
            .arg(commit)
            .current_dir(working);
        if let Some(store) = self.store {
            asking.arg("--store").arg(store);
        }
        if let Some(given) = self.given {
            asking.arg("--input").arg(given);
        }
        let said = asking.output().map_err(|why| Trouble::Unreachable {
            python: self.python.display().to_string(),
            why: why.to_string(),
        })?;
        if !said.status.success() {
            return Err(Trouble::Refused {
                commit: commit.to_string(),
                said: String::from_utf8_lossy(&said.stderr).trim().to_string(),
            });
        }
        let snapshot = serde_json::from_slice(&said.stdout).map_err(|why| Trouble::Garbled {
            commit: commit.to_string(),
            why: why.to_string(),
        })?;
        Ok((snapshot, said.stdout))
    }
}

/// What is kept under that name, if anything readable is.
fn recall(kept: &dyn Store, name: &str) -> Result<Option<Snapshot>, String> {
    let Some(bound) = kept.resolve(name).map_err(|why| why.to_string())? else {
        return Ok(None);
    };
    let Some(bytes) = kept.get(&bound.digest).map_err(|why| why.to_string())? else {
        // Named with no blob is a half-copied store, not a reason to stop.
        return Ok(None);
    };
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|why| why.to_string())
}

/// Puts a probe's answer where the next one will find it.
fn keep(
    kept: &dyn Store,
    name: &str,
    bytes: &[u8],
    commit: &str,
    build: &str,
) -> Result<(), String> {
    let digest = kept.put(bytes).map_err(|why| why.to_string())?;
    // Said beside it so a scan of the store reads as something.
    let meta: Meta = vec![
        ("what".into(), "snapshot".into()),
        ("commit".into(), commit.into()),
        ("built_from".into(), build.into()),
    ];
    kept.bind(name, &digest, meta)
        .map_err(|why| why.to_string())
}

/// What can go wrong between here and a graph.
#[derive(Debug)]
pub enum Trouble {
    Unreachable { python: String, why: String },
    Refused { commit: String, said: String },
    Garbled { commit: String, why: String },
}

impl fmt::Display for Trouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // The commonest failure: the interpreter that can import somatize
            // is rarely the one on PATH.
            Self::Unreachable { python, why } => {
                write!(f, "`{python}` could not be run: {why}")
            }
            Self::Refused { commit, said } => {
                write!(f, "building the graph at {commit} failed:\n{said}")
            }
            Self::Garbled { commit, why } => {
                write!(f, "the probe at {commit} said something unreadable: {why}")
            }
        }
    }
}

impl std::error::Error for Trouble {}
