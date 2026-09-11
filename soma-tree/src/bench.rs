//! Everything a command needs standing up before it can ask anything.
//!
//! Here and not in the binary: a request handler needs the same things, and two
//! ways of finding the probe would be two tools wearing one name.

use crate::journal::Journal;
use crate::moves::Moves;
use crate::reasoning::{Reasoning, reasoned};
use crate::revision::{self, Worktree};
use crate::snapshot::{Probing, Snapshot};
use crate::walk::{self, Walk};
use serde::Deserialize;
use somatize_store::{Digest, Local};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// `soma-tree.toml`, at the root of the repository being explored.
#[derive(Deserialize)]
pub struct Config {
    /// `module:function`, optional: reading a reasoning must not require knowing
    /// how to build its graph, since finished work may have nothing to probe.
    #[serde(default)]
    pub build: Option<String>,
    /// The interpreter that can import somatize. Rarely the one on `PATH`.
    #[serde(default = "python_on_path")]
    pub python: PathBuf,
    /// What this investigation is called, so several share a store. It is in the
    /// name records bind under, so changing it moves somebody's directories.
    pub tree: Option<String>,
    /// Which way is better, declared here because no record holds it. Without
    /// it, trials are shown by their range.
    pub goal: Option<String>,
}

fn python_on_path() -> PathBuf {
    PathBuf::from("python3")
}

impl Config {
    /// How to build the graph, or why it cannot be. For whoever is about to probe.
    pub fn building(&self) -> Result<&str, String> {
        self.build.as_deref().ok_or_else(|| {
            format!(
                "{} does not say what to build, so there is no graph to probe.\n\n    \
                 build = \"experiments.encoder:build\"\n\n\
                 The reasoning and the journal read the same without it.",
                "soma-tree.toml"
            )
        })
    }

    /// Read from the repository and not the checkout, or a commit predating the
    /// file would be unprobeable. Not being there is no failure.
    pub fn read(repo: &Path) -> Result<Self, String> {
        let at = repo.join("soma-tree.toml");
        let text = match std::fs::read_to_string(&at) {
            Ok(text) => text,
            Err(why) if why.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(why) => return Err(format!("{} could not be read: {why}", at.display())),
        };
        toml::from_str(&text).map_err(|why| format!("{} is not readable: {why}", at.display()))
    }

    /// Which way is better, refusing what it does not understand: a typo would
    /// stop saying which was best with nothing saying why.
    pub fn towards(&self) -> Result<Option<crate::trials::Goal>, String> {
        match self.goal.as_deref() {
            None => Ok(None),
            Some(said) => crate::trials::Goal::read(said).map(Some).ok_or_else(|| {
                format!("`goal = \"{said}\"` does not say which way: `min` for a loss, `max` for an accuracy")
            }),
        }
    }

    pub fn tree(&self, repo: &Path) -> String {
        self.tree.clone().unwrap_or_else(|| {
            repo.file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "tree".to_string())
        })
    }

    /// The interpreter, absolute, so a relative one resolves from a worktree.
    pub fn interpreter(&self, repo: &Path) -> PathBuf {
        match self.python.is_absolute() || self.python.components().count() == 1 {
            true => self.python.clone(),
            false => repo.join(&self.python),
        }
    }
}

/// It owns what [`Probing`] borrows: those outlive every commit asked about.
pub struct Bench {
    pub repo: PathBuf,
    pub config: Config,
    pub remembering: Local,
    python: PathBuf,
    probe: PathBuf,
    recipe: Digest,
}

impl Bench {
    pub fn set_up(
        repo: &Path,
        store: Option<&Path>,
        given: Option<&Path>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let repo = repo.canonicalize()?;
        let config = Config::read(&repo)?;
        let python = config.interpreter(&repo);
        // An empty recipe is never used: it is how a reasoning is read with
        // nothing runnable.
        let recipe = match config.build.as_deref() {
            Some(build) => recipe(build, given)?,
            None => Digest::of(b""),
        };
        // Laid down either way: `prettified` and `compared` need no `build`.
        let probe = probe_laid_down(&where_probes_are_remembered())?;
        let remembering = Local::at(match store {
            Some(store) => store.to_path_buf(),
            None => where_probes_are_remembered(),
        })?;
        Ok(Self {
            repo,
            config,
            remembering,
            python,
            probe,
            recipe,
        })
    }

    pub fn probing<'a>(&'a self, store: Option<&'a Path>, given: Option<&'a Path>) -> Probing<'a> {
        Probing {
            python: &self.python,
            probe: &self.probe,
            build: self.config.build.as_deref().unwrap_or_default(),
            store,
            given,
            recipe: self.recipe.clone(),
        }
    }

    pub fn journal(&self) -> Journal<'_> {
        Journal::of(self.config.tree(&self.repo), &self.remembering)
    }

    pub fn moves(&self) -> Moves<'_> {
        Moves::of(self.config.tree(&self.repo), &self.remembering)
    }

    /// The reasoning read back, derived. Fails if the store cannot be read.
    pub fn reasoning(&self) -> Result<Reasoning, crate::moves::Trouble> {
        reasoned(&self.config.tree(&self.repo), &self.remembering)
    }
}

/// A whole line of exploration, probed, compared and judged: the one entry point
/// a terminal and a handler share. The bench is handed in, or this would be a
/// second reader of `soma-tree.toml` and a verdict could go invisible.
pub fn walking(
    bench: &Bench,
    store: Option<&Path>,
    given: Option<&Path>,
    range: &str,
    most: usize,
) -> Result<Walk, Box<dyn std::error::Error>> {
    let probing = bench.probing(store, given);
    let shown = revision::commits_in(&bench.repo, range, most)?;
    if shown.is_empty() {
        return Err(format!("`{range}` names no commits").into());
    }
    // Every line shown needs the commit under it, and three branches have three.
    let mut commits = shown.clone();
    commits.extend(revision::beneath(&bench.repo, &shown));

    // Nothing to build is no error: only what each edit did goes missing.
    let known = match bench.config.build {
        Some(_) => probed(bench, &probing, &commits)?,
        None => HashMap::new(),
    };
    walk::walked(
        &bench.repo,
        walk::Remembered {
            tree: &bench.config.tree(&bench.repo),
            kept: &bench.remembering,
            goal: bench.config.towards()?,
        },
        &probing,
        &shown,
        &commits,
        &known,
    )
}

/// How many probes run at once. **Memory and not cores**: each holds an
/// interpreter with torch imported, a quarter of a gigabyte, and `cargo test`
/// runs twenty of these at a time.
const AT_ONCE: usize = 4;

/// A snapshot per commit, the store first: a line looked at once lays out no
/// worktrees at all.
pub fn probed<'a>(
    bench: &Bench,
    probing: &Probing,
    commits: &'a [String],
) -> Result<HashMap<&'a str, Snapshot>, Box<dyn std::error::Error>> {
    // Cut here, where the reason is known: Python's own error names the flag
    // and not the missing line in `soma-tree.toml`.
    bench.config.building()?;
    let mut known: HashMap<&str, Snapshot> = HashMap::new();
    for commit in commits {
        if let Some(snapshot) = probing.recalled(&bench.remembering, commit) {
            known.insert(commit, snapshot);
        }
    }
    let missing: Vec<&String> = commits
        .iter()
        .filter(|commit| !known.contains_key(commit.as_str()))
        .collect();
    if missing.is_empty() {
        return Ok(known);
    }

    eprintln!(
        "probing {} of {} commits; {} were already known",
        missing.len(),
        commits.len(),
        commits.len() - missing.len(),
    );
    let laid_out = tempfile::tempdir()?;
    let trees: Vec<Worktree> = missing
        .iter()
        .enumerate()
        .map(|(n, commit)| Worktree::of(&bench.repo, commit, laid_out.path(), &n.to_string()))
        .collect::<Result<_, _>>()?;

    // Threads and not tasks: this waits on an interpreter importing torch. The
    // pool shares an index, so a slow commit holds up nothing behind it.
    use std::sync::atomic::{AtomicUsize, Ordering};
    // Both outlive the scope: a worker borrows them.
    let next = AtomicUsize::new(0);
    let (tell, heard) = std::sync::mpsc::channel();
    let fresh = std::thread::scope(|scope| {
        let remembering = &bench.remembering;
        for _ in 0..AT_ONCE.min(trees.len()) {
            let (tell, next, trees) = (tell.clone(), &next, &trees);
            scope.spawn(move || {
                loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    let Some(tree) = trees.get(n) else { break };
                    let said = probing.remembered(remembering, tree.path(), tree.commit());
                    // The receiver is this scope, which outlives every worker.
                    let _ = tell.send((n, said));
                }
            });
        }
        // Or the collector waits on a sender nobody is holding.
        drop(tell);
        let mut fresh: Vec<Option<_>> = trees.iter().map(|_| None).collect();
        for (n, said) in heard {
            fresh[n] = Some(said);
        }
        fresh
    });
    let fresh = fresh
        .into_iter()
        .map(|said| said.expect("every commit laid out was probed"));
    for (commit, snapshot) in missing.iter().zip(fresh) {
        known.insert(commit, snapshot?);
    }
    Ok(known)
}

/// Where a probe's answer is kept by default: a cache, so deleting it costs time.
/// The probe is **compiled in** — beside the binary breaks `cargo install`, and
/// in the wheel would run the explored project's probe against its own graph.
const PROBE: &str = include_str!("soma_tree_probe.py");

pub fn where_probes_are_remembered() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("somatize-tree")
}

/// What a remembered answer depends on besides the commit, the probe's own
/// source included: a snapshot is pure only for a fixed probe.
fn recipe(build: &str, given: Option<&Path>) -> Result<Digest, String> {
    let input = match given {
        Some(given) => std::fs::read(given).map_err(|why| format!("{}: {why}", given.display()))?,
        None => b"sentinel".to_vec(),
    };
    Ok(Digest::of(
        &[PROBE.as_bytes(), build.as_bytes(), &input[..]].concat(),
    ))
}

/// The compiled-in probe on disk, since `python` is handed a path. Named by its
/// own digest, so it is written once and can never be stale, and it stays under
/// a cache where a traceback's reader can still find it.
pub fn probe_laid_down(cache: &Path) -> Result<PathBuf, String> {
    let digest = Digest::of(PROBE.as_bytes());
    let hex = digest
        .as_str()
        .rsplit(':')
        .next()
        .unwrap_or(digest.as_str());
    let at = cache.join("probe");
    let laid = at.join(format!("soma_tree_probe-{hex}.py"));
    if laid.exists() {
        return Ok(laid);
    }
    std::fs::create_dir_all(&at).map_err(|why| format!("{}: {why}", at.display()))?;
    // Written beside and moved: two walks must not hand `python` half a file.
    let landing = at.join(format!("soma_tree_probe-{hex}.{}.py", std::process::id()));
    std::fs::write(&landing, PROBE).map_err(|why| format!("{}: {why}", landing.display()))?;
    std::fs::rename(&landing, &laid).map_err(|why| format!("{}: {why}", laid.display()))?;
    Ok(laid)
}
